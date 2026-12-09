"""Evaluate a quantized Jev model through the vLLM OpenAI-compatible API.

This follows vllm-dep/app.py: Encoder prompt rendering, /v1/completions with
prompt_logprobs, candidate-symbol extraction, and temperature-scaled softmax.
It evaluates the same five suites as ../eval.py and writes aggregate metrics
plus per-record predictions to jev/vllm-dep/quant/eval-results/ by default.

Example (run from the jev directory or pass explicit options):
    python vllm-dep/quant/quant-eval.py --base-url http://127.0.0.1:8088/v1 \
        --model /path/to/quantized-model --tokenizer /path/to/tokenizer \
        --eval-dir /path/to/datasets/eval --output-dir /path/to/results \
        --suite all --temperature 0.9788158826131784
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
JEV_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(JEV_DIR))
from data import Encoder, load_jsonl, normalize_label
DEFAULT_EVAL_DIR = JEV_DIR / "datasets" / "eval"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "eval-results"
SUITE_FILES = {
    "jevbench_easy": "jevbench_easy.jsonl",
    "jevbench_original": "jevbench_original.jsonl",
    "jevbench_hard": "jevbench_hard.jsonl",
    "typed_decisions": "typed_decisions.jsonl",
    "toolace": "toolace.jsonl",
}
load_dotenv(SCRIPT_DIR.parent / ".env")


def adapt_jevbench(row: dict[str, Any]) -> dict[str, Any]:
    question = row["question"]
    criteria = question["criteria"]
    if question["type"] == "choice":
        criteria = {label: criteria[label] for label in row["labels"]}
    return {
        "id": row["id"],
        "state": row["state"],
        "questions": {
            "decision": {
                "type": question["type"],
                "instructions": question["instructions"],
                "criteria": criteria,
            }
        },
        "targets": {"decision": {"label": row["expected"]}},
    }


def load_suite(name: str, eval_dir: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(eval_dir / SUITE_FILES[name])
    return [adapt_jevbench(row) for row in rows] if name.startswith("jevbench") else rows


def softmax(logprobs: list[float], temperature: float) -> list[float]:
    values = np.asarray(logprobs, dtype=np.float64) / temperature
    values -= values.max()
    probs = np.exp(values)
    return (probs / probs.sum()).tolist()


def _top_k_scores(row: Any, actual_id: int, k: int) -> dict[str, float]:
    if not isinstance(row, dict) or len(row) not in (k, k + 1):
        raise ValueError(f"expected {k} vocabulary entries and optionally the observed token")
    extra_id = str(actual_id) if len(row) == k + 1 else None
    if extra_id is not None and extra_id not in row:
        raise ValueError("extra entry does not match the observed prompt token")
    scores: dict[str, float] = {}
    for token_id, entry in row.items():
        if token_id == extra_id:
            continue
        if not token_id.isascii() or not token_id.isdecimal() or not isinstance(entry, dict):
            raise ValueError("expected a token-ID-keyed vLLM Logprob object")
        rank = entry.get("rank")
        if rank is not None and (type(rank) is not int or not 1 <= rank <= k):
            raise ValueError(f"incomplete top-K for this prompt position (rank {rank!r})")
        value = entry.get("logprob")
        if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
            raise ValueError("expected a finite, non-positive logprob")
        scores[token_id] = float(value)
    return scores


def score_response(body: Any, encoded: dict[str, Any], candidate_ids: dict[str, list[int]], k: int) -> dict:
    ids = encoded["ids"]
    if not isinstance(body, dict) or not isinstance(body.get("usage"), dict):
        raise ValueError("missing completion usage")
    if body["usage"].get("prompt_tokens") != len(ids):
        raise ValueError("usage.prompt_tokens differs from encoded prompt length")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected exactly one completion choice")
    choice = choices[0]
    echoed_ids = choice.get("prompt_token_ids")
    if echoed_ids is not None and echoed_ids != ids:
        raise ValueError("returned prompt_token_ids differ from submitted IDs")
    rows = choice.get("prompt_logprobs")
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError("expected one prompt_logprobs row per prompt token")

    fields: dict[str, dict[str, float]] = {}
    for field, position in encoded["markers"].items():
        if not 0 < position < len(ids):
            raise ValueError(f"invalid marker index for {field!r}: {position}")
        top_k = _top_k_scores(rows[position], ids[position], k)
        # Same fallback as app.py: candidates outside returned top-K get a low floor.
        floor = min(top_k.values()) - 10.0
        fields[field] = {str(tid): top_k.get(str(tid), floor) for tid in candidate_ids[field]}
    return fields


def ece10(confidences: np.ndarray, correct: np.ndarray) -> float:
    value = 0.0
    for lo in np.arange(0.0, 1.0, 0.1):
        mask = (confidences >= lo) & (confidences < lo + 0.1 if lo < 0.9 else confidences <= 1.0)
        if mask.any():
            value += mask.mean() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(value)


async def evaluate_suite(
    client: httpx.AsyncClient,
    encoder: Encoder,
    name: str,
    model: str,
    temperature: float,
    concurrency: int,
    eval_dir: Path,
    progress: bool = True,
) -> dict[str, Any]:
    records = load_suite(name, eval_dir)
    semaphore = asyncio.Semaphore(concurrency)
    completed: list[dict[str, Any] | None] = [None] * len(records)
    bar = tqdm(total=len(records), desc=name, unit="条", disable=not progress)

    async def run_one(index: int, record: dict[str, Any]) -> None:
        encoded = encoder.encode(record, include_targets=False)
        candidate_ids = {
            field: [encoder.symbol_token_id(symbol) for symbol, _, _ in options]
            for field, options in encoded["options"].items()
        }
        k = max(len(option_ids) for option_ids in candidate_ids.values())
        if k > 62:
            raise ValueError(f"{record.get('id')}: candidate count {k} exceeds vLLM max-logprobs 62")
        payload = {
            "model": model,
            "prompt": encoded["ids"],
            "prompt_logprobs": k,
            "max_tokens": 1,
            "n": 1,
            "stream": False,
            "add_special_tokens": False,
            "return_token_ids": True,
        }
        async with semaphore:
            response = await client.post("completions", json=payload)
            response.raise_for_status()
        token_scores = score_response(response.json(), encoded, candidate_ids, k)

        fields: dict[str, Any] = {}
        for field, options in encoded["options"].items():
            symbols = [symbol for symbol, _, _ in options]
            values = [value for _, value, _ in options]
            scores = [token_scores[field][str(token_id)] for token_id in candidate_ids[field]]
            probs = softmax(scores, temperature)
            probability_map = {value: float(prob) for value, prob in zip(values, probs)}
            prediction = max(probability_map, key=probability_map.get)
            gold = normalize_label(record["questions"][field], record["targets"][field]["label"])
            fields[field] = {
                "gold": gold,
                "prediction": prediction,
                "correct": prediction == gold,
                "probabilities": probability_map,
                "candidate_symbols": symbols,
            }
        completed[index] = {"id": record.get("id"), "fields": fields, "input_tokens": len(encoded["ids"])}
        bar.update(1)

    try:
        await asyncio.gather(*(run_one(i, row) for i, row in enumerate(records)))
    finally:
        bar.close()

    details = [row for row in completed if row is not None]
    confidences: list[float] = []
    correctness: list[float] = []
    briers: list[float] = []
    n_decisions = n_correct = 0
    for row in details:
        for field_result in row["fields"].values():
            gold = field_result["gold"]
            probs = field_result["probabilities"]
            hit = field_result["correct"]
            n_decisions += 1
            n_correct += int(hit)
            confidences.append(max(probs.values()))
            correctness.append(float(hit))
            briers.append(sum((p - (1.0 if value == gold else 0.0)) ** 2 for value, p in probs.items()))
    if n_decisions == 0:
        raise ValueError(f"suite {name} has no decisions")
    conf_array = np.asarray(confidences)
    corr_array = np.asarray(correctness)
    return {
        "suite": name,
        "records": len(records),
        "decisions": n_decisions,
        "accuracy": n_correct / n_decisions,
        "ece": ece10(conf_array, corr_array),
        "brier": float(np.mean(briers)),
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in details])),
        "items": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Jev quantized model through vLLM /v1/completions")
    parser.add_argument("--base-url", default=os.getenv("JEV_VLLM_BASE_URL", "http://127.0.0.1:8088/v1"),
                        help="vLLM OpenAI-compatible base URL, including /v1")
    parser.add_argument("--model", default=os.getenv("JEV_VLLM_MODEL", "jev-awq"),
                        help="served model name; use the exact model name from /v1/models")
    parser.add_argument("--tokenizer", default=os.getenv("JEV_TOKENIZER", str(JEV_DIR / "tokenizer")),
                        help="local tokenizer directory matching the deployed model")
    parser.add_argument("--api-key", default=os.getenv("JEV_VLLM_API_KEY"), help="optional vLLM API key")
    parser.add_argument("--temperature", type=float, default=float(os.getenv("JEV_TEMPERATURE", "1.0")))
    parser.add_argument("--suite", choices=[*SUITE_FILES, "all"], default="all")
    parser.add_argument(
        "--eval-dir", type=Path, default=DEFAULT_EVAL_DIR,
        help="directory containing the five eval JSONL files (default: jev/datasets/eval)",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="concurrent requests; start at 1")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="directory for the metrics JSON output (default: vllm-dep/quant/eval-results)",
    )
    parser.add_argument("--tag", default=None, help="output filename tag (e.g. awq-t0.979)")
    return parser.parse_args()


async def main(args: argparse.Namespace) -> None:
    if args.temperature <= 0 or not math.isfinite(args.temperature):
        raise ValueError("temperature must be finite and > 0")
    if args.concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not args.eval_dir.is_dir():
        raise FileNotFoundError(f"eval directory not found: {args.eval_dir}")
    names = list(SUITE_FILES) if args.suite == "all" else [args.suite]
    missing = [SUITE_FILES[name] for name in names if not (args.eval_dir / SUITE_FILES[name]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing eval dataset files in {args.eval_dir}: {missing}")
    if not Path(args.tokenizer).is_dir():
        raise FileNotFoundError(f"tokenizer directory not found: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    encoder = Encoder(tokenizer)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    base_url = args.base_url.rstrip("/") + "/"
    timeout = httpx.Timeout(args.timeout)
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)

    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout, limits=limits) as client:
        models_response = await client.get("models")
        models_response.raise_for_status()
        available = [item.get("id") for item in models_response.json().get("data", [])]
        if args.model not in available:
            raise ValueError(f"model {args.model!r} not found in /v1/models; available: {available}")
        results = []
        for name in names:
            results.append(await evaluate_suite(
                client, encoder, name, args.model, args.temperature,
                args.concurrency, args.eval_dir,
            ))

    print(f"\n{'suite':<20} {'records':>8} {'decisions':>10} {'acc':>8} {'ece':>8} {'brier':>8}")
    for result in results:
        print(f"{result['suite']:<20} {result['records']:>8} {result['decisions']:>10} "
              f"{result['accuracy']:>8.2%} {result['ece']:>8.4f} {result['brier']:>8.4f}")
    if len(results) > 1:
        print(f"{'macro-average':<20} {'':>8} {'':>10} "
              f"{np.mean([r['accuracy'] for r in results]):>8.2%} "
              f"{np.mean([r['ece'] for r in results]):>8.4f} "
              f"{np.mean([r['brier'] for r in results]):>8.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"quant-{time.strftime('%Y%m%d-%H%M%S')}"
    output = args.output_dir / f"eval-{tag}.json"
    output.write_text(json.dumps({
        "model": args.model,
        "base_url": args.base_url,
        "tokenizer": args.tokenizer,
        "temperature": args.temperature,
        "suites": [{k: v for k, v in result.items() if k != "items"} for result in results],
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n详细结果写入：{output}")


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
