"""Jev HTTP inference using vLLM's non-streaming Completions API."""
from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from data import ANSWER_SYMBOLS, Encoder
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
DEFAULT_BASE_MODEL = os.getenv("JEV_BASE_MODEL", "Qwen/Qwen3.5-4B")
VLLM_BASE_URL = os.getenv("JEV_VLLM_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
VLLM_MODEL = os.getenv("JEV_VLLM_MODEL", "jev-sft")
TEMPERATURE = float(os.getenv("JEV_TEMPERATURE", "1.0"))


class PredictRequest(BaseModel):
    record: dict[str, Any]
    temperature: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def _top_k_scores(row: Any, actual_id: int, k: int) -> dict[str, float]:
    """Recover the vocabulary top-K from one vLLM prompt_logprobs row."""
    if not isinstance(row, dict) or len(row) not in (k, k + 1):
        raise ValueError(f"expected {k} vocabulary entries and optionally the observed token")
    # vLLM adds the observed token separately when it falls outside top-K.
    # If it already belongs to top-K, it appears just once and must be kept.
    extra_id = str(actual_id) if len(row) == k + 1 else None
    if extra_id is not None and extra_id not in row:
        raise ValueError("extra entry does not match the observed prompt token")
    scores = {}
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


def _candidate_scores(body: Any, encoded: dict, candidate_ids: dict[str, list[int]], k: int) -> dict:
    ids = encoded["ids"]
    if not isinstance(body, dict) or not isinstance(body.get("usage"), dict):
        raise ValueError("missing completion usage")
    if body["usage"].get("prompt_tokens") != len(ids):
        raise ValueError("usage.prompt_tokens differs from the encoded prompt length")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected exactly one completion choice")
    choice = choices[0]
    echoed_ids = choice.get("prompt_token_ids")
    if echoed_ids is not None and echoed_ids != ids:
        raise ValueError("returned prompt_token_ids differ from the submitted IDs")
    rows = choice.get("prompt_logprobs")
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError("expected choices[0].prompt_logprobs with one row per prompt token")

    fields = {}
    for field, position in encoded["markers"].items():
        if not 0 < position < len(ids):
            raise ValueError(f"invalid marker index for {field!r}: {position}")
        # Row m scores the token at m given ids[:m]. Raw model logits would use m-1.
        try:
            top_k = _top_k_scores(rows[position], ids[position], k)
        except ValueError as exc:
            raise ValueError(f"field {field!r}, prompt position {position}: {exc}") from exc
        floor = min(top_k.values()) - 10.0
        fields[field] = {str(tid): top_k.get(str(tid), floor) for tid in candidate_ids[field]}
    return fields


class VLLMClient:
    def __init__(self, client: httpx.AsyncClient, model: str):
        self.client = client
        self.model = model

    async def score(self, encoded: dict, candidate_ids: dict[str, list[int]]) -> dict:
        k = max(len(options) for options in encoded["options"].values())
        payload = {
            "model": self.model,
            "prompt": encoded["ids"],
            "prompt_logprobs": k,
            "max_tokens": 1,
            "n": 1,
            "stream": False,
            "add_special_tokens": False,
            "return_token_ids": True,
        }
        try:
            response = await self.client.post("completions", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail="vLLM completion timed out") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise HTTPException(status_code=502, detail=f"vLLM returned HTTP {status} (model={self.model}, K={k})") from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail="vLLM completion service is unreachable") from exc
        try:
            return _candidate_scores(response.json(), encoded, candidate_ids, k)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=f"invalid vLLM completion: {exc}") from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not math.isfinite(TEMPERATURE) or TEMPERATURE <= 0:
        raise ValueError("JEV_TEMPERATURE must be finite and positive")
    model_path = os.getenv("JEV_TOKENIZER")
    print('model_path=',model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,local_files_only=True)
    app.state.encoder = Encoder(tokenizer)
    symbols = {s: tokenizer.encode(s, add_special_tokens=False) for s in ANSWER_SYMBOLS}
    if any(len(ids) != 1 for ids in symbols.values()) or len({v[0] for v in symbols.values()}) != len(symbols):
        raise ValueError("Jev requires each answer symbol to have a distinct single token ID")
    app.state.symbol_ids = {s: ids[0] for s, ids in symbols.items()}
    api_key = os.getenv("JEV_VLLM_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(base_url=VLLM_BASE_URL + "/", headers=headers, timeout=120.0) as client:
        app.state.scorer = VLLMClient(client, VLLM_MODEL)
        yield


app = FastAPI(title="Jev Inference API", version="0.2.0", lifespan=lifespan)


def _softmax(logprobs: list[float], temperature: float) -> list[float]:
    z = np.asarray(logprobs, dtype=np.float64) / temperature
    z -= z.max()
    p = np.exp(z)
    return (p / p.sum()).tolist()


def _believe(kind: str, probabilities: dict[str, float]) -> float:
    values = list(probabilities.values())
    if not values:
        return 0.0
    if kind == "noul":
        return float(abs(2 * probabilities["yes"] - 1))
    if kind == "score":
        levels = [probabilities[key] for key in sorted(probabilities, key=int)]
        n = len(levels)
        if n == 1:
            return 1.0
        best = max(range(n), key=levels.__getitem__)
        spread = sum(p * abs(i - best) for i, p in enumerate(levels))
        uniform = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
        return float(max(0.0, 1.0 - spread / uniform))
    n = len(values)
    return 1.0 if n == 1 else float(max(0.0, (max(values) - 1 / n) / (1 - 1 / n)))


def _decisions(record: dict, encoded: dict, token_scores: dict, temperature: float) -> dict:
    result = {}
    for field, options in encoded["options"].items():
        token_ids = encoded["candidate_ids"][field]
        logprobs = [token_scores[field][str(tid)] for tid in token_ids]
        probs = _softmax(logprobs, temperature)
        by_value = {value: float(prob) for (_, value, _), prob in zip(options, probs)}
        kind = record["questions"][field]["type"]
        best = max(by_value, key=by_value.get)
        row: dict[str, Any] = {"type": kind, "probabilities": by_value}
        if kind == "noul":
            row.update(p_yes=by_value["yes"], prediction="yes" if by_value["yes"] >= by_value["no"] else "no")
        elif kind == "score":
            row.update(expected_score=float(sum(int(value) * p for value, p in by_value.items())), prediction=best)
        else:
            row["prediction"] = best
        row["believe"] = _believe(kind, by_value)
        result[field] = row
    return result


@app.get("/health")
async def health():
    return {"status": "ok", "model": VLLM_MODEL}


@app.post("/v1/decide")
async def decide(request: PredictRequest):
    temperature = TEMPERATURE if request.temperature is None else request.temperature
    questions = request.record.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise HTTPException(status_code=422, detail="record.questions must be a nonempty object")
    try:
        for field, question in questions.items():
            if question["type"] in ("choice", "score"):
                count = len(question["criteria"])
                if not 1 <= count <= len(ANSWER_SYMBOLS):
                    raise ValueError(f"{field!r} must have 1 to {len(ANSWER_SYMBOLS)} candidates")
                if question["type"] == "score" and isinstance(question["criteria"], dict):
                    for level in question["criteria"]:
                        int(level)  # The local postprocessor treats score levels as integers.
        encoded = app.state.encoder.encode(request.record, include_targets=False)
        candidate_ids = {
            field: [app.state.symbol_ids[symbol] for symbol, _, _ in options]
            for field, options in encoded["options"].items()
        }
    except (KeyError, TypeError, ValueError, AttributeError, AssertionError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=f"record encoding failed: {exc}") from exc
    encoded["candidate_ids"] = candidate_ids
    token_scores = await app.state.scorer.score(encoded, candidate_ids)
    return {
        "id": request.record.get("id"),
        "temperature": temperature,
        "input_tokens": len(encoded["ids"]),
        "decisions": _decisions(request.record, encoded, token_scores, temperature),
    }

if __name__ == '__main__':
    uvicorn.run(
        "app:app",  # 模块名:实例名；如果这个文件叫main.py就是main:app
        host="0.0.0.0",
        port=8099,
        reload=False,  # 代码内启动一般关掉reload，reload容易重复加载
        workers=1  # 有vLLM/大模型引擎，workers必须=1！
    )

