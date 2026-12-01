#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a Qwen3.5 image-text-to-text model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into a Qwen3.5 base model."
    )
    parser.add_argument("--base-model", required=True, help="Base model directory or Hugging Face model ID")
    parser.add_argument("--adapter", required=True, help="LoRA adapter/checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for the merged model")
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Model loading dtype (default: bf16)",
    )
    parser.add_argument(
        "--device-map",
        default="cpu",
        help="Transformers device_map (default: cpu; use auto for GPU(s))",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from the model repository",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow saving into an existing non-empty output directory",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_path = Path(args.base_model).expanduser()
    adapter_path = Path(args.adapter).expanduser()
    output_path = Path(args.output).expanduser()

    if not base_path.exists():
        print(f"ERROR: base model path does not exist: {base_path}", file=sys.stderr)
        return 2
    if not adapter_path.is_dir():
        print(f"ERROR: adapter directory does not exist: {adapter_path}", file=sys.stderr)
        return 2
    if not (adapter_path / "adapter_config.json").is_file():
        print(f"ERROR: adapter_config.json not found in {adapter_path}", file=sys.stderr)
        return 2
    if not (adapter_path / "adapter_model.safetensors").is_file() and not (
        adapter_path / "adapter_model.bin"
    ).is_file():
        print(
            f"ERROR: adapter_model.safetensors or adapter_model.bin not found in {adapter_path}",
            file=sys.stderr,
        )
        return 2
    if output_path.exists() and any(output_path.iterdir()) and not args.overwrite:
        print(
            f"ERROR: output directory is not empty: {output_path}\n"
            "Choose another output path or pass --overwrite.",
            file=sys.stderr,
        )
        return 2

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]

    print(f"Base model : {base_path}")
    print(f"LoRA adapter: {adapter_path}")
    print(f"Output     : {output_path}")
    print(f"Dtype      : {args.dtype}")
    print(f"Device map : {args.device_map}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(base_path),
        trust_remote_code=args.trust_remote_code,
    )

    print("Loading Qwen3.5 image-text-to-text base model...")
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_path),
        dtype=dtype,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )

    print("Loading adapter and merging weights...")
    # 基座 tie_word_embeddings=True，checkpoint 里没有单独的 lm_head.weight，加载后 lm_head.weight
    # 和 embed_tokens.weight 是同一个张量。合并前先解除共享，否则加到 lm_head 上的 LoRA 增量会
    # 同时改到 embed_tokens，模型的输入词向量就变了。
    output_embeddings = model.lm_head
    input_embeddings = model.model.language_model.embed_tokens
    embed_before = input_embeddings.weight.detach().to("cpu", copy=True)
    if output_embeddings is not None and (
        output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    ):
        output_embeddings.weight = torch.nn.Parameter(output_embeddings.weight.detach().clone())
        print("Untied lm_head.weight from embed_tokens.weight")

    peft_model = PeftModel.from_pretrained(model, str(adapter_path))
    model = peft_model.merge_and_unload(safe_merge=True)

    if not torch.equal(model.model.language_model.embed_tokens.weight.detach().cpu(), embed_before):
        print("ERROR: embed_tokens.weight changed during merge.", file=sys.stderr)
        return 3

    # lm_head 已经独立，配置里的共享要关掉，否则加载时会重新把两者绑在一起，丢掉 lm_head 的增量
    model.config.tie_word_embeddings = False
    text_config = model.config.get_text_config()
    if hasattr(text_config, "tie_word_embeddings"):
        text_config.tie_word_embeddings = False

    # Create the output directory only after model loading and merging succeed.
    output_path.mkdir(parents=True, exist_ok=True)
    print("Saving merged model and tokenizer...")
    model.save_pretrained(
        str(output_path),
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(str(output_path))
    print(f"Merge complete: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
