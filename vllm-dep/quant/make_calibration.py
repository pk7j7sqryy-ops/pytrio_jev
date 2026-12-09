"""生成 AWQ 校准集：从 train.jsonl 随机抽样，渲染成模型实际读取的 prompt token。

AWQ 按激活值统计决定保护哪些通道，激活值取决于模型读到的 token 序列，所以校准样本
必须是渲染后的 prompt，不是原始 record。渲染路径与训练、线上打分完全相同：
data.compile_record → qwen3_5_jev.jinja → add_special_tokens=False 的 token ids，
包含 system 提示、user 里的 state 和选项、assistant 里的 decision 骨架。

只从 train split 抽样。calibration.jsonl（拟合温度）、dev.jsonl（早停）、eval/（test）
不进入 AWQ。

输出到 --out-dir：
- awq_calib.jsonl       每行 {"input_ids": [...]}，交给 llm-compressor 的列名就是 input_ids
- awq_calib_text.jsonl  每行 {"id", "n_tokens", "text"}，给人看渲染结果
- manifest.json         抽样参数、来源文件的 sha256、token 统计、被抽中的 record id

用法（本地或服务器均可，只需要 transformers 和 numpy，不需要 pytrio 和 GPU）：
    python make_calibration.py --tokenizer /path/to/Qwen3.5-4B --n 256 --seed 42

在 llm-compressor 里使用（该库会直接采用带 input_ids 列的数据集，不再重新分词）：
    from datasets import load_dataset
    ds = load_dataset("json", data_files="calibration/awq_calib.jsonl", split="train")
    oneshot(model=model, dataset=ds, recipe=recipe,
            max_seq_length=MAX_SEQ_LENGTH, num_calibration_samples=len(ds))

max_seq_length 要覆盖 manifest.json 里 token_length.max，否则校准时尾部会被截断。
train.jsonl 全量实测：ToolACE 为 256 到 1288 token，四个业务族为 635 到 1235 token，
所以至少取 1536；不要用 512，那会把四个业务族全部截掉。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import random
import statistics
import sys
import time
import types
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

JEV_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "calibration"
LEAK_SPLITS = ("calibration.jsonl", "dev.jsonl", "eval/jevbench_easy.jsonl",
               "eval/jevbench_original.jsonl", "eval/jevbench_hard.jsonl",
               "eval/typed_decisions.jsonl", "eval/toolace.jsonl")


def import_data():
    """导入 jev/data.py。量化环境通常没有 pytrio，而 data.py 顶部会 import 它。

    compile_record 和 Encoder.encode 不使用 trio，所以缺 pytrio 时放一个空模块占位。
    """
    sys.path.insert(0, str(JEV_DIR))
    if importlib.util.find_spec("pytrio") is None:
        stub = types.ModuleType("pytrio")
        stub.__doc__ = "占位模块：make_calibration.py 只用到 compile_record / Encoder"
        sys.modules["pytrio"] = stub
    return importlib.import_module("data")


def family(record_id: str) -> str:
    return record_id.rsplit("_", 1)[0] if record_id.startswith("tr_") else "toolace"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, default=JEV_DIR / "datasets" / "train.jsonl")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="tokenizer 目录或 HF 仓库名")
    parser.add_argument("--n", type=int, default=256, help="抽样条数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="超过该长度的 record 不进入抽样池；默认 0，不过滤，全量随机抽样")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    data = import_data()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    encoder = data.Encoder(tokenizer)
    template = data.TEMPLATE_PATH.read_text()

    records = load_jsonl(args.train)
    print(f"训练集：{args.train}，{len(records)} 条 record")
    print(f"模板：{data.TEMPLATE_PATH}")

    # 1. 渲染：走训练同一条路径，得到 token ids；文本由同一组 messages 渲染，供人工核对
    rendered: list[tuple[dict, list[int], str]] = []
    for record in records:
        encoded = encoder.encode(record, include_targets=False)
        ids = encoded["ids"]
        text = tokenizer.apply_chat_template(encoded["messages"], chat_template=template, tokenize=False)
        assert tokenizer.encode(text, add_special_tokens=False) == ids, f"文本与 ids 不一致：{record['id']}"
        rendered.append((record, ids, text))

    # 2. 长度过滤：过长的样本在校准时会被截断，骨架被切掉，直接排除在抽样池外
    if args.max_tokens > 0:
        pool = [item for item in rendered if len(item[1]) <= args.max_tokens]
        dropped = len(rendered) - len(pool)
    else:
        pool, dropped = rendered, 0
    print(f"抽样池：{len(pool)} 条（长度上限 {args.max_tokens} token，排除 {dropped} 条）")
    assert args.n <= len(pool), f"抽样池只有 {len(pool)} 条，不足 {args.n}"

    # 3. 随机抽样：固定 seed，按原文件顺序写出，保证可复现
    chosen = sorted(random.Random(args.seed).sample(range(len(pool)), args.n))
    sample = [pool[i] for i in chosen]

    # 4. 防泄漏：被抽中的 id 不能出现在其他 split
    chosen_ids = {record["id"] for record, _, _ in sample}
    for split in LEAK_SPLITS:
        path = args.train.parent / split
        if path.is_file():
            overlap = chosen_ids & {row["id"] for row in load_jsonl(path)}
            assert not overlap, f"与 {split} 重叠：{sorted(overlap)[:5]}"

    lengths = [len(ids) for _, ids, _ in sample]
    composition = Counter(family(record["id"]) for record, _, _ in sample)

    # 5. 写出
    args.out_dir.mkdir(parents=True, exist_ok=True)
    machine_file = args.out_dir / "awq_calib.jsonl"
    human_file = args.out_dir / "awq_calib_text.jsonl"
    write_jsonl(machine_file, [{"input_ids": ids} for _, ids, _ in sample])
    write_jsonl(human_file, [{"id": record["id"], "n_tokens": len(ids), "text": text}
                             for record, ids, text in sample])
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(args.train),
        "source_sha256": sha256(args.train),
        "source_records": len(records),
        "n": args.n,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "excluded_by_length": dropped,
        "tokenizer": args.tokenizer,
        "template": str(data.TEMPLATE_PATH),
        "template_sha256": sha256(data.TEMPLATE_PATH),
        "token_length": {
            "min": min(lengths), "median": statistics.median(lengths),
            "max": max(lengths), "mean": round(statistics.mean(lengths), 2),
        },
        "composition": dict(composition.most_common()),
        "fields_per_record": dict(Counter(len(record["questions"]) for record, _, _ in sample)),
        "record_ids": [record["id"] for record, _, _ in sample],
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"token 长度：最小 {min(lengths)}，中位 {statistics.median(lengths):.0f}，"
          f"平均 {statistics.mean(lengths):.1f}，最大 {max(lengths)}")
    print("组成：" + "，".join(f"{name} {count}" for name, count in composition.most_common()))
    print(f"写出 {machine_file}")
    print(f"写出 {human_file}")
    print(f"写出 {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
