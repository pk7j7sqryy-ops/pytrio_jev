"""
@Author:sunqiyu
@Time:2026/11/30
@Desc:用 llm-compressor 对 Qwen3.5-4B 做 AWQ W4A16 量化，校准集用 make_calibration.py 的产物。
     校准集用 calibration/awq_calib.jsonl：每行只有 input_ids 一列，是按训练和线上打分同一路径
     渲染好的 token（system 提示 + state + 选项 + assistant 的 decision 骨架）。
     llm-compressor 的 get_processed_dataset 发现数据集带 input_ids 列时会直接采用，不再分词，
     所以这里不需要 select_columns、map(preprocess) 或 apply_chat_template。

     MODEL_ID 二选一：
     - 基座目录：LoRA 保持 F32，vLLM 启动时用 --enable-lora 叠加。AWQ 的缩放会折叠进前面的
       权重，LoRA 的输入随之改变，部署后必须先做单样本对齐。
     - 项目根目录 merge_lora.py 合并后的目录：量化的就是这个 adapter 本身，没有上面的问题，
       但以后换 adapter 要重新量化。

     用法（服务器，需要 GPU）：
         python quant-awq.py
"""

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

try:  # 新版本的导入路径
    from llmcompressor.modifiers.transform.awq import AWQModifier
except ModuleNotFoundError:  # 旧版本的导入路径（llmcompressor.modifiers.awq 已标记废弃）
    from llmcompressor.modifiers.awq import AWQModifier

MODEL_ID = "/root/autodl-tmp/jev/merged_model_gpu_v2"
SAVE_DIR = "/root/autodl-tmp/jev/models/Qwen3.5-4B-awq"
CALIB_FILE = Path(__file__).resolve().parent / "calibration" / "awq_calib.jsonl"
# 要覆盖校准集里最长的一条（当前 1222 token），否则尾部会被截断
MAX_SEQUENCE_LENGTH = 1536

# 路径不存在时 transformers 会把它当成 HF 仓库名去联网拉取，报的是 Repo id 错误，容易误判
if not (Path(MODEL_ID) / "config.json").is_file():
    raise FileNotFoundError(f"MODEL_ID 不是一个模型目录（缺 config.json）: {MODEL_ID}")

# 用 AutoModelForImageTextToText（Qwen3_5ForConditionalGeneration），和 merge_lora.py 一致。
# AutoModelForCausalLM 会加载纯文本类，丢掉视觉塔和 MTP 头的权重，保存出来的是不完整的模型。
# dtype 显式指定：不传的话精度由 transformers 版本的默认行为决定，F32 会让显存占用翻倍。
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
print(f"模型加载精度: {next(model.parameters()).dtype}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

dataset = load_dataset("json", data_files=str(CALIB_FILE), split="train")
assert "input_ids" in dataset.column_names, "校准集必须带 input_ids 列"
longest = max(len(ids) for ids in dataset["input_ids"])
assert longest <= MAX_SEQUENCE_LENGTH, f"校准集最长 {longest} token，超过了 max_seq_length"
print(f"校准集 {len(dataset)} 条，列 {dataset.column_names}，最长 {longest} token")

# 这份 checkpoint 除了语言模型，还带视觉塔（model.visual）和 MTP 头（mtp）。
# 校准集是纯文本，视觉塔在量化时收不到激活，缩放系数无从统计；MTP 头不参与推理打分。
# 两部分和 lm_head 一起留在 BF16。re: 前缀表示按正则匹配模块名。
IGNORE = ["lm_head", "re:.*visual.*", "re:.*mtp.*"]

recipe = [
    AWQModifier(),
    QuantizationModifier(
        targets=["Linear"],
        scheme="W4A16_ASYM",
        ignore=IGNORE,
    ),
]

# tokenizer= 必须传。不传的话 llmcompressor 会用 AutoProcessor 从模型目录初始化 processor，
# 而合并目录里只有模型和分词器，没有 preprocessor_config.json，会直接报错。
# 校准集已经带 input_ids，llmcompressor 不会再分词，tokenizer 只用来组 batch。
oneshot(
    model=model,
    tokenizer=tokenizer,
    dataset=dataset,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=len(dataset),
)

model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print("AWQ Quantization finished:", SAVE_DIR)
