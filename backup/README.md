# Qwen3.5-4B-Jev — 决策模型

我用 **2160 条训练数据、2 个 epoch、312 步 LoRA** 做了一次决策模型实验。在与 Intern-Decision 公开榜单一致的五项评测集上，五项简单平均准确率从 base 的 **76.30%** 提到未校准的 **83.37%**；温度校准后为 **83.16%**。Typed Decision 和 ToolACE 两项超过 Jev，但 Hard 仍有明显差距，比较时也要注意 specialist 与零样本等口径差异。

数据共 **2400 条：2160 条训练 + 120 条 dev + 120 条 calibration**，不是 2400 条全部用于训练。

**代码与复现资源**

- 完整代码：[pytrio_jev](https://github.com/pk7j7sqryy-ops/pytrio_jev) / 快速启动：[`start.md`](https://github.com/pk7j7sqryy-ops/pytrio_jev)
- 方法参考：[`09-pytrio-jev`](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/09-pytrio-jev)、[Intern-Decision](https://github.com/InternLM/Intern-Decision)、[Jev 架构逆向](https://archerhume.com/posts/jevs-architecture-unmasked)、[Datawhale AgentJev 教程](https://mp.weixin.qq.com/s/F7i83rn8oDzQ-sg13MKwWA)
- 训练数据：[`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)、[`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE)
- SwanLab：[查看本次实验公开的训练记录](https://swanlab.cn/@js9527/agentic-rl-lab-pytrio-jev/v1/8w9aka/runs?utm_source=website_qr&utm_medium=qr_scan)
- PyTRIO：[官网](https://pytrio.com) / [官方文档](https://docs.pytrio.com/docs)

## 目录

- [1. 什么是 Jev](#what-is-jev)
  - [1.1 定位与使用方式](#jev-positioning)
  - [1.2 一个售后判断例子](#jev-example)
  - [1.3 为什么我关注这类模型](#jev-background)
- [2. 实验结果](#experiment-results)
- [3. 项目结构](#project-structure)
- [4. 数据准备](#data-preparation)
  - [4.1 来源与切分](#data-splits)
  - [4.2 评测集](#evaluation-datasets)
- [5. 数据处理与稀疏监督](#data-processing)
  - [5.1 数据长什么样：canonical record](#canonical-record)
  - [5.2 三种题型与标签归一化](#question-types)
  - [5.3 compile_record → encode → build_sft_datum](#encoding-pipeline)
  - [5.4 decision 占位符：为什么要它](#decision-placeholder)
  - [5.5 build_sft_datum：拼出训练样本](#sft-datum)
  - [5.6 训练 input 与 target 示例](#training-example)
  - [5.7 loss 对齐：为什么中间引号闭合不算 loss](#loss-alignment)
- [6. 训练流程](#training-flow)
- [7. 推理流程](#inference-flow)
  - [7.1 总体流程与输入](#inference-overview)
  - [7.2 _field_logprobs：提取候选分数](#field-logprobs)
  - [7.3 中间处理结果](#intermediate-results)
  - [7.4 受限 softmax](#restricted-softmax)
  - [7.5 believe：分布确定性分数](#believe)
  - [7.6 最终输出](#inference-output)
- [8. 温度校准与评测](#calibration-evaluation)
  - [8.1 为什么校准](#calibration-motivation)
  - [8.2 指标定义](#evaluation-metrics)
  - [8.3 ECE 与 Brier 示例](#metric-examples)
  - [8.4 温度拟合结果](#calibration-results)
  - [8.5 评测结果与限制](#evaluation-results)
- [9. 快速上手](#quick-start)
- [10. 关键设计决策](#design-decisions)
- [11. 部署：从 PyTRIO LoRA 到在线推理](#deployment)
  - [11.1 两条推理路线](#deployment-options)
  - [11.2 保留受限 softmax](#deployment-restricted-softmax)
  - [11.3 部署后评测](#deployment-evaluation)
  - [11.4 FastAPI + vLLM 数据处理流程](#deployment-data-flow)
  - [11.5 FastAPI Docker 化部署流程](#deployment-docker-flow)
  - [11.6 压力测试](#deployment-stress-test)
- [附录 A：两种温度优化方法](#temperature-methods)
  - [A.1 数据只收集一次](#collect-instances)
  - [A.2 黄金分割法：试温度、比较平均 NLL](#golden-section)
  - [A.3 牛顿法：用梯度和曲率更新温度](#newton-method)
  - [A.4 两种方法对比](#methods-comparison)

<a id="what-is-jev"></a>
## 1. 什么是 Jev

<a id="jev-positioning"></a>
### 1.1 定位与使用方式

按 Jev 的官方介绍，它并非生成式大语言模型（LLM），而是面向 Agent、软件执行循环的「System One 快速决策模型」。它不输出自由文本、思维链，而是直接输出经过校准概率的结构化决策，专门承担 Agent 流程里的判断、路由、校验闸门工作。

说人话：它不生成文本 Token，而是直接输出概率的分类决策模型，适合意图识别、路由判定等二选一 / 多选型决策场景。

使用方式是向模型传入一段背景状态（state）以及一组附带固定候选选项的问题（questions），模型仅返回「选择哪个选项、对应置信概率」。本文实现采用候选符号的 logprob 与受限 softmax 完成这一过程，具体见[第 7 节](#inference-flow)。

<a id="jev-example"></a>
### 1.2 一个售后判断例子

```text
示例输入：
状态：客户正在进行商品售后咨询
问题：判断客户当前情绪状态，A 一般，B 紧急，C 非常紧急

示例输出：
选择 A，概率 90%；选项 B，概率 9%；选项 C，概率 1%
```

<a id="jev-background"></a>
### 1.3 为什么我关注这类模型

在OpenRouter 的 "Top models by task" 统计里，**Classification 一个任务就占了全平台 10.4% 的花销**，是 General 类别（31.2%）下最大的单一任务：

![OpenRouter Top models by task：Classification 占全平台 10.4% 花销](./images/openrouter.png)

**只需要一个快、稳、概率可信的决策**。让一个通用大模型每次都想半天再做这种三选一，是拿慢思考做快思考的活。
快思考和慢思考需要协同配合，慢思考负责开放世界的推理与规划，快思考负责高频、固定、可枚举的路由与决策。Jev 这类模型填的就是快思考这一格。

具体到的有多快？
**官方标称端到端 API 延迟：70ms ~ 500ms**（包含模型推理 + 服务层，不含你本地到海外 API 的网络 RTT）jevforagen...

- 最优小输入、少问题场景：下限贴近 **70ms**
- 常规业务（像你刚才 2 条 case 这种，多 question、几百 token 输入）：大多落在 **200–350ms**
- 大上下文 / 大量子问题批量决策：靠近上限 500ms

> 官方对比口径：同分类打分任务，比前沿生成式 LLM **快 40～200 倍**（LLM 这类任务往往是 3s+）

为什么这么快？
	推理是**只跑一次 prefill（单轮前向）、不逐 token 解码，只输出概率，choice/score/noul 多个问题在同一个请求里并行算，不是串行

注意:本**项目仍然要经过 LM head**“，不逐 token 解码”省掉的是**把生成结果不断拼回输入、再继续生成的循环**，不是省掉输出层，省掉了**“生成循环”**

<a id="experiment-results"></a>
## 2. 实验结果

评测集与 Intern-Decision 官方榜单一致：Jevbench 三档 + Typed Decision test + ToolACE 310 条。下表均为 Accuracy（准确率，%），平均列是五项的简单算术平均：

| 模型 | Easy | Original | Hard | Typed | ToolACE | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B（base） | 100.00 | 87.50 | 55.86 | 50.40 | 87.74 | 76.30 |
| **PyTrio-Jev（本文）** | 100.00 | 94.44 | 52.25 | 77.55 | 92.58 | **83.37** |
| **PyTrio-Jev（+温度校准）** | 100.00 | 94.44 | 51.33 | 77.40 | 92.58 | **83.16** |
| Intern-Decision-0.8B | 97.92 | 80.56 | 52.25 | 77.35 | 94.52 | 80.52 |
| Intern-Decision-2B | 100.00 | 84.72 | 63.96 | 79.35 | 96.45 | 84.90 |
| Intern-Decision-4B | 100.00 | 98.61 | 73.87 | 80.55 | 96.45 | 89.90 |
| Jev | 100.00 | 98.61 | 72.07 | 73.35 | 91.29 | 87.06 |
| Laya | 95.83 | 72.22 | 28.83 | 35.95 | 63.87 | 59.34 |

官方数值来自 [Intern-Decision 公开榜单](https://github.com/InternLM/Intern-Decision)。比较时需要注意两个口径差异：

- 官方模型在 Typed Decision 上是**零样本**评测，而我这里是 specialist 模式（train/test 同 workflow）。
- 官方是全参数微调，我这里是 LoRA；数据共 2400 条，其中只有 **2160 条用于训练**，其余为 120 条 dev 和 120 条 calibration。

图中的 Local T=1 对应 PyTrio-Jev（本文），Local T=0.979 对应 PyTrio-Jev（+温度校准）。

![本地模型与公开榜单的准确率对比](./images/benchmark-local.svg)

> 待核对：原总榜的 Hard 校准准确率为 **51.33%**，第 8 节原详细表为 **51.35%**；这里保留两处原始数字，不擅自统一。正温度缩放本身不改变 argmax，校准前后准确率的差异沿用原文的运行间输出差异 / 数值扰动解释，详见[评测结果与限制](#evaluation-results)。

<a id="project-structure"></a>
## 3. 项目结构

```text
jev/
├── 00-prepare-data.py      下载 + 切分数据集（HF）
├── data.py                 数据处理核心：compile_record / Encoder / build_sft_datum
├── train.py                异步 LoRA masked SFT 训练主循环
├── inference.py            受限 softmax 推理
├── calibrate.py            黄金分割法温度校准
├── calibrate_newton.py     牛顿法温度校准
├── eval.py                 准确率、ECE 与 Brier 评测
├── cyber-security-data.py  额外数据源（安全告警，流式采样 200 条）
├── templates/qwen3_5_jev.jinja   钉死的 chat template
├── prompt/                 提示词文件（data / sft 两类）
└── datasets/
    ├── train.jsonl         训练集（typed-decisions 960 + ToolACE 1200）
    ├── dev.jsonl           早停评估集（120 条）
    ├── calibration.jsonl   温度拟合集（120 条）
    └── eval/*.jsonl        五个评测基准
```

<a id="data-preparation"></a>
## 4. 数据准备

<a id="data-splits"></a>
### 4.1 训练来源与切分

`00-prepare-data.py` 从 HuggingFace 拉两个数据集，统一转成 **canonical record** 格式。

| 来源 | 用途 | 切分 |
| --- | --- | --- |
| `LocalLLaMA/typed-decisions` | 训练数据 | typed-decisions train 切出 960 案例 |
| `Team-ACE/ToolACE` | 训练数据 | 采样 1200 条，避开 eval 集 |
| `LocalLLaMA/typed-decisions` | 训练验证数据 | typed-decisions 案例级切分 120 案例（选优用） |
| `LocalLLaMA/typed-decisions` | 温度校准数据 | typed-decisions 案例级切分 120 案例（温度拟合用） |

因此训练集为 `960 + 1200 = 2160` 条，加上 dev 和 calibration 后总计 `2160 + 120 + 120 = 2400` 条。dev 用于早停和选优，calibration 独立用于温度拟合，二者不计入训练条数。

<a id="evaluation-datasets"></a>
### 4.2 评测集

| 基准 | 规模 | Intern-Decision-4B 参考 |
| --- | ---: | ---: |
| Jevbench Easy | 48 | 100.00% |
| Jevbench Original | 72 | 98.61% |
| Jevbench Hard | 111 | 73.87% |
| Typed Decision test | 400 案例 / 2000 题 | 80.55% |
| ToolACE | 310 | 96.45% |

<a id="data-processing"></a>
## 5. 数据处理与稀疏监督

<a id="canonical-record"></a>
### 5.1 数据长什么样：canonical record

一条记录包含四块：**状态**（state）、**问题**（questions）、**答案**（targets），外加一个 id。

```jsonc
{
  "id": "tr_security_incidents_000178",
  "state": {                      // 案情：给模型看的输入事实
    "alert":   { "description": "...", "evidence": "...", "rule": "mass_download" },
    "context": { "asset_criticality": "medium", "change_window_active": true, "source_on_allowlist": false },
    "history": { "credential_rotation_days_ago": 3, "distinct_countries_30d": 4, "logins_30d": 688, "prior_alerts_90d": 0 },
    "principal": { "mfa_enrolled": true, "name": "svc-analytics-473", "privileges": ["repo:read"], "type": "ci_runner" }
  },
  "questions": {                  // 要判断哪些字段、各有哪些选项
    "credential_compromise": { "type": "noul",   "instructions": "..." },
    "disposition":          { "type": "choice", "criteria": { "close_benign": "...", "contain": "...", "investigate": "...", "monitor": "..." } },
    "severity":             { "type": "score",  "criteria": ["Negligible...", "Low...", "Moderate...", "High...", "Critical..."] },
    "true_positive":        { "type": "noul",   "criteria": { "false": "...", "true": "..." } },
    "urgency":              { "type": "score",  "criteria": ["...", "...", "...", "..."] }
  },
  "targets": {                    // 正确答案
    "credential_compromise": { "label": "true" },
    "disposition":          { "label": "investigate" },
    "severity":             { "label": "2" },
    "true_positive":        { "label": "true" },
    "urgency":              { "label": "2" }
  }
}
```

<a id="question-types"></a>
### 5.2 三种题型与标签归一化

每个字段都有一个 `type`，决定选项怎么展开成符号。这一步发生在数据处理阶段，训练和推理共用同一套映射。

| 题型 | 含义 | 选项展开方式 | 符号来源 |
| --- | --- | --- | --- |
| `choice` | 从若干选项中选一个 | `criteria` 字典的 key 按**插入序** | A, B, C, … |
| `score` | 打分（0~N 等级） | `criteria` 列表按**等级序** | A, B, C, … |
| `noul` | 二值判断（yes/no） | 固定 `[no, yes]` | A=no, B=yes |

> 符号表是固定的 62 个单 token 符号：`A-Z` + `a-z` + `0-9`（`ANSWER_SYMBOLS`）。因为服务端词表不可扩展，选符号必须用词表里已有的**单 token**，才能精确映射到 token id。

标签归一化（`normalize_label`）：`noul` 型的 `true/false/1/0` 统一归一成 `yes/no`；其他题型直接转字符串。这样「标签 → 选项值 → 下标 → 符号」是一条干净链路。

<a id="encoding-pipeline"></a>
### 5.3 compile_record → encode → build_sft_datum

数据从「一条结构化记录」到「模型可训练的一个样本」，走三步：

```text
canonical record
    │
    ▼
compile_record：展开题型、选项与标签，建立字段和符号映射
    │
    ▼
encode：文本 → 固定 chat template → tokens → markers
    │
    ▼
build_sft_datum：构建 model_input、target_tokens 与 weights
```

最终需要三组数据：

- `model_input = ids[:-1]`：去掉最后一个 token，作为模型输入。
- `target_tokens = ids[1:]`：作为 next-token 预测目标，与输入错开一位，其中答案位置被覆盖成正确符号 token id。
- `weights`：只在答案预测位置为 `1`，其余全为 `0`。

<a id="decision-placeholder"></a>
### 5.4 decision 占位符：为什么要它

**`decision` 占位符是用来「标记位置」的，不是用来「当答案」的。**

训练时模型最终需要三样东西：`ids[:-1]`（输入）、`ids[1:]`（预测目标）、`weights`（哪些位置要监督）。前两个都好确定，唯独 **weights 不好定**——因为我要「只监督答案符号」，得知道答案符号到底在 token 流的哪个位置。

`decision` 占位符就是干这个的，它有两个作用：

1. **定位（markers）**：`decision` 在 Qwen3.5 词表里是单 token（id 61781），且正文里几乎不会作为独立 token 出现。在骨架里扫它的命中位置，就能精确知道「每个字段的答案该落在哪」，得到 markers。
2. **替换监督目标**：模型需要预测的是 A/B/C 这些符号，不是 `true` / 选项文本 / 分数。markers 让「把目标中的答案位置从 `decision` 覆盖成正确符号 id」这件事变成一行代码；输入骨架仍保留占位符。

**为什么不用「全 token 监督」替代占位符？** 每个 token 都算 loss 虽然省事，但会把训练信号浪费在「学格式」上，决策能力被稀释。占位符让「只监督 5 个符号」从「很难」变成「一行代码」。**占位符不是训练的必要条件，而是「稀疏监督」的工程实现手段。**

<a id="sft-datum"></a>
### 5.5 build_sft_datum：拼出训练样本

`build_sft_datum(record)` 把编码好的东西拼成 PyTRIO 的 `Datum`，核心处理如下：

```python
encoded = self.encode(record)
ids = encoded["ids"]
target_tokens = list(ids[1:])          # 预测目标 = 输入错开一位
weights = [0.0] * len(target_tokens)  # 默认全 0
for field, symbol in encoded["targets"].items():
    position = encoded["markers"][field] - 1  # marker 前一位置
    target_tokens[position] = self.symbol_token_id(symbol)  # 覆盖成正确符号 id
    weights[position] = 1.0  # 只有这里算 loss
```

**为什么是 `marker - 1`？** 因为 `markers[field]` 指向的是 `decision` 这个占位 token 的位置，而「预测答案符号」这件事发生在它**前一个位置**——模型在这个位置读的是前面的引号 `"`，要预测的下一个 token 才是答案符号，详见[loss 对齐图示](#loss-alignment)。

<a id="training-example"></a>
### 5.6 训练 input 与 target 示例

下面用同一条售后记录展示输入与目标。按选项映射，正确答案依次是：`team=A`（billing）、`urgency=C`（等级 2）、`refund_requested=B`（yes）。

**输入骨架（token 化和 `ids[:-1]` 切片前的文本）**：

```text
<|im_start|>system
You are a careful decision assistant. Use the state and decision schema in the user message to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object mapping each field name to its chosen symbol. Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text.<|im_end|>
<|im_start|>user
Return one answer for every field using the supplied answer symbols.

## State
{
  "customer_message": "I bought headphones yesterday and noticed today that I was charged twice. Please refund the extra charge as soon as possible."
}
## Decision schema
team: Which team should handle this ticket?
    A = billing: Payments and refunds
    B = delivery: Shipping and delivery
    C = technical: Product technical support
urgency: Choose the priority for handling this ticket.
    A = 0: Low: general inquiry
    B = 1: Medium: an issue requiring follow-up
    C = 2: High: a financial issue such as a duplicate charge
refund_requested: Does the customer explicitly request a refund?
    A = no: The answer is no (negative, or disagree with the claim).
    B = yes: The answer is yes (affirmative, or align with the claim).<|im_end|>
<|im_start|>assistant
<think>

</think>

{
    "team": "decision",
    "urgency": "decision",
    "refund_requested": "decision"
}<|im_end|>
```

对应 token 列表只展示首尾，`...` 表示中间省略，不是完整实测输入，也不是可直接送入模型的 token 列表：

```python
ids = [248045, 8678, 198, ..., 248046, 198]
model_input = ids[:-1]  # 示意：[248045, 8678, 198, ..., 248046]
```

- `248045` → `<|im_start|>`
- `248046` → `<|im_end|>`
- `198` → `\n`（换行符）
![[Pasted image 20261128161431.png]]
**`target_tokens` 的可读示意**：先取 `ids[1:]`，再将答案位置覆盖为正确符号 token id。下面保留文本结构帮助理解；实际错开的是一个 token，不是一个字符或一行。

```text
system
You are a careful decision assistant. Use the state and decision schema in the user message to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object mapping each field name to its chosen symbol. Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text.<|im_end|>
<|im_start|>user
Return one answer for every field using the supplied answer symbols.

## State
{
  "customer_message": "I bought headphones yesterday and noticed today that I was charged twice. Please refund the extra charge as soon as possible."
}
## Decision schema
team: Which team should handle this ticket?
    A = billing: Payments and refunds
    B = delivery: Shipping and delivery
    C = technical: Product technical support
urgency: Choose the priority for handling this ticket.
    A = 0: Low: general inquiry
    B = 1: Medium: an issue requiring follow-up
    C = 2: High: a financial issue such as a duplicate charge
refund_requested: Does the customer explicitly request a refund?
    A = no: The answer is no (negative, or disagree with the claim).
    B = yes: The answer is yes (affirmative, or align with the claim).<|im_end|>
<|im_start|>assistant
<think>

</think>

{
    "team": "A",
    "urgency": "C",
    "refund_requested": "B"
}<|im_end|>
```

对应的切片示意为：

```python
target_tokens = list(ids[1:])  # 示意：[8678, 198, ..., 248046, 198]
# 随后按 markers[field] - 1，将三个答案位置分别覆盖成 A、C、B 的 token id。
```

**稀疏 loss（Brief Loss）** 只作用于这三个答案符号，其他位置权重为 `0`：

```jsonc
{
  "team": "A",              // 只监督 A 对应的预测位置，weight=1
  "urgency": "C",           // 只监督 C 对应的预测位置，weight=1
  "refund_requested": "B"   // 只监督 B 对应的预测位置，weight=1
}
```

<a id="loss-alignment"></a>
### 5.7 loss 对齐：为什么中间引号闭合不算 loss

用最后一个字段的答案 `B` 举例，位置关系如下。图中 `1` 表示参与 loss，`0` 表示不参与 loss；位置编号仅作对齐示意。

```text
位置:     ...  835         836           837         838   ...
模型读:   ...  引号"      decision      引号"        逗号,   ...
模型预测:      B          → 引号"      → 逗号,       → ...
weight:        1           0             0            0
```

模型在位置 835（读到引号 `"`）预测答案符号 `B`——**这一个位置算 loss**。而位置 836 预测的是「闭合引号」、837 预测「逗号」……这些是 JSON 格式的固有内容，**不算 loss**。

**根本原因：这里用一次前向传播提取各字段的决策分数，不需要通过逐 token 生成来完成 JSON 的「闭合」——每个字段只监督一个值（一个符号）。** 引号、逗号这些格式 token 的预测不参与监督，权重置 `0`。

> 更精确地讲：用于预测答案的前一位置读到的是引号 `"`，不是 `decision`。`decision` 在输入骨架中扮演「占位 + 定位」的角色；被覆盖的是监督目标中的相应位置，它不作为答案监督目标出现。

<a id="training-flow"></a>
## 6. 训练流程

| 项目         | 配置                                      |
| ---------- | --------------------------------------- |
| Base 模型    | `Qwen/Qwen3.5-4B`                       |
| 训练方式       | LoRA rank 32（mlp/attn/unembed），原版为全参数微调 |
| 数据         | 2160 条 × 2 epoch                        |
| batch size | 16（每步约 45 个监督 token）                    |
| 学习率        | `1e-4`                                  |
| 总步数        | 270（每 epoch 末自动保存权重）                    |
| 框架         | PyTRIO 0.2.9，全异步 API                    |
*完整的交互式曲线见 [SwanLab 训练记录](https://swanlab.cn/@js9527/agentic-rl-lab-pytrio-jev/v1/8w9aka/runs?utm_source=website_qr&utm_medium=qr_scan)。*
![[Pasted image 20261127202423.png]]
`train.py` 是一个 **异步 LoRA masked SFT** 训练循环。理解了数据处理后，整个循环就比较直接：

```text
加载 train/dev JSONL
   │
   ├─ 从头训练：create_lora_training_client(base_model, rank, seed)
   │  或续训：create_training_client_from_state_with_optimizer(resume_from)
   │
   ├─ 每个 epoch：shuffle → 按 batch 切片
   │     ├─ 每条 record → encoder.build_sft_datum(record)   ← 数据在这里被编码
   │     ├─ forward_backward_async(datums, "cross_entropy")  ← 前向 + 反向
   │     └─ optim_step_async(adam_params)                    ← 更新
   │
   ├─ 定期：save_weights（推理权重 + 训练状态双份）
   └─ 定期：dev 集前向算 loss → 早停判断
```

几个值得注意的工程点：

- **双份存档**：每个存档点同时保存「推理权重（LoRA，给采样用）」和「训练状态（含优化器，给断点续训）」。
- **异步流水线**：`forward_backward_async` 提交后不等待，loss 计算和 SwanLab 上报交给后台 task，训练不断流。
- **早停**：按 `dev_eval_interval`（占总 step 比例）周期性跑 dev loss，连续 `early_stop_patience` 个评估点没创新低就停。
- **masked loss 对齐**：dev 评估和训练 loss 同构，都是 `loss_sum / supervised_tokens`，只监督决策位置。

<a id="inference-flow"></a>
## 7. 推理流程

<a id="inference-overview"></a>
### 7.1 总体流程与输入

推理不生成答案文本，而是**一次前向，读出所有字段的候选概率**。

```text
encoder.encode(record, include_targets=False)   ← 同样的 prompt（骨架仍带 decision 占位）
        │
        ▼
sampling_client.sample(...)                    ← max_tokens=1，要 topk_prompt_logprobs
        │                                        （在 marker 位置读候选 token 的 top-k 分布）
        ▼
_field_logprobs：每个字段，从 top-k 里取候选符号的 logprob
        │                                        （候选没进 top-k 时，用 floor = min(topk)-10 近似）
        ▼
受限 softmax（可加温度）→ 每个字段的概率分布
        │
        ▼
_build_decisions：按题型出预测结果
        ├─ choice → 最高概率选项
        ├─ noul   → p_yes（yes 概率）及预测
        └─ score  → 期望分（各等级概率加权求和）及预测
```

关键点：

- **训练和推理对齐**：`topk_prompt_logprobs[m]` 是「给定前 m 个 token，第 m 个 token 的分布」（按零基索引）。marker 恰好在第 m 位，读取的就是训练时由前一位置预测的答案分布。
- **受限 softmax**：只对该字段的候选符号（如 `A/B/C/D`）重新归一化，保证输出一定是合法选项。
- **置信度 `believe`**：按题型从候选概率分布计算 `[0, 1]` 内的分数；它是分布确定性的指标，不是经过校准的正确率概率，也不执行阈值拒答。

训练时，输入保留占位符，监督目标是具体选项符号；
推理时，同样输入带占位符的骨架，读取各占位位置候选 token 的 top-k logprob，再做受限 softmax 和 argmax 选择。推理使用完整 `ids`，不像训练构建 `model_input` 时那样去掉最后一位。

![受限 softmax 推理](./images/inference-principle.png)

每个位置的 top-k 输出概率如下面的列表。这里同样只展示局部，不是完整响应：

```python
[
    None,
    [(846, -0.20170411467552185), (8678, -1.7017041444778442), (1785, -9.076704025268555)],
    [(198, -0.01624806970357895), (248046, -4.2662482261657715), (271, -6.6412482261657715)],
    ...,
]
```

<a id="field-logprobs"></a>
### 7.2 _field_logprobs：提取候选分数

```python
def _field_logprobs(encoder: Encoder, encoded: dict, response) -> dict:
    """从一次前向的 topk_prompt_logprobs 提取各字段候选符号的 logprob。

    topk_prompt_logprobs[m] 是「给定前 m 个 token，第 m 个 token 的分布」。
    marker 在第 m 位，所以该位置就是训练时监督的预测点。
    候选未进 top-k 时按 floor = min(topk) - 10 近似（约等于概率 0）。
    """
    assert response.input_tokens == len(encoded["ids"]), "本地/远端 prompt 长度不一致"
    fields: dict[str, dict[str, float]] = {}
    for field, position in encoded["markers"].items():
        # 读取该字段答案占位符位置的候选 token logprob。
        topk = dict(response.topk_prompt_logprobs[position])
        # 候选 token 未出现在 top-k 时，用低分近似其概率为 0。
        floor = min(topk.values()) - 10.0
        fields[field] = {
            symbol: topk.get(encoder.symbol_token_id(symbol), floor)
            for symbol, _, _ in encoded["options"][field]
        }
    return {"encoded": encoded, "logprobs": fields}
```

<a id="intermediate-results"></a>
### 7.3 中间处理结果

下面是另一条中文投诉记录的中间结果。**`ids` 是省略了中间 token 的展示示意**，`...` 不代表一个实际 token；markers 保留原示例中的位置编号。因此不能把它读成「只有 3 个 token，却访问第 343 等位置」的完整实测输入，也不能直接将此片段送入模型。

```python
{
    'encoded': {
        'messages': [{
            'role': 'system',
            'content': 'You are a careful decision assistant. Use the state and decision schema in the user message to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object mapping each field name to its chosen symbol. Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text.'
        }, {
            'role': 'user',
            'content': 'Return one answer for every field using the supplied answer symbols.\n\n## State\n{\n  "customer_message": "真是太感谢你们了，订单晚到了三天，还顺便多扣了一笔钱，服务真周到。我倒也不是非要你们马上处理，毕竟等账单越滚越大也挺有意思的。"\n}\n## Decision schema\nteam: 应该由哪个团队处理这条投诉？\n    A = billing: 账单、重复扣款和退款\n    B = delivery: 订单延迟、配送和物流问题\n    C = technical: 产品或技术故障\nurgency: 这条投诉的处理优先级是什么？\n    A = 0: 低：一般咨询或不紧急的问题\n    B = 1: 中：需要跟进，但暂时没有明显紧急风险\n    C = 2: 高：涉及资金损失或需要尽快处理的问题\nrefund_requested: 客户是否明确要求退还多扣的钱？\n    A = no: The answer is no (negative, or disagree with the claim).\n    B = yes: The answer is yes (affirmative, or align with the claim).'
        }, {
            'role': 'assistant',
            'content': '{\n    "team": "decision",\n    "urgency": "decision",\n    "refund_requested": "decision"\n}'
        }],
        'fields': ['team', 'urgency', 'refund_requested'],
        'options': {
            'team': [('A', 'billing', '账单、重复扣款和退款'), ('B', 'delivery', '订单延迟、配送和物流问题'), ('C', 'technical', '产品或技术故障')],
            'urgency': [('A', '0', '低：一般咨询或不紧急的问题'), ('B', '1', '中：需要跟进，但暂时没有明显紧急风险'), ('C', '2', '高：涉及资金损失或需要尽快处理的问题')],
            'refund_requested': [('A', 'no', 'The answer is no (negative, or disagree with the claim).'), ('B', 'yes', 'The answer is yes (affirmative, or align with the claim).')]
        },
        'targets': None,
        'ids': [248045, ..., 248046, 198],
        'markers': {
            'team': 343,
            'urgency': 352,
            'refund_requested': 361
        }
    },
    'logprobs': {
        'team': {
            'A': -0.09375613182783127,
            'B': -2.7187561988830566,
            'C': -4.218756198883057
        },
        'urgency': {
            'A': -2.5136938095092773,
            'B': -1.1386936902999878,
            'C': -0.5136936902999878
        },
        'refund_requested': {
            'A': -0.8993051052093506,
            'B': -0.5243051052093506
        }
    }
}
```

<a id="restricted-softmax"></a>
### 7.4 受限 softmax

拿到每个字段候选符号的 logprob 后，只在这些候选中做 softmax，而不是对整个词表重新归一化。若使用温度 `T`，则先把候选分数除以 `T`：

```text
p_i = exp(logprob_i / T) / Σ_j exp(logprob_j / T)
```

这里的 `j` 只遍历当前字段的合法候选。随后用原有映射将 A/B/C 还原为 `billing`、等级 `2` 或 `yes` 等标签，再按题型构建输出。温度调整的是概率分布的锐度，不是随机采样。

<a id="believe"></a>
### 7.5 believe置信度：分布确定性分数

为什么还要加 `believe`？比如模型对三个选项给出约 33%、33%、33%，虽然总能取到一个最大值，但实际上并没有明确偏好。对这种均匀分布，`choice` 的 `believe` 为 `0`，方便后端做意图识别时区分「分布集中」与「拿不准」。它不能直接证明这次判断是否正确。

各题型的计算含义如下：

- `noul`：`|2·p_yes - 1|`，yes/no 越接近五五开，分数越低。
- `choice`：将最大候选概率相对均匀分布的超出幅度归一化：`max(0, (p_max - 1/n) / (1 - 1/n))`。
- `score`：先找概率最高的等级，再计算概率加权的等级距离 `spread`；代码以等级中点为参照计算均匀分布下的平均距离 `uniform_spread`，再归一化为 `max(0, 1 - spread / uniform_spread)`。概率集中在某个等级时分数高，分布越分散，分数越低。
- 空分布返回 `0`；只有一个候选时返回 `1`（`noul` 仍按 yes 概率公式计算）。

```python
def _computer_believe(kind: str, probabilities: dict[str, float]) -> float:
    """根据题型和候选概率计算置信度。"""
    if not probabilities:
        return 0.0

    values = list(probabilities.values())
    if kind == "noul":
        return float(abs(2 * probabilities["yes"] - 1))

    if kind == "score":
        levels = [probabilities[level] for level in sorted(probabilities, key=int)]
        count = len(levels)
        if count == 1:
            return 1.0
        most_likely = max(range(count), key=levels.__getitem__)
        spread = sum(
            probability * abs(index - most_likely)
            for index, probability in enumerate(levels)
        )
        uniform_spread = (
            sum(abs(index - (count - 1) / 2) for index in range(count)) / count
        )
        return float(max(0.0, 1.0 - spread / uniform_spread))

    count = len(values)
    if count == 1:
        return 1.0
    return float(max(0.0, (max(values) - 1 / count) / (1 - 1 / count)))
```

<a id="inference-output"></a>
### 7.6 最终输出

前面中文投诉记录的最终输出如下。`probabilities` 是候选概率，`prediction` 是最高概率标签；`score` 还提供期望分，`noul` 还提供 `p_yes`。`believe` 是上一节定义的分布确定性分数，不能与候选概率或实际正确率混为一谈。

```json
{
  "team": {
    "type": "choice",
    "probabilities": {
      "billing": 0.9186083212294024,
      "delivery": 0.0665437591373926,
      "technical": 0.014847919633204955
    },
    "prediction": "billing",
    "believe": 0.8779124818441034
  },
  "urgency": {
    "type": "score",
    "probabilities": {
      "0": 0.08101013695167852,
      "1": 0.32040134517300634,
      "2": 0.5985885178753151
    },
    "expected_score": 1.5175783809236365,
    "prediction": "2",
    "believe": 0.27636757138545487
  },
  "refund_requested": {
    "type": "noul",
    "probabilities": {
      "no": 0.4073334000459302,
      "yes": 0.5926665999540697
    },
    "p_yes": 0.5926665999540697,
    "prediction": "yes",
    "believe": 0.18533319990813935
  }
}
```

<a id="calibration-evaluation"></a>
## 8. 温度校准与评测

<a id="calibration-motivation"></a>
### 8.1 为什么校准

模型输出 90%，实际正确率却可能只有 80%，也可能存在低估。我的理解是：如果概率存在夸大或缩小，后续决策阈值就可能不准——比如意图识别到底应该用 90% 还是 80% 作为判断阈值？因此，除了答案有没有选对，还要评估概率是否可信，并在独立数据上做校准。

这里校准的是受限 softmax 的候选概率，而不是把 `believe` 变成「正确率概率」。

<a id="evaluation-metrics"></a>
### 8.2 指标定义

评测同时关注**决策是否选对**和**概率是否可信**。`eval.py` 对每条记录中的每个决策字段分别统计，因此 `decisions` 是字段级决策数，不一定等于 JSONL 记录数。

| 指标                                     | 衡量什么                      | 计算方法                                                                | 趋势   |
| -------------------------------------- | ------------------------- | ------------------------------------------------------------------- | ---- |
| ECE（Expected Calibration Error，期望校准误差） | 置信度与实际正确率是否匹配             | 以 `max(P)` 为置信度，分为 10 个等宽区间；对每个区间计算「平均置信度与实际正确率之差的绝对值」，再按区间样本占比加权求和 | 越低越好 |
| Brier Score（布里尔分数）                     | 候选概率分布与真实 one-hot 标签的平方误差 | 每个决策对所有候选计算 `(p - y)^2` 并求和，再对决策取平均；正确候选 `y=1`，其他候选 `y=0`           | 越低越好 |

<a id="metric-examples"></a>
### 8.3 ECE 与 Brier 示例

**ECE：模型说的把握，和实际正确率是否匹配？**

模型不只给答案，也会给各候选答案的概率。ECE 检查这些概率能不能代表真实正确率：模型说「我有 80% 把握」的那些决策，实际是否真的约有 80% 正确，还是夸大了、缩小了？

代码用最大候选概率作为该次决策的置信度，接着把置信度分进 10 个区间：`[0, 0.1)`、`[0.1, 0.2)`，一直到 `[0.9, 1.0]`。每个区间计算：

1. 该区间内的平均置信度。
2. 该区间内的实际正确率。
3. 二者差距的绝对值，再按该区间包含的决策占比加权。

例如某个区间里有 20 条决策，平均置信度为 `0.8`，但实际只对了 14 条，正确率为 `0.7`。该区间差距是 `0.1`，再乘以它在全部决策中的占比，就是这个区间对 ECE 的贡献。

ECE 越低越好；`0` 表示这些分桶上的平均置信度与实际正确率一致，但不代表每条预测概率都完全准确。
我的理解是：ECE 描述概率在分桶统计上的准确性，越低，说明概率整体上的夸大或缩小越少。

**Brier Score：逐条看整个概率分布与答案的距离。**

ECE 只看分桶后的「平均置信度与平均正确率」，可能掩盖单条预测的概率偏差。Brier Score 则逐条、逐候选项检查概率与真实结果的距离。

对每次决策的每个候选标签，正确标签的真实值记为 `1`，其他标签记为 `0`；计算各候选的平方误差之和，最后对所有决策取平均。比如标准答案是 A，one-hot 为 `(1, 0)`：

```text
模型给 P(A)=0.8，P(B)=0.2：
(0.8 - 1)^2 + (0.2 - 0)^2 = 0.08

如果模型反而给 P(A)=0.4，P(B)=0.6：
(0.4 - 1)^2 + (0.6 - 0)^2 = 0.52
```

第二种误差更大，所以 Brier 越低越好。它同时惩罚答错和概率给得不合理；多分类时，代码把所有候选标签的平方误差相加。
我的理解是：它类似 MSE 均方误差，越小，说明预测分布与目标越接近。

<a id="calibration-results"></a>
### 8.4 温度拟合结果

做法是温度缩放（temperature scaling）：在独立的 **120 案例 / 600 题 calibration 集**上拟合共享温度，使平均 NLL 最小。项目已有黄金分割和牛顿法两种实现，详见[附录 A](#temperature-methods)；这里不指定本次结果具体由哪一种算法得到。

拟合得到 **T = 0.979**，NLL 从 **0.48419** 降到 **0.48410**，校准结果如下：

![温度校准前后的概率校准结果](./images/calibration-local.svg)

<a id="evaluation-results"></a>
### 8.5 评测结果与限制

| Suite | Decisions | T=1 Accuracy | T=0.979 Accuracy | T=1 ECE | T=0.979 ECE | T=1 Brier | T=0.979 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jevbench Easy | 48 | 100.00% | 100.00% | 0.0021 | 0.0020 | 0.0002 | 0.0001 |
| Jevbench Original | 72 | 94.44% | 94.44% | 0.0334 | 0.0285 | 0.0739 | 0.0735 |
| Jevbench Hard | 111 | 52.25% | 51.35% | 0.1741 | 0.1796 | 0.5856 | 0.5901 |
| Typed Decisions | 2,000 | 77.55% | 77.40% | 0.0348 | 0.0357 | 0.3174 | 0.3180 |
| ToolACE | 310 | 92.58% | 92.58% | 0.0386 | 0.0360 | 0.1233 | 0.1229 |
| **五项简单平均 Accuracy** | — | **83.37%** | **83.16%** | — | — | — | — |

解读这组结果时，我会保留以下限制：

- **平均口径**：平均 Accuracy 是五个 suite 准确率的简单算术平均，不是按 `decisions` 加权后的总体准确率。
- **目标不同**：温度是在独立 calibration split 上以最小化 NLL 为目标拟合，不能保证每个测试 suite 的 ECE、Brier 或 Accuracy 都改善。
- **本次变化**：T=0.979 在 Original、Easy、ToolACE 的 ECE/Brier 略有改善，但 Hard、Typed Decisions 的这两项指标略差；整体平均 Accuracy 比 T=1 低 0.21 个百分点。
- **准确率差异的解释**：对同一组固定候选分数，正温度缩放理论上不改 argmax。这些 Accuracy 差异应视为运行间输出差异 / 数值扰动，不能归因于温度本身。
- **原始数字待核对**：本表 Hard 校准准确率为 **51.35%**，第 2 节总榜为 **51.33%**，两处均保留原值，待核对原始记录。

```text
本地对照（五项 suite 简单平均 Accuracy）
T=1.000   83.37%  ██████████████████████████████████████████████
T=0.979   83.16%  █████████████████████████████████████████████
```

<a id="quick-start"></a>
## 9. 快速上手

以下命令**统一从 `jev/` 目录执行**，脚本名均相对于该目录；这里仅列出命令供复现。

```bash
# 准备数据
python 00-prepare-data.py

# 小规模测试
python train.py --max-samples 128 --batch-size 16 --epochs 1 --save-every 0 --swanlab-mode disabled

# 正式训练
python train.py --epochs 2 --batch-size 16 --save-every 100 --swanlab-mode online

# 换基座模型（experiment/weights 名字自动跟随）
python train.py --base-model Qwen/Qwen3.5-9B --epochs 2

# 推理（将 trio://... 替换为实际权重路径；不传 --weights 则评 base 模型）
python inference.py --weights trio://...
```

<a id="design-decisions"></a>
## 10. 关键设计决策

| 决策 | 原因 |
| --- | --- |
| 用符号 A/B/C 而非原始标签文本 | 结构化输出，候选集小且可控 |
| `decision` 占位符 | 单 token 占位符，精确标记答案位置，实现稀疏监督 |
| 只监督 marker 前一位置 | 训练信号集中在「决策」上，不被格式 token 稀释 |
| 推理用受限 softmax 而非生成 | 一次前向出全部字段概率，快且输出必合法 |
| 训练无温度、无采样 | 交叉熵直接对 logits 算确定性 loss，目标确定，不需要从分布采样 |
| 温度仅在推理后处理出现 | 只做概率标定（锐度调整），不改 argmax、不做随机采样 |
| `markers[field] - 1` 定位 | 预测发生在占位符的前一位（读引号、预测符号） |
| 双份存档（推理权重 + 训练状态） | 兼顾采样与断点续训 |
| 异步前向/反向 + 后台 loss 上报 | 训练流水线不断流，提高吞吐 |
| dev 集与训练 loss 同构 | 早停判断准确，评估与训练目标一致 |

<a id="deployment"></a>
## 11. 部署：从 PyTRIO LoRA 到在线推理

训练产物 `ckpt_<id>/` 是 LoRA adapter，不是完整基础模型。部署时需要匹配的基础模型，以及 adapter 权重和配置：

```text
ckpt_<id>/
├── adapter_config.json         # LoRA rank、alpha、目标模块等，加载/合并需要
├── adapter_model.safetensors   # LoRA 增量权重
├── trio_manifest.json          # PyTRIO 导出元数据，标准 PEFT 加载通常不需要
└── manifest.json               # 导出文件清单，标准 PEFT 加载通常不需要
```

本项目实验使用的基础模型为 `Qwen/Qwen3.5-4B`。部署前应确认 adapter 确实由同一模型版本和 tokenizer 训练得到；当前 adapter 配置中的 `base_model_name_or_path` 可能为空，不能只依靠配置自动推断基础模型。

<a id="deployment-options"></a>
### 11.1 两条推理路线

| 路线                              | 适合场景          | 优点                                               | 代价                                                       |
| ------------------------------- | ------------- | ------------------------------------------------ | -------------------------------------------------------- |
| Python 直接加载 Transformers + PEFT | 本地验证、低并发或快速复现 | 直接得到模型 logits，容易复用本项目的 marker 定位、候选打分和受限 softmax | 模型与业务逻辑通常在同一进程；服务伸缩、批处理和并发管理需要自行实现                       |
| vLLM 服务化                        | 服务器部署、较高并发    | 推理服务与 Jev 业务代码通过接口解耦；更适合连续批处理和服务扩展               | 必须验证模型/LoRA 兼容性，并提供 marker 位置的候选分数；普通生成接口本身不等于受限 softmax |
- **直接用 Transformers + PEFT 加载**：最容易复用当前 Python 推理逻辑，也能直接取 logits；但模型加载、推理、业务代码通常在同一进程里，服务伸缩和高并发优化需要自己处理，工程耦合与运维负担较高。
- **用 vLLM 部署**：模型推理服务与 Jev 业务代码可以通过接口分开，通常更适合连续批处理和高并发推理；但要保留你项目的候选概率逻辑，接口必须能返回 marker 位置上的候选分数。普通聊天接口只返回生成结果，不够。
- 
合并 LoRA 与否是权重加载方式的选择，不会自动改变推理算法：动态 LoRA 加载需要基础模型和 adapter；合并后得到完整模型目录，部署时加载合并模型即可。若采用合并路线，先用 PEFT 加载基础模型和 adapter，执行 `merge_and_unload()`，再保存模型与 tokenizer。合并阶段需要完整的基础模型、`adapter_config.json` 和 `adapter_model.safetensors`。

![[Pasted image 20261128140601.png]]
<a id="deployment-restricted-softmax"></a>![[Pasted image 20261128155152.png]]
### 11.2 保留受限 softmax

本项目不是通过生成自由文本来做决策。`inference.py` 把每个字段的 `decision` marker 放在输入骨架中，在 marker 对应的预测位置读取候选符号分数，再只对该字段合法候选做 softmax：

```text
record
  → Encoder 生成 prompt token IDs、marker 位置、候选 token IDs
  → 模型对各 marker 位置上的合法候选符号打分
  → 对该字段候选执行 softmax(logprob / temperature)
  → 返回概率分布、预测类别和 believe
```

因此，单纯调用 `generate()` 或 OpenAI 兼容聊天接口，通常只得到生成的 token，不足以恢复完整候选概率。迁移到 vLLM 时，需调用能够对指定 prompt 位置的候选 token IDs 打分的接口，或者使用能取出模型 logits 的接口；打分后仍由本项目代码完成受限 softmax、预测和置信度计算。

#### 指定候选 token ID 的 prompt 位置打分

vLLM 部分版本提供 `prompt_logprob_token_ids` 与 `prompt_logprob_start` 机制：调用方可以传入待评分的候选 token IDs，以及从 prompt 哪个位置开始评分；返回值是这些**指定候选**在相应位置的 logprob。此方式不要求返回完整词表分布，也不需要先取全词表 top-k 再筛选，适合本项目每个 marker 只需评分少量合法答案符号的场景。

概念示意：

```python
SamplingParams(
    max_tokens=1,
    prompt_logprob_token_ids=candidate_ids,
    prompt_logprob_start=score_start,
)
```

该参数组合的准确类型、索引语义和可用接口须以服务器安装的 vLLM 版本为准。相关实现要求可能包括启用 V2 model runner；该功能不一定暴露在 OpenAI 兼容聊天接口上。部署时要确认返回矩阵的行对应哪个 prompt token 的预测，并验证当前 `Encoder` 的 `markers[field]` 与 vLLM 评分起点之间的偏移，确保读取的是**marker 前一位置预测答案符号**的分布。

注意区分两种需求：`prompt_logprob_token_ids` 是对调用方指定的候选 IDs 打分；`prompt_logprobs=K` 通常是请求 prompt 位置的 top-k 候选。Jev 只需要每个字段的合法答案候选分数，前一种更直接；无论采用哪种方式，都必须实测候选覆盖完整且分数位置正确。

vLLM 版本和接口形态会影响候选打分能力。开始部署前必须在目标服务器核对所安装版本的 API，并用单条样本确认：

1. tokenizer、chat template 和 prompt token IDs 与训练/当前 `Encoder` 一致；
2. 每个 marker 的位置索引与 `Encoder` 输出一致，且取分位置确实是预测答案符号的位置；
3. 每个字段的全部合法候选 token ID 都能获得分数，不因 top-k 截断而缺失；
4. 候选分数经本地受限 softmax 后得到有限、归一化的概率分布；
5. 与 PyTRIO 后端相比，单样本候选分数、概率和预测结果符合预期。

若目标 vLLM 版本只能通过 Python 离线接口提供指定候选打分，而没有通过 OpenAI 兼容 API 暴露该能力，可在 vLLM 所在服务器上运行 Jev 推理服务：业务 API 调用本机 vLLM Python 接口取分，再执行本项目的后处理。不要把普通 `/v1/chat/completions` 的文本生成结果当作候选概率。

<a id="deployment-evaluation"></a>
### 11.3 部署后评测

完成单样本打分对齐后，再将 `eval.py` 的模型调用层切换到部署后端；数据适配与指标计算可继续复用。按以下顺序验证：

1. 在固定的单条样本上对齐 token IDs、marker 索引、候选分数、概率分布和预测；
2. 运行小规模 smoke test，检查接口错误、超时、并发和显存；
3. 依次评测 `jevbench_easy`、`jevbench_original`、`jevbench_hard`、`typed_decisions`、`toolace`；
4. 继续统计 Accuracy、ECE、Brier，并记录延迟、吞吐、vLLM 版本、基础模型/adapter 版本、tokenizer/template 与温度；
5. 温度只在 calibration 划分上拟合，test 集在模型和温度冻结后再运行，避免评测泄漏。

建议先以 Python + PEFT 建立单样本正确性基准，再将相同样本送入 vLLM；两边候选打分及输出通过对齐后，再切换完整评测流量。这样把“权重是否正确加载”和“服务化是否保持决策语义”拆开验证。

<a id="deployment-data-flow"></a>
### 11.4 FastAPI + vLLM 数据处理流程

整条链路中，客户端传入的是项目原有的 **canonical record**；vLLM 不负责理解业务 JSON，也不负责生成最终项目格式的结果。FastAPI 做输入编码和输出后处理，vLLM scorer 只负责在指定位置为候选 token 打分。

```text
客户端 / 评测调用方
  │ POST /v1/decide
  │ {"record": canonical_record, "temperature": 1.0}
  ▼
Jev FastAPI
  │ 1. Encoder.compile_record：展开 questions 和合法选项
  │ 2. Encoder.encode：渲染固定 chat template，得到 prompt token IDs
  │ 3. 生成每个字段的 marker 位置和候选符号 token IDs
  │
  │ POST scorer
  │ {prompt_token_ids, markers, candidate_token_ids}
  ▼
vLLM scorer 适配层
  │ 在每个 marker 的答案预测位置读取合法候选的 logprob
  │ 返回 {fields: {字段: {候选 token ID: logprob}}}
  ▼
Jev FastAPI
  │ 4. 每个字段仅对合法候选 logprob 做 softmax(logprob / temperature)
  │ 5. 将 A/B/C 等符号映射回业务值
  │ 6. 计算 prediction、believe，以及 score 的 expected_score / noul 的 p_yes
  ▼
客户端收到项目格式 JSON
```

#### 输入数据怎么走

请求体中的 `record` 沿用第 5.1 节的 canonical record 格式。在线推理只需要 `id`（可选）、`state` 和 `questions`；`targets` 是标准答案，只用于训练或评测，不应作为在线预测输入。

```json
{
  "record": {
    "id": "demo-1",
    "state": {"customer_message": "订单重复扣款，请退还多扣的钱。"},
    "questions": {
      "refund_requested": {
        "type": "noul",
        "instructions": "客户是否明确要求退款？"
      }
    }
  },
  "temperature": 1.0
}
```

#### Encoder 产生什么

Encoder 复用 `data.py` 的编译和 tokenization 规则，生成：

| 数据                           | 用途                                                                               |
| ---------------------------- | -------------------------------------------------------------------------------- |
| `ids`                        | 固定 system/user/assistant 骨架的完整 prompt token IDs，assistant 中仍保留 `decision` marker |
| `markers[field]`             | 字段对应的 marker token 在完整 prompt 中的索引                                               |
| `options[field]`             | 符号、业务值、描述的映射，例如 `A → no`、`B → yes`                                               |
| `candidate_token_ids[field]` | 将每个合法答案符号编码成 tokenizer token ID，供 scorer 查询                                      |

以 `noul` 字段为例，`options` 是 `A → no`、`B → yes`；候选 token IDs 是 A 和 B 各自的 token ID。`decision` 只负责定位答案位置，不会作为最终答案。

#### scorer 请求与响应

FastAPI 向 scorer 发送的请求是 HTTP `POST`。请求行、请求头和请求体如下；其中请求头由 HTTP 客户端根据 `JEV_SCORER_URL` 自动生成，代码未额外配置认证头：

请求行：

```http
POST /score-candidates HTTP/1.1
```

请求头：

```http
Host: <scorer-host>:<port>
Content-Type: application/json
Accept: */*
```

请求体传入完整 prompt token IDs、markers 和每个字段的候选 IDs：

```json
{
  "prompt_token_ids": ["完整 prompt 的 token IDs"],
  "markers": {"refund_requested": 361},
  "candidate_token_ids": {"refund_requested": ["A 的 token ID", "B 的 token ID"]}
}
```

上面的位置和 token ID 只是结构示意，不是固定值。scorer 必须按照目标 vLLM 版本的实际接口，在每个 marker 对应的答案预测位置返回全部合法候选的 logprob。响应约定如下：

状态行：

```http
HTTP/1.1 200 OK
```

响应头：

```http
Content-Type: application/json
```

响应体：

```json
{
  "fields": {
    "refund_requested": {
      "A 的 token ID": -0.90,
      "B 的 token ID": -0.52
    }
  }
}
```

**这里不是让模型生成一段 JSON 再解析。** 查询的是同一次 prompt 前向在各答案位置上对 A/B/C 等候选的分数。不能用普通生成 token 的分数代替，也不能只取可能漏掉合法候选的 top-k 后把缺失项当成正常概率。

#### 后处理与最终结果

FastAPI 收到候选 logprob 后，只在当前字段的合法候选内做 `softmax(logprob / temperature)`，然后把符号概率映射回业务值：

- `choice`：概率分布、最高概率业务选项 `prediction`、`believe`。
- `noul`：`no/yes` 概率、`p_yes`、`prediction`、`believe`。
- `score`：等级概率、最高概率等级 `prediction`、加权期望 `expected_score`、`believe`。

返回对象包含记录 `id`、温度、输入 token 数和各字段 `decisions`。

#### 与当前代码的边界

`jev/vllm-dep/app.py` 已实现 FastAPI 侧的 Encoder 调用、候选 ID 构造、scorer HTTP 调用和上述后处理；`scorer_contract.py` 目前是确定性 mock，只用于检查 API 请求/响应形状。**真实 vLLM scorer 适配器仍需根据目标服务器的 vLLM 版本实现并验证**，不能把 mock 分数当作模型结果。下一步应使用相同样本与 PyTRIO/Transformers 基准逐位置对齐 tokenizer、prompt IDs、marker、候选 IDs、logprob、概率和 prediction。

<a id="deployment-docker-flow"></a>
### 11.5 FastAPI Docker 化部署流程

建议将 Jev FastAPI 业务服务打成独立 Docker 镜像，将 vLLM 模型服务独立运行。这样 API 代码、Python 依赖和模型运行环境相互隔离，可以分别升级和扩缩容；FastAPI 镜像不应包含数 GB 的基础模型权重。

```text
开发机
  │ 编写/测试 FastAPI 代码
  │ docker build
  ▼
FastAPI 镜像
  │ 推送到镜像仓库，或导出后传到服务器
  ▼
服务器
  │ docker pull（或 docker load）
  │ docker run / docker compose up
  ▼
FastAPI 容器（容器内运行 Uvicorn）
  │ 内网 HTTP 请求
  ▼
vLLM scorer（独立进程或独立容器，负责模型与 GPU）
```

推荐分阶段落地：

1. **准备 API 镜像**：镜像中安装 FastAPI、Uvicorn、HTTP 客户端及项目代码依赖；模型权重不要复制进 API 镜像。
2. **准备 tokenizer**：API 启动时仍需 tokenizer 来生成与训练一致的 prompt token IDs。可以在镜像构建/运行时下载，也可以把服务器已有的 tokenizer 目录只读挂载进容器；生产环境优先固定模型 revision，并避免依赖不稳定的在线下载。
3. **配置 scorer 地址**：通过 `JEV_SCORER_URL` 注入 vLLM scorer 的内网地址，不要写死 `127.0.0.1`。容器中的 `127.0.0.1` 指向 API 容器自身；若 FastAPI 和 scorer 在同一个 Compose 网络，使用服务名，例如 `http://vllm-scorer:8001/score-candidates`。若 vLLM 跑在宿主机，需配置容器可达的宿主机地址。
4. **构建并分发镜像**：在开发机执行 `docker build`，推送到服务器可访问的镜像仓库；也可将镜像导出为 tar 后传输，再在服务器 `docker load`。
5. **服务器启动与健康检查**：服务器启动 vLLM scorer 和 FastAPI 容器，先检查 `/health`，再用单条固定样本调用 `/v1/decide`。
6. **验证后再评测**：确认 prompt IDs、marker 位置、候选 token IDs 和 logprob 对齐后，才运行完整评测；不能用 mock scorer 的结果评估模型。

vLLM 是否也容器化取决于服务器环境。如果使用 NVIDIA GPU 容器，需要服务器安装并配置 NVIDIA Container Toolkit；如果 vLLM 已作为宿主机服务运行，FastAPI 容器只需能访问其 scorer 地址。无论采用哪种方式，模型权重都由 vLLM 侧管理，不由 FastAPI 容器重复加载。

> **当前实现状态：** `jev/vllm-dep/app.py` 提供 FastAPI 业务服务骨架，`scorer_contract.py` 是 mock。Docker 化只解决 API 服务的封装与部署，不会自动实现真实 vLLM 候选打分。真实 scorer 适配、Dockerfile/Compose 文件、鉴权与生产安全配置仍需后续完成。


##  测试结果
vllm命令：
vllm serve "/root/autodl-tmp/jev/models/Qwen--Qwen3.5-4B/snapshots/master" \
  --enable-lora \
  --lora-modules "jev-sft=/root/autodl-tmp/jev/models/sft-jev" \
  --max-lora-rank 128 \
  --max-model-len 4096 \
  --max-logprobs 62 \
  --logprobs-mode raw_logprobs \
  --host 127.0.0.1 \
  --port 8088

ssh隧道：
ssh -CNg -L 8088:127.0.0.1:8088 root@xxxxx -p 49368 



![[Pasted image 20261129151259.png]]
输入：
curl -X 'POST' \ 'http://localhost:8099/v1/decide' \ -H 'accept: */*' \ -H 'Content-Type: application/json' \ -d '{ "record": { "id": "demo-sarcasm-2", "state": { "customer_message": "真是太感谢你们了，订单晚到了三天，还顺便多扣了一笔钱，服务真周到。\n我倒也不是非要你们马上处理，毕竟等账单越滚越大也挺有意思的。" }, "questions": { "team": { "type": "choice", "instructions": "应该由哪个团队处理这条投诉？", "criteria": { "billing": "账单、重复扣款和退款", "delivery": "订单延迟、配送和物流问题", "technical": "产品或技术故障" } }, "urgency": { "type": "score", "instructions": "这条投诉的处理优先级是什么？", "criteria": [ "低：一般咨询或不紧急的问题", "中：需要跟进，但暂时没有明显紧急风险", "高：涉及资金损失或需要尽快处理的问题" ] }, "refund_requested": { "type": "noul", "instructions": "客户是否明确要求退还多扣的钱？" }} }, "temperature": 1 }'

输出：
{ "id": "demo-sarcasm-2", "temperature": 1, "input_tokens": 368, "decisions": { "team": { "type": "choice", "probabilities": { "billing": 0.9087599237410605, "delivery": 0.07459555431083832, "technical": 0.01664452194810105 }, "prediction": "billing", "believe": 0.8631398856115906 }, "urgency": { "type": "score", "probabilities": { "0": 0.09433039326879097, "1": 0.29055810134881677, "2": 0.6151115053823923 }, "expected_score": 1.5207811121136015, "prediction": "2", "believe": 0.28117166817040185 }, "refund_requested": { "type": "noul", "probabilities": { "no": 0.4378234991142019, "yes": 0.5621765008857981 }, "p_yes": 0.5621765008857981, "prediction": "yes", "believe": 0.12435300177159614 } } }
<a id="deployment-stress-test"></a>
### 11.6 压力测试

本节记录基于 EvalScope 对 `jev` 推理服务进行的并发压测。当前日志给出了**普通自回归流式生成**模式下并发 8 的完整结果，以及并发 16 的运行中片段；后者尚未完成，不作为最终性能数据。测试时间：2026-11-28。

**2026-11-29 定长压测补充。** 下面两组命令在同一天先后执行，输入都固定为 512 token 的随机序列，只有输出侧不同。结果整理在各小节命令下方，两种模式的对比放在本节末尾。原始报告在 `vllm-dep/stress-test-report/`，这里只做整理，不改动原始文件。

| 项目 | 取值 |
|---|---|
| 模型服务 | vLLM 0.34.0，AutoDL 容器，端口 8088 |
| 模型 | Base `Qwen/Qwen3.5-4B` + 运行时加载 LoRA，发布名 `jev-sft`，未合并 |
| 服务端关键参数 | `--enable-lora --max-lora-rank 128 --max-model-len 4096 --max-logprobs 62 --logprobs-mode raw_logprobs` |
| GPU | 报告未记录，待补充 |
| 接口 | `POST /v1/completions`，直连 vLLM，不经过 FastAPI |
| 数据集 | `random`，输入固定 512 token，`--tokenize-prompt` 以 token ID 发送 |
| 压测模式 | 闭环，`rate=-1`（不限速），非流式 |
| 并发档位 | 1 / 8 / 16 / 32 / 64 / 128 |
| 每档请求数 | 50 / 100 / 200 / 300 / 400 / 500 |

| | 打分模式 | 普通自回归 |
|---|---|---|
| 输出 | 1 token | 固定 256 token |
| 额外请求参数 | `prompt_logprobs=3` | `ignore_eos=true` |
| 对应的业务含义 | `app.py` 实际发出的打分请求 | 普通文本生成 |

#### 普通自回归流式生成

命令：

evalscope perf \
  --url "http://127.0.0.1:8088/v1/completions" \
  --api openai \
  --model jev-sft \
  --tokenizer-path "/root/autodl-tmp/jev/models/Qwen--Qwen3.5-4B/snapshots/master" \
  --dataset random \
  --tokenize-prompt \
  --min-prompt-length 512 --max-prompt-length 512 \
  --max-tokens 256 --min-tokens 256 \
  --extra-args '{"ignore_eos": true}' \
  --no-stream \
  --parallel 1 8 16 32 64 128 \
  --number 50 100 200 300 400 500





**结果**（原始报告在 `vllm-dep/stress-test-report/max-token=256/`）。小节标题写的是流式，这条命令实际带 `--no-stream`，结果按非流式口径整理。

总请求数 1550，成功率 100%，总用时 486.61 s，总输出 396800 token。Prompt tok/s 取报告的 Overall 一列。

| 并发 | 请求数 | RPS | Gen tok/s | 平均延迟 (s) | P99 延迟 (s) | Prompt tok/s | Prompt tok/s（Steady） | 成功率 |
|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 0.26 | 67.53 | 3.791 | 3.847 | 135 | 135 | 100% |
| 8 | 100 | 1.86 | 475.09 | 4.163 | 4.276 | 950 | 949 | 100% |
| 16 | 200 | 3.37 | 863.59 | 4.593 | 5.107 | 1,727 | 1,735 | 100% |
| 32 | 300 | 5.25 | 1344.60 | 5.839 | 6.96 | 2,689 | 2,743 | 100% |
| **64** | 400 | **7.23** | **1851.12** | 8.396 | 10.918 | 3,702 | 3,912 | 100% |
| 128 | 500 | 7.00 | 1791.22 | 17.464 | 28.029 | 3,582 | 4,298 | 100% |

要点：

1. **解码吞吐在并发 64 达到峰值**，约 1850 tok/s，约 7.2 req/s。
2. 并发 128 的 Overall 吞吐略低于 64，但 Steady 值（2149）高于 Overall（1791）。这一档每条请求耗时长，每个 worker 只跑约 4 轮，数字含较多起步阶段，按"64 到 128 之间饱和"理解，峰值约 1850 到 2150 tok/s。
3. 单路解码速度约 67.5 tok/s，折合每个 token 约 14.8 ms。
4. 并发 128 的 P99 延迟（28.0 s）是平均值（17.5 s）的 1.6 倍，说明高并发下请求完成时间已经明显不均匀。

#### 打分模式压测

命令：

evalscope perf \
  --url "http://127.0.0.1:8088/v1/completions" \
  --api openai \
  --model jev-sft \
  --tokenizer-path "/root/autodl-tmp/jev/models/Qwen--Qwen3.5-4B/snapshots/master" \
  --dataset random \
  --tokenize-prompt \
  --min-prompt-length 512 --max-prompt-length 512 \
  --max-tokens 1 \
  --extra-args '{"prompt_logprobs": 3, "add_special_tokens": false}' \
  --no-stream \
  --parallel 1 8 16 32 64 128 \
  --number 50 100 200 300 400 500
  
![[Pasted image 20261129160043.png]]







**结果**（原始报告在 `vllm-dep/stress-test-report/max-token=1/`）

总请求数 1550，成功率 100%，总用时 74.77 s。Prompt tok/s 取报告的 Overall 一列。

| 并发 | 请求数 | RPS | 平均延迟 (s) | P99 延迟 (s) | Prompt tok/s | Prompt tok/s（Steady） | 成功率 |
|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 7.40 | 0.135 | 0.169 | 3,790 | 3,786 | 100% |
| 8 | 100 | 13.14 | 0.591 | 0.694 | 6,728 | 6,718 | 100% |
| 16 | 200 | 18.77 | 0.822 | 1.011 | 9,611 | 9,898 | 100% |
| **32** | 300 | **24.32** | 1.241 | 1.564 | **12,454** | **12,755** | 100% |
| 64 | 400 | 24.26 | 2.423 | 2.779 | 12,421 | 12,770 | 100% |
| 128 | 500 | 23.89 | 4.644 | 5.423 | 12,231 | 12,652 | 100% |

要点：

1. **吞吐在并发 32 封顶**，约 24 req/s，Prompt tok/s 约 12.4k 到 12.8k。
2. **并发超过 32 之后只排队，不增产**。64 和 128 并发的 RPS 与 32 持平，延迟却按并发翻倍（1.24 s → 2.42 s → 4.64 s）。
3. 单条请求（并发 1）耗时 135 ms，其中含一次 512 token 的 prefill、全位置 `prompt_logprobs` 取分和 1 次生成。
4. 报告的 TTFT 等于延迟，TPOT 为 0。非流式加 1 个输出 token 时这两项没有独立意义，不作为结论。
5. 所有档位 Cached Prompt tok/s 均为 0。

#### 两种模式对比

| 对比项 | 打分模式 | 普通自回归 |
|---|---|---|
| 算力主要花在 | prefill + 全位置 lm_head 打分与 top-3 | 逐 token 解码 |
| 吞吐封顶的并发 | 32 | 64（128 已过载） |
| 峰值 RPS | 24.32 req/s | 7.23 req/s |
| 峰值 Prompt tok/s | 约 12.4k | 约 3.7k（Steady 约 3.9k） |
| 峰值输出 token 速率 | 24.32 tok/s，等于 RPS，无生成意义 | 1851 tok/s |
| 峰值档平均延迟 | 1.24 s | 8.40 s |
| 峰值档 P99 延迟 | 1.56 s | 10.92 s |
| 单条延迟（并发 1） | 0.135 s | 3.79 s |
| 成功率 | 100% | 100% |

解读：

1. **打分模式的容量是约 24 条 512 token 的 record 每秒**，自回归是约 7 条。但自回归每条还多生成 256 个 token，两者不是同一件事的快慢，不能直接说打分比生成快 3 倍多。
2. **两组测的是这台机器的两种工作模式。** 打分模式把全部并发槽位用来做 prefill，所以 prefill 吞吐是自回归的 3 倍以上；自回归的槽位大部分时间在解码。
3. **打分模式的有效工作点在并发 16 到 32。** 并发 16 拿到峰值 77% 的吞吐（18.77 req/s），P99 延迟 1.01 s；并发 32 拿到满吞吐，P99 1.56 s。再往上加并发只会让延迟翻倍。
4. **自回归的工作点在并发 32 到 64。** 并发 64 吞吐最高，但 P99 延迟已到 10.9 s；并发 32 吞吐是峰值的 73%，P99 7.0 s。

#### 结论与容量建议

1. 单实例 vLLM 对 512 token 输入的 Jev 打分请求，**稳定容量约 24 req/s（约 1440 条/分钟）**，对应 Prompt tok/s 约 12.4k。
2. 业务并发超过 32 以后吞吐不再增加，只会排队。需要更高容量时加实例做水平扩展，而不是调高客户端并发。
3. 对延迟敏感的场景把客户端并发控制在 **16 到 32**，这个区间的 P99 延迟在 1.0 s 到 1.6 s。
4. 同一实例的普通生成能力约为 **1850 tok/s 解码、单路 67.5 tok/s**，可作为与其它模型或其它部署方式横向比较的基线。

#### 口径限制与未覆盖项

1. **输入是随机 token，不是真实 Jev prompt。** 长度固定为 512，内容无语义。prefill 和 lm_head 的开销主要由长度决定，所以结果是近似值。真实 record 目前观察到的是 291 到 351 token，实际容量可能略高于本节数字。
2. **只测了 vLLM 单层。** 压测直连 8088，不包含 FastAPI `/v1/decide` 的编码、softmax 和一跳 HTTP 转发开销。
3. **`prompt_logprobs` 的独立开销未测。** 对照组（同样 `max_tokens=1`，去掉 `prompt_logprobs`）没有跑，所以无法从本节数字拆出"全位置取分"本身占多少成本。
4. **没有 Base 模型对照。** 两组都用 `jev-sft`，动态 LoRA 的开销未单独量化。
5. **输入长度的影响可参考同日另一轮结果。** 同样的打分参数、换 openqa 数据集（平均输入 19 token）时，128 并发达到 161 req/s；输入固定 512 token 后是 24 req/s。报容量数字时必须带上输入长度。
6. **GPU 型号和 evalscope 版本未记录在报告里**，横向比较前需补上。
7. 闭环、不限速的压测方式是"有多少并发就一次发多少"，与线上按到达率分散的流量不同。要模拟线上到达模式，另用 `--rate` 加开放环路（`--open-loop`）补测。

#### 原始报告

| 测试 | 文件 |
|---|---|
| 打分模式 | `vllm-dep/stress-test-report/max-token=1/performance_summary.txt`、`perf_report-sft-jev-max-tokens=1.html` |
| 普通自回归 | `vllm-dep/stress-test-report/max-token=256/performance_summary.txt`、`perf_report.html` |

## 没法控制模型算每个位置得分 只能控制取每个位置得分

以下为打分模式压测记录截图，图片引用保留原始笔记路径：




## 附录 A：两种温度优化方法

> 先厘清温度的作用域：**训练不涉及温度**——masked SFT 用的是交叉熵，直接对 logits 算确定性 loss，没有采样动作，温度无处介入。温度只出现在**推理后处理**阶段，作用是概率标定，不是随机采样。

训练完成后，模型对各候选答案会给出 logprob。对候选分数除以温度 `T` 后做 softmax，可以调整概率分布的锐度：`T > 1` 会让概率更平，`T < 1` 会让概率更尖。温度只改变概率，不改变最高分候选（argmax）。

校准的目标是在独立 calibration 集上，找到一个共享温度 `T`，使所有字段实例的平均负对数似然（NLL）最低。一个实例就是一条记录中的一个字段，保存为 `(候选 logprob 向量, gold 下标)`。例如一条记录含 5 个待预测字段，就贡献 5 个实例。

<a id="collect-instances"></a>
### A.1 数据只收集一次

`calibrate.py` 和 `calibrate_newton.py` 都先调用 `collect_instances()`：对 calibration 集做模型前向，收集每个字段的候选 logprob 和正确答案下标。之后优化温度时不会再次请求模型，只会在 CPU 上重复使用这些已收集的数值。

<a id="golden-section"></a>
### A.2 黄金分割法：试温度、比较平均 NLL

`calibrate.py` 在 `log(T) ∈ [log(0.01), log(100)]` 上用黄金分割搜索。每次给定一个 `T`，`mean_nll()` 都遍历全部实例，计算每个实例的 `-log(p_gold)`，再取平均，得到这个温度的一个总分。搜索过程不断比较候选温度的总分，并缩小区间，最后取区间中点对应的温度。

简单示意：

```text
T=0.5  → 全部字段的平均 NLL=0.94
T=1.0  → 全部字段的平均 NLL=0.72
T=2.0  → 全部字段的平均 NLL=0.68  ← 目前最好
T=4.0  → 全部字段的平均 NLL=0.75
```

以上数字仅用于说明：实际程序会在区间内逐步细化搜索，不是只比较这四个固定值。代码搜索的是 `x=log(T)`，因此在 T 空间按倍率来切分；结束后用 `exp(x)` 还原温度。黄金比例约为 `0.618`，使保留区间每轮缩到原来的约 61.8%。

当前实现固定迭代 80 轮，每轮重新计算两个候选点的平均 NLL，未缓存复用函数值。若有 `N` 个字段实例，拟合阶段约有 `80 × 2 × N` 次实例级 NLL 计算，另有拟合前后各一次整体 NLL 评估。这里的“计算”是对已缓存分数做数学运算，不是模型前向。

<a id="newton-method"></a>
### A.3 牛顿法：用梯度和曲率更新温度

`calibrate_newton.py` 优化 `w=1/T`，从 `w=1`（即 `T=1`）开始。每轮 `_grad_and_hessian()` 遍历所有实例，为每个实例计算当前概率分布下的梯度贡献和曲率贡献，再分别求平均得到整体梯度 `g` 和二阶导 `h`。随后用牛顿更新：

```text
w_new = w - g / h
```

所有字段共同更新的是同一个 `w`，不是每个字段各算一个温度再取平均。达到收敛条件后，返回 `T=1/w`；最多迭代 50 轮。若有 `N` 个字段实例、实际迭代 `K` 轮，迭代部分约遍历 `K × N` 次实例，此外还会在拟合前后各计算一次整体 NLL。

<a id="methods-comparison"></a>
### A.4 两种方法对比

| 方法 | 每轮做什么 | 计算量（N 个实例） | 特点 |
| --- | --- | --- | --- |
| 黄金分割 | 对候选温度计算平均 NLL，再缩小区间 | 当前实现约 `160 × N` 次实例级 NLL 计算 | 不需要导数，直观稳定；固定 80 轮 |
| 牛顿法 | 对全部实例计算梯度、曲率并更新 `w` | `K × N` 次实例级梯度/曲率计算 | 通常几轮收敛，遍历次数少；每实例计算更复杂，需关注数值收敛 |

例如 `N=600`：黄金分割拟合阶段约 `96,000` 次实例级 NLL 计算；牛顿法若 `K=5`，迭代阶段约 `3,000` 次实例级梯度/曲率计算。两者单次计算内容不同，因此这只是遍历规模对比，不代表实际运行时间必定相差 32 倍；应以实际耗时和校准集 NLL 验证。
