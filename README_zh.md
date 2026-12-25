# any2rwkv

[English](README.md) | [中文](README_zh.md)

## O(1)-Memory Hybrid RWKV-7

**any2rwkv** 通过权重初始化和轻量知识蒸馏，将现代混合架构大语言模型（LLM）中的
$O(n^2)$ 全注意力层转换为恒定内存的混合 RWKV-7 层。

对于 Qwen3.5 Dense 和 MoE 模型，转换过程完全冻结原生 Gated DeltaNet
线性注意力层、MLP 或稀疏混合专家（MoE）模块、归一化层、词嵌入和语言模型输出头
（`lm_head`）。仅训练转换后的注意力层，无需 LoRA 适配器。

每个转换后的注意力层由四个部分组成。

| 组件 | 功能 |
| --- | --- |
| **Attention Sink（注意力汇聚）** | 保留序列开头的 4 个 token，稳定注意力计算。 |
| **Sliding-Window Attention（滑动窗口注意力）** | 对最近的 $W=1024$ 个 token 计算精确的 softmax 注意力。 |
| **Heavy-Hitter KV Cache（高注意力 KV 缓存）** | 每个 KV 头动态保留最多 $M$ 个从滑动窗口中移出的高注意力 token（2B、27B 使用 $M=384$，35B-A3B 使用 $M=1536$）。 |
| **Dual-State RWKV-7（双状态 RWKV-7）** | 将其余移出的 token 写入固定大小的 RWKV-7 循环状态和正值核线性注意力状态，用于长程信息检索。 |

每个 KV 头缓存的键值对数量上限为 $4+W+M$。配合固定大小的循环状态，在各组件
大小固定时，推理期间持久状态的内存占用相对于序列长度为 $O(1)$，序列处理时间复杂度为 $O(n)$。

## 已发布模型与评测结果

转换后的模型发布于 [rwkv-rs/qwen2rwkv](https://huggingface.co/rwkv-rs/qwen2rwkv)，
包含 Qwen3.5-2B、Qwen3.5-27B（Dense）和 Qwen3.5-35B-A3B（MoE）。

全部六项基准测试使用 **lm-eval 0.4.13**，覆盖 28,557 道题目，原始模型和
转换模型采用一致的 zero-shot 评测协议。

- **MMLU / MMLU-Pro** 使用非思考模式的对数似然评测。
- **HumanEval / MBPP** 使用非思考对话模式，最大生成长度为 2,048 token
  （`max_gen_toks=2048`）。
- **GSM8K** 对三个模型均使用思考模式，最大生成长度为 16K token。
- **MATH-500** 对 2B 和 27B 使用思考模式，最大生成长度为 16K token，
  对 35B-A3B 采用 Qwen3.5 官方的 32K token 生成长度。

表格中各项准确率按原始模型 → 转换模型展示，括号内为相对准确率损失。
宏平均变化以百分点表示（转换模型减去原始模型）。

| 模型（权重子目录） | 高注意力缓存（M） | 转换耗时（8× RTX PRO 6000） | MMLU | MMLU-Pro | GSM8K（16K 思考） | MATH-500（思考） | HumanEval | MBPP | 宏平均（Δ） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-2B` | 384 | ~26m | 59.36 → **59.25%** (+0.19%) | 31.18 → **31.18%** (0.00%) | 82.11 → **82.34%** (-0.28%) | 62.40 → **63.00%** (-0.96%) | 49.39 → **49.39%** (0.00%) | 43.80 → **43.40%** (+0.91%) | 54.71 → **54.76%** (+0.05 pp) |
| `Qwen3.5-27B` | 384 | ~28m 40s | 84.43 → **84.47%** (-0.04%) | 65.95 → **65.95%** (0.00%) | 87.57 → **87.72%** (-0.17%) | 78.20 → **74.40%** (+4.86%) | 97.56 → **96.34%** (+1.25%) | 83.20 → **83.60%** (-0.48%) | 82.82 → **82.08%** (-0.74 pp) |
| `Qwen3.5-35B-A3B` | 1536 | 27m 33s | 82.82 → **82.73%** (+0.11%) | 62.09 → **62.03%** (+0.11%) | 87.79 → **87.72%** (+0.09%) | 85.00 → **81.20%** (+4.47%) | 95.12 → **93.90%** (+1.28%) | 79.20 → **79.20%** (0.00%) | 82.00 → **81.13%** (-0.87 pp) |

### 长上下文循环记忆消融实验

在 32 条长度为 8K token 的独立验证序列上，比较循环状态禁用和启用时教师模型与
学生模型之间的 KL 散度，分别统计完整序列与最后 2K token 的结果。
启用循环记忆后，三个模型的 KL 散度均明显降低。

| 模型 | 禁用循环状态（完整 8K / 最后 2K） | 启用循环状态（完整 8K / 最后 2K） | KL 散度相对变化 |
| --- | ---: | ---: | ---: |
| `Qwen3.5-2B` | 0.08613 / 0.15908 | **0.05091 / 0.09133** | **-40.9% / -42.6%** |
| `Qwen3.5-27B` | 0.68729 / 1.20881 | **0.35207 / 0.59017** | **-48.8% / -51.2%** |
| `Qwen3.5-35B-A3B` | 0.17808 / 0.32414 | **0.12740 / 0.22599** | **-28.5% / -30.3%** |

## 快速开始

### 安装

在仓库根目录使用 uv 安装依赖。项目采用
[Transformers RWKV 分支](https://github.com/rwkv-rs/transformers-rwkv) 和
[FlashRWKV2](https://github.com/rwkv-rs/FlashRWKV2) CUDA 算子。

```bash
uv sync
```

### 加载转换后的模型

在项目环境（`uv run python`）中运行以下示例。

```python
from transformers import AutoTokenizer

from examples.qwen3_5.modeling import Qwen35RWKVForCausalLM, apply_mixed_precision

repo_id = "rwkv-rs/qwen2rwkv"
subfolder = "Qwen3.5-2B"

tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = Qwen35RWKVForCausalLM.from_pretrained(
    repo_id, subfolder=subfolder, dtype=None, device_map={"": "cuda:0"},
)
apply_mixed_precision(model)
model.eval()

messages = [{"role": "user", "content": "Explain recurrent linear attention."}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=False, return_dict=True, return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### 30 分钟内完成 Qwen3.5 转换

已发布的模型均在 8 张 RTX PRO 6000 GPU 上于 30 分钟内完成转换。
准备本地原始模型权重，以及相互独立的训练和验证 token 数据。

```bash
examples/qwen3_5/scripts/convert_qwen35.sh \
  --model 27b \
  --source "<source_model_dir>" \
  --output "<output_dir>" \
  --train-tokens "<train_tokens.bin>" \
  --val-tokens "<val_tokens.bin>"
```

转换分为两个阶段。

1. **初始化**（`init`）迁移注意力权重，使用长度为 4K token 的校准序列初始化循环状态，
   将模型保存至 `<output_dir>/init`。
2. **蒸馏**（`distill`）校准核线性注意力状态，在原生注意力投影权重冻结的条件下，
   使用长度为 8K token 的序列，基于 KL 散度进行教师模型与转换模型的知识蒸馏。
   模型保存至 `<output_dir>/distill-8k`，并创建指向该目录的
   `<output_dir>/final` 符号链接。

使用 `--model 2b|27b|35b-a3b` 选择模型。默认执行全部阶段（`--stage all`），
也可通过 `--stage init` 或 `--stage distill` 单独执行指定阶段，
通过 `--from <checkpoint_dir>` 从其他已初始化的模型继续蒸馏。
使用 `--heavy-hitter-slots <N>` 调整每个 KV 头的高注意力缓存容量，
通过 `--nproc <N>` 指定 GPU 数量。

token 数据需由原始模型的 tokenizer 生成。二进制数据采用按行排列的小端无符号
32 位整数，并配套提供同名 JSON 文件，其中包含整数类型的 `rows`、`context` 字段
和 `"dtype": "<u4"`。蒸馏使用长度为 8192 的 token 序列。亦支持包含
`input_ids` 张量的 PyTorch 和 safetensors 格式。

### 使用 lm-eval 0.4.13 进行评测

```bash
uv sync --group eval
uv pip install 'lm-eval[math]==0.4.13'

examples/qwen3_5/scripts/eval_qwen35.sh \
  --model 27b \
  --source "<source_model_dir>" \
  --converted "<output_dir>/final" \
  --output "<eval_output_dir>" \
  --suites all --thinking
```

使用 `--suites all|math|mc-code` 或逗号分隔的基准测试名称选择评测任务。
`--thinking`（默认）为推理任务提供 16K token 的思考模式生成长度，
`--chat` 为非思考对话模式提供 2K token 的生成长度。多选题始终使用非思考模式的
对数似然评测，代码任务始终采用非思考对话模式，最大生成长度为 2K token。
复现 35B-A3B 的评测结果时，GSM8K 和其他任务使用各自的默认生成长度，
单独运行 `--suites MATH-500 --context-length 36864 --max-gen-toks 32768
--thinking` 完成 MATH-500 评测。

脚本使用完全一致的评测设置对比原始模型和转换模型。通过 `--source-only`
生成原始模型的评测报告，通过 `--source-report` 在后续评测中复用该报告。

## 二叉树 MTP 草稿实验（持续迭代中）

[`CompactDraftTree`](paper/experiments/compact.py) 从一份 Qwen `rwkv384` 紧凑缓存展开候选树。
该实验需显式调用，默认生成路径保持不变。要求缓存已填满、递归状态为连续的 FP16 张量，
并使用原始淘汰计数和无计数上限的 `ortho_dplr` 学习式读出。

```python
from paper.experiments.compact import CompactDraftTree

# net 和 st 与 longbench.blockwise_decode_step 的输入相同。
tree = CompactDraftTree(net, st, levels=2)
for q, k, v in projected_levels:  # 先 2 个子节点，再 4 个，兄弟节点相邻
    mixed = tree.advance(q, k, v)  # 外层门控之前的 [子节点数, 8, 256]
```

传入投影后的 Q/K/V，头数分别为 8/2/2，每头宽度为 256。展开期间，已提交的缓存保持只读。
调用方负责选词和验证，沿接受的路径推进已提交的缓存，再在图捕获之外调用
`tree.reset(st)` 复用低秩记录缓冲区。

若草稿长 3 个 token，首个词由根节点的 logits 给出。后续两层分别有 1 个和 2 个父节点。
只需保留第一层的更新。末层直接从更新后的矩阵块读出两个子节点的结果，读完即丢弃。
每条记录为每个微头存 5 个 FP32 向量。`levels=L` 时预留 `2**(L - 1) - 1` 条记录，
只有一层时无需记录。提前结束不会改变已分配的容量。

三词草稿的记录占 10 KiB。保存全部三次更新需要 30 KiB，保存三份 FP16 状态需要 192 KiB。
这些数字都不含共享根状态、KV、元数据和临时空间。Triton 将每次更新和对应查询合并，
每次写入后仍舍入到 FP16。
PyTorch 回退路径会临时生成完整状态。运行 `uv run pytest -q tests/test_micro_dplr.py -k binary_draft`
可与各分支独立解码的结果对照，并在支持的设备上测试 CUDA Graph 重放。

### 不同草稿长度共用 CUDA Graph 显存池

`CompactDraftGraphs` 捕获完整二叉树及各个较短的前缀。调用方提供可捕获的
`build(tree, depth)`，先从根节点选出两个候选词，之后每增加一个词调用一次
`tree.advance(q, k, v)`。返回草稿设备上的 int64 路径张量，形状为
`[2**depth, depth]`，兄弟节点相邻。可运行的示例见
[`test_binary_draft_shared_graphs`](tests/test_micro_dplr.py)。

```python
import torch
from paper.experiments.compact import CompactDraftGraphs

graphs = CompactDraftGraphs(net, st, build, levels=2)  # 最多三个词
out = st["state"].new_empty((8, 3), dtype=torch.long)
# 每次重放前原地更新已提交的缓存和 build 使用的输入。
width = graphs.replay(remaining, out)
```

`remaining` 是验证器还能消费的草稿词数。若必须在块末写回，还需按放入当前词后
剩余的空位数截短。允许跨越块边界时，只按请求剩余长度截短。传入零时跳过构树。
短路径按完整树的叶序重复。零也可能是合法词元，因此只验证 `out[:, :width]`。

输入缓冲区和权重须保持地址固定。每条流使用独立实例，在创建实例的流上重放。
各深度共用临时空间和一份低秩记录，每次重放后将结果复制到调用方的缓冲区，
避免被下一张图覆盖。同时在用的请求应分别保留自己的输出缓冲区。
