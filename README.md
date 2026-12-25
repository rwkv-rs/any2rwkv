# any2rwkv

[English](README.md) | [中文](README_zh.md)

## O(1)-Memory Hybrid RWKV-7

**any2rwkv** converts the $O(n^2)$ full-attention layers of modern hybrid large language
models (LLMs) into constant-memory hybrid RWKV-7 layers through weight initialization and
lightweight knowledge distillation.

For Qwen3.5 Dense and MoE models, the conversion freezes all native Gated DeltaNet
linear-attention layers, MLP or sparse Mixture-of-Experts (MoE) blocks, layer
normalization, token embeddings, and the language modeling head (`lm_head`).
It trains the converted attention layers with zero LoRA adapters.

Each converted layer combines four components.

| Component | Function |
| --- | --- |
| **Attention Sink** | Retains the first 4 tokens to stabilize attention. |
| **Sliding-Window Attention** | Applies exact softmax attention to the most recent $W=1024$ tokens. |
| **Heavy-Hitter KV Cache** | Dynamically retains up to $M$ high-attention tokens per KV head evicted from the window ($M=384$ for 2B and 27B, $M=1536$ for 35B-A3B). |
| **Dual-State RWKV-7** | Writes every remaining evicted token into a fixed-size RWKV-7 recurrent state and a positive kernel linear-attention state for long-range recall. |

The number of cached keys and values is bounded by $4+W+M$ per KV head. Together with
the fixed-size recurrent states, this gives $O(1)$ persistent inference memory with respect to
sequence length and $O(n)$ sequence processing with fixed component sizes.

## Published Checkpoints and Benchmarks

Download converted checkpoints from [rwkv-rs/qwen2rwkv](https://huggingface.co/rwkv-rs/qwen2rwkv).
The repository provides Qwen3.5-2B, Qwen3.5-27B (Dense), and Qwen3.5-35B-A3B (MoE).

All six benchmarks use **lm-eval 0.4.13** and cover 28,557 questions, with matched
zero-shot settings for the original and converted models.

- **MMLU / MMLU-Pro** use non-thinking log-likelihood.
- **HumanEval / MBPP** use non-thinking chat with up to 2,048 generated tokens
  (`max_gen_toks=2048`).
- **GSM8K** uses Thinking mode with a 16K generation budget for all three models.
- **MATH-500** uses Thinking mode with a 16K generation budget for 2B and 27B,
  and the official Qwen3.5 32K generation budget for 35B-A3B.

Each benchmark reports original → converted accuracy, with relative accuracy loss in
parentheses. Macro average changes are in percentage points (converted minus original).

| Model (checkpoint subfolder) | Heavy-hitter slots (M) | Conversion time (8× RTX PRO 6000) | MMLU | MMLU-Pro | GSM8K (16K Think) | MATH-500 (Think) | HumanEval | MBPP | Macro Avg (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-2B` | 384 | ~26m | 59.36 → **59.25%** (+0.19%) | 31.18 → **31.18%** (0.00%) | 82.11 → **82.34%** (-0.28%) | 62.40 → **63.00%** (-0.96%) | 49.39 → **49.39%** (0.00%) | 43.80 → **43.40%** (+0.91%) | 54.71 → **54.76%** (+0.05 pp) |
| `Qwen3.5-27B` | 384 | ~28m 40s | 84.43 → **84.47%** (-0.04%) | 65.95 → **65.95%** (0.00%) | 87.57 → **87.72%** (-0.17%) | 78.20 → **74.40%** (+4.86%) | 97.56 → **96.34%** (+1.25%) | 83.20 → **83.60%** (-0.48%) | 82.82 → **82.08%** (-0.74 pp) |
| `Qwen3.5-35B-A3B` | 1536 | 27m 33s | 82.82 → **82.73%** (+0.11%) | 62.09 → **62.03%** (+0.11%) | 87.79 → **87.72%** (+0.09%) | 85.00 → **81.20%** (+4.47%) | 95.12 → **93.90%** (+1.28%) | 79.20 → **79.20%** (0.00%) | 82.00 → **81.13%** (-0.87 pp) |

### Long-Context Recurrent Memory Ablation

Teacher–student KL divergence on 32 held-out 8K-token sequences, measured over the
full sequence and the final 2K tokens. Enabling recurrent memory reduces KL divergence
across all three models.

| Model | Recurrent state disabled (full 8K / final 2K) | Recurrent state enabled (full 8K / final 2K) | Relative KL change |
| --- | ---: | ---: | ---: |
| `Qwen3.5-2B` | 0.08613 / 0.15908 | **0.05091 / 0.09133** | **-40.9% / -42.6%** |
| `Qwen3.5-27B` | 0.68729 / 1.20881 | **0.35207 / 0.59017** | **-48.8% / -51.2%** |
| `Qwen3.5-35B-A3B` | 0.17808 / 0.32414 | **0.12740 / 0.22599** | **-28.5% / -30.3%** |

## Quickstart

### Installation

From the repository root, install the dependencies with uv. The project uses the
[Transformers RWKV fork](https://github.com/rwkv-rs/transformers-rwkv) and
[FlashRWKV2](https://github.com/rwkv-rs/FlashRWKV2) CUDA kernels.

```bash
uv sync
```

### Load a converted model

Run the following example in the project environment (`uv run python`).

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

### Convert Qwen3.5 in under 30 minutes

The published conversions completed in under 30 minutes on 8 RTX PRO 6000 GPUs.
Prepare a local source checkpoint and separate training and validation token packs.

```bash
examples/qwen3_5/scripts/convert_qwen35.sh \
  --model 27b \
  --source "<source_model_dir>" \
  --output "<output_dir>" \
  --train-tokens "<train_tokens.bin>" \
  --val-tokens "<val_tokens.bin>"
```

Conversion has two stages.

1. **Initialization** (`init`) transfers attention weights and initializes the recurrent
   state using 4K-token calibration sequences, writing the checkpoint to `<output_dir>/init`.
2. **Distillation** (`distill`) calibrates the kernel state and aligns the converted
   model to the source using KL-divergence-based knowledge distillation on 8K-token
   sequences, with native attention projections frozen. The checkpoint is saved to
   `<output_dir>/distill-8k`, and `<output_dir>/final` links to it.

Select the model with `--model 2b|27b|35b-a3b`. Both stages run by default
(`--stage all`). Use `--stage init` or `--stage distill` to run an individual stage,
and `--from <checkpoint_dir>` to resume distillation from another initialized checkpoint.
Use `--heavy-hitter-slots <N>` to override the per-KV-head cache capacity and
`--nproc <N>` to specify the GPU count.

Token packs contain token IDs produced by the source model's tokenizer. Binary
packs store row-major little-endian unsigned 32-bit IDs with a same-stem JSON file
containing the integer `rows` and `context` fields and `"dtype": "<u4"`.
Use 8,192-token rows for distillation. PyTorch and safetensors token packs with
an `input_ids` tensor are also supported.

### Evaluate with lm-eval 0.4.13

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

Use `--suites all|math|mc-code` or a comma-separated list of benchmark names.
`--thinking` (default) uses a 16K generation budget for reasoning, while `--chat`
uses non-thinking chat with a 2K budget. Multiple-choice tasks always use
non-thinking log-likelihood, and code tasks use non-thinking chat with a 2K budget.
To reproduce the 35B-A3B benchmark protocol, evaluate GSM8K and the other suites
with their default budgets, and run `--suites MATH-500 --context-length 36864
--max-gen-toks 32768 --thinking` separately.

The launcher compares the source and converted models using identical evaluation
settings. Use `--source-only` to generate a source report and `--source-report`
to reuse it in a later comparison.

## Experimental binary MTP drafts (work in progress)

[`CompactDraftTree`](paper/experiments/compact.py) expands a binary tree from one
Qwen `rwkv384` compact cache. Iteration is ongoing. This opt-in experiment leaves
the default generation path unchanged. It requires a full bank, a contiguous FP16
recurrent state, a raw eviction count and the learned, uncapped `ortho_dplr` readout.

```python
from paper.experiments.compact import CompactDraftTree

# net and st are the same objects used by longbench.blockwise_decode_step.
tree = CompactDraftTree(net, st, levels=2)
for q, k, v in projected_levels:  # 2 children, then 4, in sibling order
    mixed = tree.advance(q, k, v)  # [children, 8, 256], before the outer gate
```

Supply projected Q/K/V with 8/2/2 heads of width 256. Keep the committed cache
unchanged during expansion. The caller chooses and verifies tokens, advances the
committed cache along the accepted path, then calls `tree.reset(st)` outside graph
capture to reuse the factor buffer.

Root logits supply the first choice. For three proposed tokens, the two write
levels have one and two parents. Only the first update needs a record. The last
level reads both siblings directly from the updated tiles and discards them.
Each retained record holds five FP32 vectors per micro-head. For `levels=L`,
the journal reserves `2**(L - 1) - 1` records, including zero for a single level.
Stopping early does not resize the buffer.

The three-token journal occupies 10 KiB, down from 30 KiB for all three writes
or 192 KiB for three FP16 state copies. These figures exclude the shared root,
KV, metadata and scratch space. Triton fuses each update with its queries and
rounds to FP16 after each write. The PyTorch fallback uses dense temporaries.
Run `uv run pytest -q tests/test_micro_dplr.py -k binary_draft`
to compare against independent, per-branch decode and test CUDA graph replay.

### Reusing a CUDA graph pool across draft lengths

`CompactDraftGraphs` captures the full binary tree and its shorter prefixes.
Supply a graph-safe `build(tree, depth)` that selects the root pair, calls
`tree.advance(q, k, v)` once per additional token, and returns sibling-ordered
int64 paths of shape `[2**depth, depth]` on the draft device. See
[`test_binary_draft_shared_graphs`](tests/test_micro_dplr.py) for a runnable example.

```python
import torch
from paper.experiments.compact import CompactDraftGraphs

graphs = CompactDraftGraphs(net, st, build, levels=2)  # up to three tokens
out = st["state"].new_empty((8, 3), dtype=torch.long)
# Refresh the committed bank and build's inputs in place before each replay.
width = graphs.replay(remaining, out)
```

Pass the number of draft tokens the verifier can still consume. With a hard
block boundary, also cap this by the available slots after the current input.
For dynamic commits that can cross the boundary, use the request budget alone.
Zero skips expansion. Short paths repeat in the corresponding full-tree leaf
slots. Only verify `out[:, :width]`, since zero padding can be a valid token.

Keep the input buffers and weights at fixed addresses. Use one instance per
stream and replay on the construction stream. The graphs share scratch and a
single journal. Each replay copies the result to the caller's buffer before
the next graph can overwrite it. Use separate output buffers for live requests.
