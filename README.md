# Any2RWKV

Architecture surgery for converting sequence mixers to RWKV-7. The library uses the RWKV
modules and recurrent cache from `transformers-rwkv` and the CUDA kernels from FlashRWKV2.

`any2rwkv.tmix` contains GDN, GQA, QSA, MLA and KDA surgeries. QSA composes a sparse-to-dense
GQA surgery with the GQA-to-RWKV surgery. Separate packages cover channel mixing, vocabulary
transplants and residual connections.

A block surgeon loads the architecture and derives a weight contract in Step 0. Step 1 assigns
mathematical initialization weights. Steps 2 and 3 train and remove transitional scaffolds.
Step 4 aligns the complete decoder block using the preceding converted block's activations.
Step 5 measures output error. Weight reports track which parameters were assigned and which
scaffold parameters remain. MLA, KDA and uncalibrated SwiGLU conversions may report unresolved
weights.

## Qwen3.5 conversion

The example supports Qwen3.5-2B, Qwen3.5-27B Dense and Qwen3.5-35B-A3B MoE. The PISA-RWKV7
launcher converts full-attention layers and keeps the original GDN linear-attention layers
and Qwen MLP or sparse MoE blocks.

The two-stage conversion uses bounded sliding-window attention (`W=1024, Sink=4`), per-KV-head
dynamic salience slots (`M=384` for `2b` and `27b`, `M=1536` for `35b-a3b`), and Two-Bank RWKV-7
for long-range recall.

1. `step1_3` initializes the PISA-RWKV7 frontend with 4096-token calibration sequences.
2. `aligned-8192-pisa` calibrates Bank-1 and aligns the far field using 8K Global KL with frozen
   projections. The `final` symlink points to the aligned checkpoint.

The verified conversions finish in under 30 minutes on 8 RTX PRO 6000 GPUs. Use
`--stage all|step1_3|far` to select the full conversion (default) or either stage, and
`--salience-slots <N>` to override the model-specific slot count.

```sh
uv sync
examples/qwen3_5/scripts/convert_qwen35.sh \
  --model 27b \
  --source ~/Weights/Qwen/Qwen3.5-27B \
  --output ~/Weights/Qwen/Qwen3.5-27B-pisa-rwkv7 \
  --train-tokens ~/Datasets/any2rwkv/thinking-8192/train_8192.bin \
  --val-tokens ~/Datasets/any2rwkv/thinking-8192/val_8192.bin
```

The Python CLI also supports direct initialization and full layerwise conversion.

```sh
uv run --no-sync python -m examples.qwen3_5.convert Qwen/Qwen3.5-2B outputs/qwen35-rwkv --mode init_only
uv run --no-sync python -m examples.qwen3_5.convert Qwen/Qwen3.5-27B outputs/qwen35-27b-rwkv \
  --mode full --offload-source-layers
```

- `audit` writes per-layer component measurements to `surgery_report.json`.
- `init_only` fits and exports the scaffold-free initialization.
- `full` runs homotopy and blockwise distillation. Supply `--calibration-tokens` with an
  `input_ids` tensor in safetensors format, or use the default Nemotron Agentic and Math packing.
- `--offload-source-layers` stages one decoder layer at a time on the compute device and uses a
  disk-backed hidden-state and first-layer-value cache during full conversion.

Load a converted checkpoint with `Qwen35RWKVForCausalLM.from_pretrained` from
`examples.qwen3_5.modeling`. Importing that module also registers the checkpoint type with
`AutoConfig` and `AutoModelForCausalLM`.

## Evaluation

The evaluation launcher runs the full MMLU, MMLU-Pro, GSM8K, MATH-500, HumanEval, and MBPP
suites through lm-eval 0.4.13. Multiple-choice suites, including optional C-Eval in the Python
CLI, always use non-thinking loglikelihood. Code suites (HumanEval, MBPP) use non-thinking chat
(up to 2048 new tokens, greedy) to stay compatible with lm-eval's instruct `gen_prefix`. Reasoning
suites (GSM8K, MATH-500) default to Thinking mode (`--thinking`) with a 20480-token context, up to
16384 new tokens, native reasoning-trace removal, and
`do_sample=True,temperature=0.6,top_p=0.95,top_k=20,repetition_penalty=1.05`.
Pass `--chat` or `--no-thinking` for non-thinking chat across all generative suites (8192-token
context, up to 2048 new tokens).

```sh
uv sync --group eval
uv run --no-sync uv pip install 'lm-eval[math]==0.4.13'
examples/qwen3_5/scripts/eval_qwen35.sh \
  --model 27b \
  --source ~/Weights/Qwen/Qwen3.5-27B \
  --converted ~/Weights/Qwen/Qwen3.5-27B-pisa-rwkv7/final \
  --output ~/Weights/Qwen/Qwen3.5-27B-pisa-rwkv7/eval-full-thinking \
  --suites all
```

Use `--suites math`, `--suites mc-code`, or a comma-separated list of suite names to select
benchmarks. Use `--samples N` for a fixed-size subset, `--source-only` to save a reference report, and
`--source-report` to reuse that report. The Python CLI also accepts individual lm-eval tasks and
computes sliding-window NLL, bits per byte, and compression rate on Uncheatable Eval data.

```sh
uv run --no-sync python -m examples.qwen3_5.eval Qwen/Qwen3.5-2B outputs/qwen35-rwkv outputs/eval \
  --tasks hellaswag --limit 100 --uncheatable /path/to/benchmark.jsonl
```

Pass `--uncheatable` without a path to use the checkout under
`~/Projects/MachineLearning/uncheatable-eval`. The comparison writes
`eval_comparison.json` and `eval_comparison.md`.

## Published Checkpoints (`rwkv-rs/qwen2rwkv`)

The Qwen3.5 PISA-RWKV7 checkpoints combine native GDN, bounded sliding-window attention
(`W=1024, Sink=4`), dynamic salience slots and Two-Bank RWKV-7, with frozen
GDN/Cmix/norms/embed/`lm_head` and no LoRA. Checkpoints are published at
[huggingface.co/rwkv-rs/qwen2rwkv](https://huggingface.co/rwkv-rs/qwen2rwkv).

The full six-benchmark evaluations use lm-eval 0.4.13, cover all 28,557 questions, and have
100% matched source and converted settings (`chat_num_fewshot=0`).

- MMLU and MMLU-Pro use non-thinking `loglikelihood`.
- HumanEval and MBPP use 0-shot non-thinking chat (`max_gen_toks=2048`).
- GSM8K uses 0-shot Thinking mode with a 16K generation budget for all three models.
- MATH-500 uses 0-shot Thinking mode with a 16K generation budget for 2B and 27B,
  and the official Qwen3.5 32K generation budget for 35B-A3B.

Benchmark cells show source → converted accuracy, with relative accuracy loss in parentheses.
Macro average differences are reported in percentage points (converted minus source).

| Model (`subfolder`) | Salience slots (M) | Time (8× PRO 6000) | MMLU | MMLU-Pro | GSM8K (16K Think) | MATH-500 (Think) | HumanEval | MBPP | Macro Avg (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-2B` | 384 | ~26m | 59.36 → **59.25%** (+0.19%) | 31.18 → **31.18%** (0.00%) | 82.11 → **82.34%** (-0.28%) | 62.40 → **63.00%** (-0.96%) | 49.39 → **49.39%** (0.00%) | 43.80 → **43.40%** (+0.91%) | 54.71 → **54.76%** (+0.05 pp) |
| `Qwen3.5-27B` | 384 | ~28m 40s | 84.43 → **84.47%** (-0.04%) | 65.95 → **65.95%** (0.00%) | 87.57 → **87.72%** (-0.17%) | 78.20 → **74.40%** (+4.86%) | 97.56 → **96.34%** (+1.25%) | 83.20 → **83.60%** (-0.48%) | 82.82 → **82.08%** (-0.74 pp) |
| `Qwen3.5-35B-A3B` | 1536 | 27m 33s | 82.82 → **82.73%** (+0.11%) | 62.09 → **62.03%** (+0.11%) | 87.79 → **87.72%** (+0.09%) | 85.00 → **81.20%** (+4.47%) | 95.12 → **93.90%** (+1.28%) | 79.20 → **79.20%** (0.00%) | 82.00 → **81.13%** (-0.87 pp) |

### RWKV-7 long-range recall ablation

Validation KL with the RWKV-7 far field disabled (FAR OFF) and enabled (FAR ON), on
`val_8192` (32 sequences).

| Model | FAR OFF (all / q4) | FAR ON (all / q4) | KL change (all / q4) |
| --- | ---: | ---: | ---: |
| `Qwen3.5-2B` | 0.08613 / 0.15908 | 0.05091 / 0.09133 | -40.9% / -42.6% |
| `Qwen3.5-27B` | 0.68729 / 1.20881 | 0.35207 / 0.59017 | -48.8% / -51.2% |
| `Qwen3.5-35B-A3B` | 0.17808 / 0.32414 | 0.12740 / 0.22599 | -28.5% / -30.3% |
