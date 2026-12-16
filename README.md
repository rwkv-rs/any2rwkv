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

The example supports Qwen3.5-2B, Qwen3.5-27B Dense and Qwen3.5-35B-A3B MoE. It converts each
linear-attention or full-attention layer and keeps the original Qwen MLP or sparse MoE block.

```sh
uv sync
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

The conversion launcher supports `2b`, `35b-a3b`, and `27b`. It initializes the 4096-token
frontend with rank-64 far-field AGQA in `step1_3`, aligns the RWKV-7 far field in
`aligned-4096-far`, then polishes the frontend projections in `aligned-4096-polish`.
Both Global KL stages use a global batch of 16. The `final` symlink points to the last stage.
Use `--skip-polish` for the two-stage run, or pass `step1_3`, `far`, or `polish` to `--stage`
to run one stage.

```sh
examples/qwen3_5/scripts/convert_qwen35.sh \
  --model 27b \
  --source ~/Weights/Qwen/Qwen3.5-27B \
  --output ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512 \
  --train-tokens ~/Datasets/any2rwkv/hybrid-2b-sub5/true_long_4096.bin \
  --val-tokens ~/Datasets/any2rwkv/hybrid-2b-sub5/validation_4096.bin
```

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
  --converted ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512/final \
  --output ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512/eval-full-thinking
```

Use `--samples N` for a fixed-size subset, `--source-only` to save a reference report, and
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

Converted `Qwen3.5` checkpoints (Hybrid GDN + Bounded-SWA `W=1024, Sink=4` + RWKV-7 with AWS Pre-RoPE AGQA `rank=64`, `0` LoRA, frozen GDN/Cmix/norms/embed/`lm_head`) are published at [huggingface.co/rwkv-rs/qwen2rwkv](https://huggingface.co/rwkv-rs/qwen2rwkv).

Full 6-benchmark evaluation (`lm-eval 0.4.13`, 28,557 total questions; non-thinking `loglikelihood` for `MMLU` / `MMLU-Pro`, non-thinking chat `max_gen_toks=2048` for `GSM8K` / `MATH-500` / `HumanEval` / `MBPP`):

| Model (`subfolder`) | Time (8× PRO 6000) | MMLU | MMLU-Pro | GSM8K | MATH-500 | HumanEval | MBPP | Macro Avg (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-2B` (source → conv) | **13m 11s** | 59.33 → **59.23%** | 31.30 → **31.23%** | 68.69 → **68.61%** | 60.20 → **58.00%** | 46.95 → **53.05%** | 42.80 → **43.40%** | 51.54 → **52.25%** (**+0.71 pp**) |
| `Qwen3.5-27B` (source → conv) | **37m 50s** | 84.43 → **84.60%** | 65.95 → **66.01%** | 85.97 → **86.35%** | 89.00 → **85.40%** | 97.56 → **96.34%** | 82.40 → **81.80%** | 84.22 → **83.42%** (-0.80 pp) |
| `Qwen3.5-35B-A3B` (source → conv) | **30m 28s** | 82.82 → **82.72%** | 62.09 → **61.87%** | 85.67 → **85.29%** | 89.20 → **86.60%** | 92.68 → **92.07%** | 80.40 → **78.00%** | 82.14 → **81.09%** (-1.05 pp) |
