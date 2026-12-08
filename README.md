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
uv run python -m examples.qwen3_5.convert Qwen/Qwen3.5-2B outputs/qwen35-rwkv --mode init_only
uv run python -m examples.qwen3_5.convert Qwen/Qwen3.5-27B outputs/qwen35-27b-rwkv \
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

For reproducible multi-stage conversion (`step1_3` 4096-token `11823`/router init + Global KL
alignment) and full 6-benchmark Thinking Mode evaluation across `2b`, `35b-a3b`, and `27b`, use
the canonical launch scripts under `examples/qwen3_5/scripts/`:

```sh
examples/qwen3_5/scripts/convert_qwen35.sh \
  --model 27b \
  --source ~/Weights/Qwen/Qwen3.5-27B \
  --output ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512 \
  --train-tokens ~/Datasets/any2rwkv/hybrid-2b-sub5/true_long_4096.bin \
  --val-tokens ~/Datasets/any2rwkv/hybrid-2b-sub5/validation_4096.bin

examples/qwen3_5/scripts/eval_qwen35.sh \
  --model 27b \
  --source ~/Weights/Qwen/Qwen3.5-27B \
  --converted ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512/final \
  --output ~/Weights/Qwen/Qwen3.5-27B-rwkv-frontend-w512/eval-full-thinking16k
```

## Evaluation

```sh
uv sync --group eval
uv run --group eval python -m examples.qwen3_5.eval Qwen/Qwen3.5-2B outputs/qwen35-rwkv outputs/eval \
  --tasks hellaswag --limit 100 --uncheatable /path/to/benchmark.jsonl
```

The evaluator uses EleutherAI lm-eval through HFLM and computes sliding-window NLL, bits per byte
and compression rate on Uncheatable Eval data. Pass `--uncheatable` without a path to use the
local checkout under `~/Projects/MachineLearning/uncheatable-eval`. The comparison writes
`eval_comparison.json` and `eval_comparison.md`.
