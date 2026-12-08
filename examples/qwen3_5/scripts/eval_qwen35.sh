#!/usr/bin/env bash
set -euo pipefail

# Canonical reproducible 6-benchmark Thinking Mode evaluation for Qwen3.5 vs Qwen3.5-RWKV7.
#
# Evaluates full MMLU (14,042; standard 5-shot loglikelihood), MMLU-Pro (12,032),
# GSM8K (1,319), MATH-500 (500), HumanEval (164), and MBPP (500) in Thinking Mode
# with </think> stripping and a 16,384-token generation budget (20,480 context).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  examples/qwen3_5/scripts/eval_qwen35.sh \
    --model {2b|35b-a3b|27b} \
    --source <hf_model_dir> \
    --converted <converted_checkpoint_dir> \
    --output <eval_output_dir> \
    [options]

Options:
  --nproc <N>                 GPUs for distributed eval (default: 8)
  --batch-size <B>            Per-GPU batch size (default: 256 for 2b, 64 for 35b-a3b, 48 for 27b)
  --samples <N>               Questions per suite; 0 evaluates every question (default: 0)
  --context-length <L>        Context window (default: 20480)
  --max-gen-toks <G>          Max generation tokens in Thinking Mode (default: 16384)
  --no-qwen-sampling          Disable Qwen3.5 official Thinking Mode sampling (use greedy)
  --repetition-penalty <R>    Optional generation repetition penalty
  --source-only               Evaluate only the source model and save source_eval.json
  --source-report <path>      Reuse an existing source_eval.json
  --master-port <P>           torchrun rendezvous port (default: 29511)
  --dry-run                   Print the exact command without executing it
  -h, --help                  Show this help message
EOF
}

MODEL=""
SOURCE=""
CONVERTED=""
OUTPUT=""
NPROC=8
BATCH_SIZE=""
SAMPLES=0
CONTEXT_LENGTH=20480
MAX_GEN_TOKS=16384
QWEN_SAMPLING=1
REPETITION_PENALTY=""
SOURCE_ONLY=0
SOURCE_REPORT=""
MASTER_PORT=29511
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --converted) CONVERTED="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
    --max-gen-toks) MAX_GEN_TOKS="$2"; shift 2 ;;
    --no-qwen-sampling) QWEN_SAMPLING=0; shift ;;
    --repetition-penalty) REPETITION_PENALTY="$2"; shift 2 ;;
    --source-only) SOURCE_ONLY=1; shift ;;
    --source-report) SOURCE_REPORT="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" || -z "$SOURCE" || -z "$CONVERTED" || -z "$OUTPUT" ]]; then
  echo "Error: --model, --source, --converted, and --output are required." >&2
  usage >&2
  exit 2
fi

case "$MODEL" in
  2b) DEFAULT_BATCH_SIZE=256 ;;
  35b-a3b) DEFAULT_BATCH_SIZE=64 ;;
  27b) DEFAULT_BATCH_SIZE=48 ;;
  *)
    echo "Error: --model must be one of: 2b, 35b-a3b, 27b (got '$MODEL')" >&2
    exit 2
    ;;
esac

if [[ -z "$BATCH_SIZE" ]]; then
  BATCH_SIZE="$DEFAULT_BATCH_SIZE"
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_EVALUATE_OFFLINE="${HF_EVALUATE_OFFLINE:-1}"
export HF_ALLOW_CODE_EVAL=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

declare -a cmd=()
if (( NPROC > 1 )); then
  cmd+=(
    uv run --no-sync torchrun
    --nproc_per_node="$NPROC"
    --master_port="$MASTER_PORT"
    -m examples.qwen3_5.eval
  )
else
  cmd+=(uv run --no-sync python -m examples.qwen3_5.eval)
fi

cmd+=(
  "$SOURCE"
  "$CONVERTED"
  "$OUTPUT"
  --benchmarks MMLU MMLU-Pro GSM8K MATH-500 HumanEval MBPP
  --samples-per-suite "$SAMPLES"
  --batch-size "$BATCH_SIZE"
  --context-length "$CONTEXT_LENGTH"
  --max-gen-toks "$MAX_GEN_TOKS"
  --apply-chat-template
  --enable-thinking
  --confirm-run-code
)

if (( QWEN_SAMPLING )); then
  cmd+=(--qwen-sampling)
fi
if [[ -n "$REPETITION_PENALTY" ]]; then
  cmd+=(--repetition-penalty "$REPETITION_PENALTY")
fi
if (( SOURCE_ONLY )); then
  cmd+=(--source-only)
fi
if [[ -n "$SOURCE_REPORT" ]]; then
  cmd+=(--source-report "$SOURCE_REPORT")
fi

if (( DRY_RUN )); then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

(cd "$REPO_ROOT" && "${cmd[@]}")
