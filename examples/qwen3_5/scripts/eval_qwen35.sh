#!/usr/bin/env bash
set -euo pipefail

# Evaluate Qwen3.5 and Qwen3.5-RWKV7 with native lm-eval settings.
# Multiple-choice suites (MMLU, MMLU-Pro, C-Eval) always use non-thinking
# loglikelihood with the original task prompts. Code suites (HumanEval, MBPP)
# use non-thinking chat because lm-eval's instruct templates inject gen_prefix.
# Reasoning suites (GSM8K, MATH-500) use Thinking mode by default.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  examples/qwen3_5/scripts/eval_qwen35.sh \
    --model {2b|35b-a3b|27b} \
    --source <hf_model_dir> \
    [--converted <converted_checkpoint_dir>] \
    --output <eval_output_dir> \
    [options]

Options:
  --nproc <N>                 GPUs for distributed eval (default: 8)
  --batch-size <B>            Per-GPU loglikelihood batch size (default: 16 for 2b, 4 for 35b-a3b/27b)
  --gen-batch-size <B>        Per-GPU generation batch size (default: 128 for 2b, 32 for 35b-a3b, 16 for 27b)
  --samples <N>               Questions per suite; 0 evaluates every question (default: 0)
  --thinking                  Use Thinking mode for generation (default)
  --chat, --no-thinking       Use non-thinking chat for generation
  --context-length <L>        Context window (thinking: 20480, chat: 8192)
  --max-gen-toks <G>          Generation token limit (thinking: 16384, chat: 2048)
  --gen-kwargs <options>      Override native lm-eval generation options (key=value,...)
  --source-only               Save source_eval.json without a converted checkpoint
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
GEN_BATCH_SIZE=""
SAMPLES=0
THINKING=1
CONTEXT_LENGTH=""
MAX_GEN_TOKS=""
GEN_KWARGS=""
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
    --gen-batch-size) GEN_BATCH_SIZE="$2"; shift 2 ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --chat|--no-thinking) THINKING=0; shift ;;
    --thinking) THINKING=1; shift ;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
    --max-gen-toks) MAX_GEN_TOKS="$2"; shift 2 ;;
    --gen-kwargs) GEN_KWARGS="$2"; shift 2 ;;
    --source-only) SOURCE_ONLY=1; shift ;;
    --source-report) SOURCE_REPORT="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" || -z "$SOURCE" || -z "$OUTPUT" || ( -z "$CONVERTED" && "$SOURCE_ONLY" -eq 0 ) ]]; then
  echo "Error: --model, --source, and --output are required, along with --converted unless using --source-only." >&2
  usage >&2
  exit 2
fi

case "$MODEL" in
  2b) DEFAULT_BATCH_SIZE=16; DEFAULT_GEN_BATCH_SIZE=128 ;;
  35b-a3b) DEFAULT_BATCH_SIZE=4; DEFAULT_GEN_BATCH_SIZE=32 ;;
  27b) DEFAULT_BATCH_SIZE=4; DEFAULT_GEN_BATCH_SIZE=16 ;;
  *)
    echo "Error: --model must be one of: 2b, 35b-a3b, 27b (got '$MODEL')" >&2
    exit 2
    ;;
esac

BATCH_SIZE="${BATCH_SIZE:-$DEFAULT_BATCH_SIZE}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-$DEFAULT_GEN_BATCH_SIZE}"
if (( THINKING )); then
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-20480}"
  MAX_GEN_TOKS="${MAX_GEN_TOKS:-16384}"
  GEN_KWARGS="${GEN_KWARGS:-do_sample=True,temperature=0.6,top_p=0.95,top_k=20,repetition_penalty=1.05}"
  THINKING_FLAG=--enable-thinking
else
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
  MAX_GEN_TOKS="${MAX_GEN_TOKS:-2048}"
  THINKING_FLAG=--no-enable-thinking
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
  "${CONVERTED:-$SOURCE}"
  "$OUTPUT"
  --benchmarks MMLU MMLU-Pro GSM8K MATH-500 HumanEval MBPP
  --samples-per-suite "$SAMPLES"
  --batch-size "$BATCH_SIZE"
  --gen-batch-size "$GEN_BATCH_SIZE"
  --context-length "$CONTEXT_LENGTH"
  --max-gen-toks "$MAX_GEN_TOKS"
  --apply-chat-template
  "$THINKING_FLAG"
  --confirm-run-code
)

if [[ -n "$GEN_KWARGS" ]]; then
  cmd+=(--gen-kwargs "$GEN_KWARGS")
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
