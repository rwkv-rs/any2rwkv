#!/usr/bin/env bash
set -euo pipefail

# Initialize Qwen3.5 PISA-RWKV7, then calibrate Bank-1 and align the far field
# at 8192 tokens. Default salience slots per KV head are 384 for 2b/27b and
# 1536 for 35b-a3b, which uses 120 Global KL steps with validation every 60 steps.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  examples/qwen3_5/scripts/convert_qwen35.sh \
    --model {2b|35b-a3b|27b} \
    --source <hf_model_dir> \
    --output <output_root_dir> \
    --train-tokens <train.bin> \
    --val-tokens <validation.bin> \
    [options]

Options:
  --stage <name>       all (default) | step1_3 | far
  --from <dir>         Input for --stage far (default: <output>/step1_3)
  --nproc <N>          GPUs for Global KL torchrun (default: 8)
  --init-device <dev>  CUDA device for single-GPU step1_3 init (default: cuda:0)
  --salience-slots <N> Salience slots per KV head for step1_3 (default: 384 for 2b/27b, 1536 for 35b-a3b)
  --master-port <P>    torchrun rendezvous port (default: 29501)
  --dry-run            Print the exact commands without executing them
  -h, --help           Show this help message

Global KL steps / validation interval: 2b 300/150, 35b-a3b 120/60, 27b 50/50.
EOF
}

MODEL=""
SOURCE=""
OUTPUT=""
TRAIN_TOKENS=""
VAL_TOKENS=""
STAGE="all"
FROM_DIR=""
NPROC=8
INIT_DEVICE="cuda:0"
SALIENCE_SLOTS=""
MASTER_PORT=29501
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --train-tokens) TRAIN_TOKENS="$2"; shift 2 ;;
    --val-tokens) VAL_TOKENS="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --from) FROM_DIR="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --init-device) INIT_DEVICE="$2"; shift 2 ;;
    --salience-slots) SALIENCE_SLOTS="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" || -z "$SOURCE" || -z "$OUTPUT" || -z "$TRAIN_TOKENS" || -z "$VAL_TOKENS" ]]; then
  echo "Error: --model, --source, --output, --train-tokens, and --val-tokens are required." >&2
  usage >&2
  exit 2
fi

case "$STAGE" in
  all|step1_3|far) ;;
  *) echo "Error: invalid --stage '$STAGE'" >&2; exit 2 ;;
esac

if [[ -n "$FROM_DIR" && "$STAGE" != "far" ]]; then
  echo "Error: --from requires --stage far." >&2
  exit 2
fi

# Defaults for 8 RTX PRO 6000 GPUs.
case "$MODEL" in
  2b)
    DEFAULT_SALIENCE_SLOTS=384
    GLOBAL_BATCH=16
    KL_BATCH_SIZE=2
    GRAD_CKPT=0
    FAR_STEPS=300
    FAR_VAL_INTERVAL=150
    ;;
  35b-a3b)
    DEFAULT_SALIENCE_SLOTS=1536
    GLOBAL_BATCH=8
    KL_BATCH_SIZE=1
    GRAD_CKPT=1
    FAR_STEPS=120
    FAR_VAL_INTERVAL=60
    ;;
  27b)
    DEFAULT_SALIENCE_SLOTS=384
    GLOBAL_BATCH=8
    KL_BATCH_SIZE=1
    GRAD_CKPT=1
    FAR_STEPS=50
    FAR_VAL_INTERVAL=50
    ;;
  *)
    echo "Error: --model must be one of: 2b, 35b-a3b, 27b (got '$MODEL')" >&2
    exit 2
    ;;
esac

SALIENCE_SLOTS="${SALIENCE_SLOTS:-$DEFAULT_SALIENCE_SLOTS}"

if [[ ! "$NPROC" =~ ^[1-9][0-9]*$ ]] || (( GLOBAL_BATCH % (NPROC * KL_BATCH_SIZE) != 0 )); then
  echo "Error: GLOBAL_BATCH=${GLOBAL_BATCH} must be divisible by nproc (${NPROC}) * batch_size (${KL_BATCH_SIZE})." >&2
  exit 2
fi
KL_GRAD_ACCUM=$(( GLOBAL_BATCH / (NPROC * KL_BATCH_SIZE) ))

STEP1_3_DIR="${OUTPUT}/step1_3"
FAR_DIR="${OUTPUT}/aligned-8192-pisa"

if (( ! DRY_RUN )); then
  [[ -d "$SOURCE" ]] || { echo "Error: source directory not found: $SOURCE" >&2; exit 2; }
  for tokens in "$TRAIN_TOKENS" "$VAL_TOKENS"; do
    [[ -f "$tokens" ]] || { echo "Error: token file not found: $tokens" >&2; exit 2; }
  done
  if [[ "$STAGE" == "far" && ! -d "${FROM_DIR:-$STEP1_3_DIR}" ]]; then
    echo "Error: checkpoint directory not found: ${FROM_DIR:-$STEP1_3_DIR}" >&2
    exit 2
  fi
fi
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

run_cmd() {
  if (( DRY_RUN )); then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$STAGE" == "all" || "$STAGE" == "step1_3" ]]; then
  cmd=(
    uv run --no-sync python -m examples.qwen3_5.convert
    "$SOURCE"
    "$STEP1_3_DIR"
    --mode init_only
    --device "$INIT_DEVICE"
    --keep-gdn
    --gqa-local-window 1024
    --gqa-sink-tokens 4
    --gqa-qk-norm
    --gqa-rope
    --gqa-far-agqa-rank 128
    --gqa-far-q-rank 128
    --gqa-far-readout-rank 32
    --gqa-far-write-gate
    --gqa-far-eviction-only
    --gqa-far-router-stats
    --gqa-far-positive-bank
    --gqa-far-salience-slots "$SALIENCE_SLOTS"
    --no-gqa-far-rope
    --no-gqa-far-shortcut
    --calibration-tokens "$TRAIN_TOKENS"
    --calibration-count 32
    --context-length 4096
    --math-calibration-sequences 32
    --min-gqa-recall 0.9
  )
  run_cmd "${cmd[@]}"
fi

if [[ "$STAGE" == "all" || "$STAGE" == "far" ]]; then
  if (( NPROC > 1 )); then
    cmd=(
      uv run --no-sync torchrun
      --nproc_per_node="$NPROC"
      --master_port="$MASTER_PORT"
      -m examples.qwen3_5.convert
    )
  else
    cmd=(uv run --no-sync python -m examples.qwen3_5.convert)
  fi

  cmd+=(
    "$SOURCE"
    "$FAR_DIR"
    --global-kl-from "${FROM_DIR:-$STEP1_3_DIR}"
    --calibrate-positive-bank
    --positive-bank-calibration-seqs 32
    --device cuda
    --keep-gdn
    --calibration-tokens "$TRAIN_TOKENS"
    --context-length 8192
    --global-kl-validation-tokens "$VAL_TOKENS"
    --global-kl-validation-context-length 8192
    --global-kl-steps "$FAR_STEPS"
    --global-kl-batch-size "$KL_BATCH_SIZE"
    --global-kl-grad-accum-steps "$KL_GRAD_ACCUM"
    --global-kl-lr 1.5e-3
    --global-kl-projection-lr-scale 0.0
    --global-kl-decay-lr-scale 0.075
    --global-kl-gqa-decay-lr-scale 0.3
    --global-kl-gdn-lr-scale 0.0
    --global-kl-hidden-weight 0.25
    --global-kl-far-weight 0.25
    --global-kl-pos-aux-weight 0.25
    --global-kl-logit-chunk-size 1024
    --global-kl-validation-interval "$FAR_VAL_INTERVAL"
    --global-kl-first-validation-step "$FAR_VAL_INTERVAL"
    --min-gqa-recall 0.9
  )

  if (( GRAD_CKPT )); then
    cmd+=(--global-kl-gradient-checkpointing)
  fi

  run_cmd "${cmd[@]}"
  run_cmd ln -sfnT "${FAR_DIR##*/}" "${OUTPUT}/final"
fi
