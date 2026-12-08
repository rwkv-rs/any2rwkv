#!/usr/bin/env bash
set -euo pipefail

# Canonical reproducible conversion pipeline for Qwen3.5 -> Qwen3.5-RWKV7.
#
# Encodes the verified multi-stage recipe for Qwen3.5-2B, Qwen3.5-35B-A3B, and
# Qwen3.5-27B so that critical invariants (4096-token 11823/far_router init,
# unfrozen RWKV-7 dynamics, hidden_weight=0.25, frozen native GDN/Cmix, and
# global_batch=16) cannot drift across runs.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  examples/qwen3_5/scripts/convert_qwen35.sh \
    --model {2b|35b-a3b|27b} \
    --source <hf_model_dir> \
    --output <output_root_dir> \
    --train-tokens <true_long_4096.bin> \
    --val-tokens <validation_4096.bin> \
    [options]

Options:
  --stage <name>       all (default) | step1_3 | purefar | sweet | gold | gold2
  --from <dir>         Override input checkpoint when running a single Global KL stage
  --nproc <N>          GPUs for Global KL torchrun (default: 8)
  --init-device <dev>  CUDA device for single-GPU step1_3 init (default: cuda:0)
  --agqa-rank <R>      Override far-field AGQA rank (default: 0 for 2b/35b-a3b, 64 for 27b)
  --master-port <P>    torchrun rendezvous port (default: 29501)
  --dry-run            Print the exact commands without executing them
  -h, --help           Show this help message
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
AGQA_RANK=""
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
    --agqa-rank) AGQA_RANK="$2"; shift 2 ;;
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
  all|step1_3|purefar|sweet|gold|gold2) ;;
  *) echo "Error: invalid --stage '$STAGE'" >&2; exit 2 ;;
esac

# Model-specific verified defaults (matching published conversion checkpoints).
GLOBAL_BATCH=16
case "$MODEL" in
  2b)
    DEFAULT_AGQA_RANK=0
    KL_BATCH_SIZE=2
    GRAD_CKPT=0
    PUREFAR_STEPS=500
    SWEET_STEPS=250
    GOLD_STEPS=350
    GOLD_LR="1e-4"
    GOLD2_STEPS=150
    ;;
  35b-a3b)
    DEFAULT_AGQA_RANK=0
    KL_BATCH_SIZE=1
    GRAD_CKPT=1
    PUREFAR_STEPS=450
    SWEET_STEPS=250
    GOLD_STEPS=350
    GOLD_LR="1e-4"
    GOLD2_STEPS=150
    ;;
  27b)
    DEFAULT_AGQA_RANK=64
    KL_BATCH_SIZE=1
    GRAD_CKPT=1
    PUREFAR_STEPS=300
    SWEET_STEPS=250
    GOLD_STEPS=250
    GOLD_LR="8e-5"
    GOLD2_STEPS=150
    ;;
  *)
    echo "Error: --model must be one of: 2b, 35b-a3b, 27b (got '$MODEL')" >&2
    exit 2
    ;;
esac

if [[ -z "$AGQA_RANK" ]]; then
  AGQA_RANK="$DEFAULT_AGQA_RANK"
fi

if (( NPROC <= 0 || GLOBAL_BATCH % (NPROC * KL_BATCH_SIZE) != 0 )); then
  echo "Error: GLOBAL_BATCH=${GLOBAL_BATCH} must be divisible by nproc (${NPROC}) * batch_size (${KL_BATCH_SIZE})." >&2
  exit 2
fi
KL_GRAD_ACCUM=$(( GLOBAL_BATCH / (NPROC * KL_BATCH_SIZE) ))

if (( AGQA_RANK > 0 )); then
  PUREFAR_NAME="aligned-4096-agqa-purefar"
else
  PUREFAR_NAME="aligned-4096-purefar"
fi

STEP1_3_DIR="${OUTPUT}/step1_3"
PUREFAR_DIR="${OUTPUT}/${PUREFAR_NAME}"
SWEET_DIR="${OUTPUT}/aligned-4096-sweet"
GOLD_DIR="${OUTPUT}/aligned-4096-gold"
GOLD2_DIR="${OUTPUT}/aligned-4096-gold2"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

run_cmd() {
  if (( DRY_RUN )); then
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  (cd "$REPO_ROOT" && "$@")
}

run_step1_3() {
  local -a cmd=(
    uv run --no-sync python -m examples.qwen3_5.convert
    "$SOURCE"
    "$STEP1_3_DIR"
    --mode init_only
    --device "$INIT_DEVICE"
    --keep-gdn
    --gqa-local-window 512
    --gqa-sink-tokens 4
    --gqa-qk-norm
    --gqa-rope
    --gqa-far-agqa-rank "$AGQA_RANK"
    --calibration-tokens "$TRAIN_TOKENS"
    --calibration-count 32
    --context-length 4096
    --math-calibration-sequences 32
    --min-gqa-recall 0.9
  )
  run_cmd "${cmd[@]}"
}

run_global_kl() {
  local in_dir="$1"
  local out_dir="$2"
  local steps="$3"
  local lr="$4"
  local proj_scale="$5"
  local gqa_decay_scale="$6"
  local val_interval="${7:-50}"

  local -a cmd=()
  if (( NPROC > 1 )); then
    cmd+=(
      uv run --no-sync torchrun
      --nproc_per_node="$NPROC"
      --master_port="$MASTER_PORT"
      -m examples.qwen3_5.convert
    )
  else
    cmd+=(uv run --no-sync python -m examples.qwen3_5.convert)
  fi

  cmd+=(
    "$SOURCE"
    "$out_dir"
    --global-kl-from "$in_dir"
    --device cuda
    --keep-gdn
    --calibration-tokens "$TRAIN_TOKENS"
    --context-length 4096
    --global-kl-validation-tokens "$VAL_TOKENS"
    --global-kl-validation-context-length 4096
    --global-kl-steps "$steps"
    --global-kl-batch-size "$KL_BATCH_SIZE"
    --global-kl-grad-accum-steps "$KL_GRAD_ACCUM"
    --global-kl-lr "$lr"
    --global-kl-projection-lr-scale "$proj_scale"
    --global-kl-decay-lr-scale 0.075
    --global-kl-gqa-decay-lr-scale "$gqa_decay_scale"
    --global-kl-gdn-lr-scale 0.0
    --global-kl-hidden-weight 0.25
    --global-kl-logit-chunk-size 1024
    --global-kl-validation-interval "$val_interval"
    --global-kl-first-validation-step "$val_interval"
    --min-gqa-recall 0.9
  )

  if (( GRAD_CKPT )); then
    cmd+=(--global-kl-gradient-checkpointing)
  fi

  run_cmd "${cmd[@]}"
}

if [[ "$STAGE" == "all" || "$STAGE" == "step1_3" ]]; then
  run_step1_3
fi

if [[ "$STAGE" == "all" || "$STAGE" == "purefar" ]]; then
  run_global_kl "${FROM_DIR:-$STEP1_3_DIR}" "$PUREFAR_DIR" "$PUREFAR_STEPS" "3e-4" "0.0" "0.3" 50
fi

if [[ "$STAGE" == "all" || "$STAGE" == "sweet" ]]; then
  run_global_kl "${FROM_DIR:-$PUREFAR_DIR}" "$SWEET_DIR" "$SWEET_STEPS" "1e-4" "0.08" "0.2" 50
fi

if [[ "$STAGE" == "all" || "$STAGE" == "gold" ]]; then
  run_global_kl "${FROM_DIR:-$SWEET_DIR}" "$GOLD_DIR" "$GOLD_STEPS" "$GOLD_LR" "0.12" "0.2" 50
fi

if [[ "$STAGE" == "all" || "$STAGE" == "gold2" ]]; then
  run_global_kl "${FROM_DIR:-$GOLD_DIR}" "$GOLD2_DIR" "$GOLD2_STEPS" "6e-5" "0.25" "0.2" 50
fi

if [[ "$STAGE" == "all" && "$DRY_RUN" -eq 0 ]]; then
  ln -sfn "$(basename -- "$GOLD2_DIR")" "${OUTPUT}/final"
fi
