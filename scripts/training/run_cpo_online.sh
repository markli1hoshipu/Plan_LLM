#!/usr/bin/env bash
# Run from the repository root. Extra CLI flags are passed through.
set -euo pipefail
NUM_GPUS="${NUM_GPUS:-4}"
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPUS must be positive" >&2
    exit 2
fi
args=(
    --model_path "${MODEL_PATH:-./checkpoints/sft}"
    --train_data_path "${TRAIN_DATA:-./data/train/reorder_data.jsonl}"
    --eval_data_path "${EVAL_DATA:-./data/eval}"
    --output_dir "${OUTPUT_DIR:-./checkpoints/cpo}"
)
if [[ -n "${GRAD_ACCUM:-}" ]]; then
    args+=(--gradient_accumulation_steps "$GRAD_ACCUM")
fi
if [[ -n "${MODEL_SUBFOLDER:-}" ]]; then
    args+=(--model_subfolder "$MODEL_SUBFOLDER")
fi
export TOKENIZERS_PARALLELISM=false
if (( NUM_GPUS == 1 )); then
    exec python scripts/training/train_cpo_online.py "${args[@]}" "$@"
fi
launch=(--standalone)
if [[ "${OS:-}" == "Windows_NT" ]]; then
    # Windows PyTorch wheels can lack libuv in the torchrun rendezvous server.
    export USE_LIBUV=0 TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
    launch=(--rdzv-backend=c10d --rdzv-conf=store_type=file --local-addr=127.0.0.1)
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec python -m torch.distributed.run "${launch[@]}" --nproc_per_node="$NUM_GPUS" \
    scripts/training/train_cpo_online.py "${args[@]}" "$@"
