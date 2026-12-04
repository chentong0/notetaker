#!/usr/bin/env bash
# Convert checkpoints between HuggingFace and Megatron torch_dist formats with Slime's tools.
#
#   bash scripts/convert.sh to-megatron HF_DIR OUT_DIR
#   bash scripts/convert.sh to-hf MEGATRON_DIR ORIGIN_HF_DIR OUT_DIR
#
# MEGATRON_DIR is a save directory (its latest iteration is used) or one iter_XXXXXXX directory.
# ORIGIN_HF_DIR is the model the run started from; its config and tokenizer are copied.
set -euo pipefail
source "$(dirname "$0")/common.sh"

case "${1:-}" in
  to-megatron)
    hf="$(realpath "$2")"; mkdir -p "$3"; out="$(realpath "$3")"
    cd "${SLIME}"
    torchrun --nproc-per-node "${NUM_GPUS}" tools/convert_hf_to_torch_dist.py \
      "${MODEL_ARGS[@]}" --hf-checkpoint "${hf}" --save "${out}"
    ;;
  to-hf)
    in="$(realpath "$2")"; origin="$(realpath "$3")"; out="$(realpath -m "$4")"
    if [[ -f "${in}/latest_checkpointed_iteration.txt" ]]; then
      in="${in}/$(printf 'iter_%07d' "$(cat "${in}/latest_checkpointed_iteration.txt")")"
    fi
    cd "${SLIME}"
    python3 tools/convert_torch_dist_to_hf.py --input-dir "${in}" --output-dir "${out}" \
      --origin-hf-dir "${origin}" --vocab-size 248320 --force
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
