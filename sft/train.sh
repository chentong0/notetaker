#!/usr/bin/env bash
# SFT cold start with Slime + Megatron: imitate the teacher's notebook rewrites.
#
#   SLIME=... MEGATRON=... HF=/models/Qwen3.5-9B REF=ckpt/base-mcore \
#   DATA=data/sft.jsonl SAVE=ckpt/sft-mcore bash sft/train.sh
#
#   HF    base model in HuggingFace format (tokenizer and chat template)
#   REF   the same model in Megatron torch_dist format (scripts/convert.sh to-megatron)
#   DATA  corpus from `python -m sft.build_corpus`
#   SAVE  output directory for Megatron checkpoints (scripts/convert.sh to-hf to export)
#
# Paper settings: global batch 8, 2 epochs, Adam (0.9, 0.95), weight decay 0, 10% warmup, cosine
# decay to 0.1x; lr 1e-5 for 9B and 2e-5 for 4B; per-token loss on the assistant turn only.
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
: "${HF:?}" "${REF:?}" "${DATA:?}" "${SAVE:?}"
HF="$(realpath "${HF}")"; REF="$(realpath "${REF}")"; DATA="$(realpath "${DATA}")"
mkdir -p "${SAVE}"; SAVE="$(realpath "${SAVE}")"
case "${SIZE}" in
  4b) LR=2e-5; MIN_LR=2e-6 ;;
  9b) LR=1e-5; MIN_LR=1e-6 ;;
esac
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-2}"
NUM_ROLLOUT=$(( ($(wc -l < "${DATA}") * EPOCHS + 7) / 8 ))  # one rollout = one batch of 8

ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node "${NUM_GPUS}"
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${HF}" --ref-load "${REF}"
  --load "${SAVE}" --save "${SAVE}" --save-interval "${SAVE_INTERVAL:-100}"
  --exit-on-missing-checkpoint
  # Slime's SFT mode: no inference engine, rollouts read the corpus.
  --debug-train-only
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "${DATA}" --input-key messages --metadata-key meta
  --rollout-shuffle --rollout-seed "${SEED}" --seed "${SEED}"
  --num-rollout "${NUM_ROLLOUT}" --rollout-batch-size 8 --global-batch-size 8
  --loss-type sft_loss --loss-mask-type qwen3_5 --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  --optimizer adam --lr "${LR}" --lr-decay-style cosine --min-lr "${MIN_LR}" --lr-warmup-fraction 0.1
  --weight-decay 0.0 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0
  "${COMMON_ARGS[@]}"
)
submit train_async.py "${ARGS[@]}"
