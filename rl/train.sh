#!/usr/bin/env bash
# RL for the notebook model with Slime + Megatron.
#
#   SLIME=... MEGATRON=... HF=ckpt/sft-hf REF=ckpt/sft-mcore SAVE=ckpt/rl-mcore \
#   ENV_NAME=minigrid TASK_URL=http://taskhost:8001/v1 TASK_MODEL=task bash rl/train.sh
#
#   HF          the SFT model in HuggingFace format (served by SGLang; also the tokenizer)
#   REF         the SFT model's Megatron checkpoint directory (the actor's starting weights)
#   SAVE        output directory for RL checkpoints (resumes from it if it has one)
#   ENV_NAME    alfworld | minigrid | appworld (plus that environment's variables, see README)
#   TASK_URL    OpenAI-compatible endpoint of the frozen task model, served on other GPUs
#
# Each rollout draws ROLLOUT_BATCH groups; each group is G trajectories that share K+1 tasks
# (rl/rollout.py). rl/reward.py turns the per-update task rewards into causal advantages, and
# Slime takes PPO-clip steps (eps 0.2) with a per-token loss and no KL: lr 1e-6 constant,
# Adam (0.9, 0.95), grad-norm clip 1.0, temperature 1.0. The paper's scale is the default:
# 32 groups x 16 trajectories x K = 8, i.e. 4096 samples and 8 optimizer steps of 512 per rollout.
# CREDIT=next|trajectory runs the credit-assignment ablations (Table 5); K=4|16 the rollout-length ones.
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
: "${HF:?}" "${REF:?}" "${SAVE:?}" "${ENV_NAME:?}" "${TASK_URL:?}" "${TASK_MODEL:?}"
HF="$(realpath "${HF}")"; REF="$(realpath "${REF}")"
mkdir -p "${SAVE}"; SAVE="$(realpath "${SAVE}")"
K="${K:-8}"; G="${G:-16}"; ROLLOUT_BATCH="${ROLLOUT_BATCH:-32}"; GLOBAL_BATCH="${GLOBAL_BATCH:-512}"
if (( G * ROLLOUT_BATCH * K % GLOBAL_BATCH )); then
  # Slime silently drops the remainder of a rollout that doesn't fill a global batch.
  echo "G x ROLLOUT_BATCH x K must be a multiple of GLOBAL_BATCH" >&2; exit 2
fi

CFG="${SAVE}/notetaker.yaml"  # read by the hooks; Slime copies every key onto args
cat > "${CFG}" <<EOF
notetaker_env: "${ENV_NAME}"
notetaker_split: "train"
notetaker_k: ${K}
notetaker_gamma: 1.0
notetaker_credit: "${CREDIT:-causal}"
notetaker_reward: "${REWARD:-success}"
notetaker_task_url: "${TASK_URL}"
notetaker_task_model: "${TASK_MODEL}"
notetaker_max_prompt_tokens: 32000
notetaker_threads: $(( G * ROLLOUT_BATCH ))
EOF

ARGS=(
  # Training and SGLang share this node's GPUs, taking turns.
  --actor-num-nodes 1 --actor-num-gpus-per-node "${NUM_GPUS}"
  --colocate --num-gpus-per-node "${NUM_GPUS}" --rollout-num-gpus "${NUM_GPUS}"
  --rollout-num-gpus-per-engine 1
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${HF}"
  --ref-load "${REF}"  # starting weights only: no KL term is configured, so no reference model
  --load "${SAVE}" --save "${SAVE}" --save-interval "${SAVE_INTERVAL:-10}"
  --exit-on-missing-checkpoint
  # No --prompt-data: Slime hands out blank samples and the hook draws tasks from group_index.
  --num-rollout "${NUM_ROLLOUT:-200}"
  --seed "${SEED:-1234}" --rollout-seed "${ROLLOUT_SEED:-42}"
  --rollout-batch-size "${ROLLOUT_BATCH}" --n-samples-per-prompt "${G}"
  --rollout-max-response-len 32768 --rollout-temperature 1.0
  --advantage-estimator grpo --eps-clip 0.2 --entropy-coef 0.0  # PPO-clip 0.2, no KL, no entropy
  --custom-generate-function-path rl.rollout.generate
  --custom-reward-post-process-path rl.reward.post_process
  --custom-config-path "${CFG}"
  --global-batch-size "${GLOBAL_BATCH}"
  --optimizer adam --lr 1e-6 --lr-decay-style constant
  --weight-decay 0.0 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0
  --calculate-per-token-loss
  "${COMMON_ARGS[@]}"
)
submit train.py "${ARGS[@]}"
