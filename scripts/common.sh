# Shared by sft/train.sh, rl/train.sh and scripts/convert.sh. Source it; don't run it.
#
#   SLIME     a Slime checkout with patches/slime-sft-debug-train-only.patch applied
#   MEGATRON  the Megatron-LM checkout that Slime uses
#   SIZE      4b or 9b (default 9b): picks the Megatron architecture flags
#   NUM_GPUS  GPUs on this node (default 8)

: "${SLIME:?set SLIME to a Slime checkout (see README)}"
: "${MEGATRON:?set MEGATRON to the Megatron-LM checkout Slime uses}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIZE="${SIZE:-9b}"
NUM_GPUS="${NUM_GPUS:-8}"
SLIME="$(realpath "${SLIME}")"
MEGATRON="$(realpath "${MEGATRON}")"
export PYTHONPATH="${MEGATRON}:${SLIME}:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Megatron architecture flags -> MODEL_ARGS. Qwen3.5 mixes full and linear attention layers, so the
# layer spec has to be given explicitly rather than read from the HF config.
case "${SIZE}" in
  9b) source "${REPO}/configs/qwen3.5-9b.sh" ;;              # Slime ships no 9B file
  4b) source "${SLIME}/scripts/models/qwen3.5-4B.sh" ;;
  *) echo "SIZE must be 4b or 9b, got ${SIZE}" >&2; exit 2 ;;
esac

# Parallelism, memory and numerics shared by SFT and RL (one node, TP 4, no context parallelism).
COMMON_ARGS=(
  --tensor-model-parallel-size "${TP:-4}" --sequence-parallel
  --pipeline-model-parallel-size 1 --context-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --recompute-loss-function
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-32768}" --seq-length 65536
  # Megatron defaults both dropouts to 0.1; the old-policy and training log-probs must match.
  --attention-dropout 0.0 --hidden-dropout 0.0
  --attention-softmax-in-fp32 --accumulate-allreduce-grads-in-fp32 --attention-backend flash
)

# Run a Slime entrypoint (train.py or train_async.py) as a Ray job on this node.
submit() {
  local entry="$1"; shift
  local runtime_env
  runtime_env="$(python3 - <<'PY'
import json, os
keep = ("PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS", "ALFWORLD_DATA", "APPWORLD_ROOT",
        "APPWORLD_SERVERS", "OPENAI_API_KEY", "HF_HOME", "WANDB_API_KEY")
env = {k: os.environ[k] for k in keep if k in os.environ}
env.update(PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print(json.dumps({"env_vars": env}))
PY
)"
  cd "${SLIME}"  # the job runs its entrypoint from the directory Ray was started in
  ray start --head --num-gpus "${NUM_GPUS}" --disable-usage-stats
  trap 'ray stop --force' EXIT
  ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${runtime_env}" -- \
    python3 "${entry}" "$@"
}
