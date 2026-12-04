# Megatron architecture flags for Qwen3.5-9B; sourced by scripts/common.sh, defines MODEL_ARGS.
#
# Slime ships a 4B file (scripts/models/qwen3.5-4B.sh) but no 9B one. This is the 4B file with the
# values that differ in Qwen3.5-9B/config.json: hidden size 4096, FFN size 12288, and untied
# input/output embeddings.
MODEL_ARGS=(
  --spec "slime_plugins.models.qwen3_5" "get_qwen3_5_spec"

  --disable-bias-linear
  --qk-layernorm
  --group-query-attention
  --num-attention-heads 16
  --num-query-groups 4
  --kv-channels 256
  --num-layers 32
  --hidden-size 4096
  --ffn-hidden-size 12288
  --use-gated-attention

  --normalization RMSNorm
  --apply-layernorm-1p
  --position-embedding-type rope
  --norm-epsilon 1e-6
  --rotary-percent 0.25
  --swiglu
  --untie-embeddings-and-output-weights
  --vocab-size 248320
  --rotary-base 10000000
  --attention-output-gate
)
