#!/usr/bin/env bash
# Build the training + evaluation environment with uv, mirroring Slime's Dockerfile at the Slime
# commit this repo's patch targets. Run it on a GPU node (it compiles CUDA extensions):
#
#   ENV_ROOT=/path/to/env JOBS=8 bash scripts/install_env.sh
#
# Produces $ENV_ROOT/{.venv,slime,sglang,Megatron-LM}. Afterwards:
#
#   source $ENV_ROOT/activate.sh      # venv + CUDA module + SLIME / MEGATRON
#
# The serving side (frozen task model, evaluation) uses the same SGLang build:
#   python -m sglang.launch_server --model-path Qwen/Qwen3.5-9B --port 8001 \
#       --served-model-name task --reasoning-parser qwen3
set -euo pipefail

ROOT="${ENV_ROOT:?set ENV_ROOT to an install directory (not your home: it has a 10 GB quota)}"
JOBS="${JOBS:-${SLURM_CPUS_PER_TASK:-1}}"   # parallel compile jobs: size to your allocation
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SLIME_COMMIT=2f4bd0d8                      # patches/slime-sft-debug-train-only.patch targets this
SGLANG_TAG=v0.5.10.post1                   # the slimerl/sglang base image of that commit
MEGATRON_COMMIT=1dcf0dafa884ad52ffb243625717a3471643e087
CUDA_MODULE="${CUDA_MODULE:-cuda/12.9.1}"
GCC_MODULE="${GCC_MODULE:-gcc/13.2.0}"

mkdir -p "${ROOT}"; ROOT="$(realpath "${ROOT}")"
cat > "${ROOT}/activate.sh" <<EOF
# source me
module load ${CUDA_MODULE} ${GCC_MODULE} 2>/dev/null || true
export CUDA_HOME="\${CUDA_HOME:-\$(dirname "\$(dirname "\$(command -v nvcc)")")}"
source "${ROOT}/.venv/bin/activate"
export SLIME="${ROOT}/slime" MEGATRON="${ROOT}/Megatron-LM"
export UV_CACHE_DIR="\${UV_CACHE_DIR:-${ROOT}/.cache/uv}"
export no_proxy="\${no_proxy:+\${no_proxy},}localhost,127.0.0.1" NO_PROXY="\${NO_PROXY:+\${NO_PROXY},}localhost,127.0.0.1"
# Transformer Engine dlopens cuDNN/NCCL; torch's pip wheels keep them inside site-packages.
_nv="${ROOT}/.venv/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="\${_nv}/cudnn/lib:\${_nv}/nccl/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
EOF
# shellcheck disable=SC1091
source "${ROOT}/activate.sh" || true
command -v nvcc >/dev/null || { echo "nvcc not found: load a CUDA 12.9 toolkit" >&2; exit 1; }
export MAX_JOBS="${JOBS}" NVCC_THREADS=2 CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"   # H100/H200; add 8.0 for A100
cd "${ROOT}"

step() { echo; echo "=== $* ($(date +%T))"; }
have() { python - "$1" <<'PY' 2>/dev/null
import importlib, sys; importlib.import_module(sys.argv[1])
PY
}
clone() {  # clone <url> <dir> <ref>
  [[ -d "$2/.git" ]] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}

step "venv"
[[ -x .venv/bin/python ]] || uv venv -q --python 3.12 --seed .venv
source .venv/bin/activate
PIP=(uv pip install --python .venv/bin/python)

step "torch 2.9.1 (cu129)"
"${PIP[@]}" torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu129
"${PIP[@]}" cmake ninja packaging wheel "setuptools>=70" psutil pybind11

step "sglang ${SGLANG_TAG} + slime patch"
clone https://github.com/sgl-project/sglang.git sglang "${SGLANG_TAG}"
clone https://github.com/THUDM/slime.git slime "${SLIME_COMMIT}"
if git -C sglang apply --check "${ROOT}/slime/docker/patch/latest/sglang.patch" 2>/dev/null; then
  git -C sglang apply "${ROOT}/slime/docker/patch/latest/sglang.patch"
fi
"${PIP[@]}" -e sglang/python   # torch 2.9.1+cu129 above already satisfies its torch==2.9.1 pin

step "flash-attn 2.7.4.post1 (compiles; slow)"
# sglang brings flash-attn-4, which also provides `flash_attn`; FA2 is the compiled flash_attn_2_cuda
have flash_attn_2_cuda || "${PIP[@]}" --no-build-isolation flash-attn==2.7.4.post1

step "mbridge, flash-linear-attention, transformer-engine 2.10, apex"
"${PIP[@]}" --no-deps "git+https://github.com/ISEEKYAN/mbridge.git@89eb10887887bc74853f89a4de258c0702932a1c"
"${PIP[@]}" flash-linear-attention==0.4.1
"${PIP[@]}" nvidia-cudnn-cu12==9.16.0.29
# Extensions below compile against cuDNN and NCCL from torch's pip wheels (namespace packages without
# __file__). Their libs ship only as .so.N, so unversioned links for -lcudnn/-lnccl go in a build dir.
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export CUDNN_PATH="${SITE}/nvidia/cudnn" NCCL_HOME="${SITE}/nvidia/nccl"
mkdir -p "${ROOT}/.buildlibs"
for lib in "${CUDNN_PATH}"/lib/libcudnn*.so.* "${NCCL_HOME}"/lib/libnccl.so.*; do
  ln -sf "${lib}" "${ROOT}/.buildlibs/$(basename "${lib%%.so.*}").so"
done
export CPATH="${CUDNN_PATH}/include:${NCCL_HOME}/include${CPATH:+:${CPATH}}"
export LIBRARY_PATH="${ROOT}/.buildlibs:${CUDNN_PATH}/lib:${NCCL_HOME}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
have transformer_engine.pytorch || "${PIP[@]}" --no-build-isolation "transformer_engine[pytorch]==2.10.0"
have apex || NVCC_APPEND_FLAGS="--threads 2" APEX_CPP_EXT=1 APEX_CUDA_EXT=1 APEX_PARALLEL_BUILD="${JOBS}" \
  "${PIP[@]}" --no-build-isolation "git+https://github.com/NVIDIA/apex.git@10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4"

step "Megatron-LM ${MEGATRON_COMMIT:0:8} + slime patch"
clone https://github.com/NVIDIA/Megatron-LM.git Megatron-LM "${MEGATRON_COMMIT}"
git -C Megatron-LM submodule update -q --init --recursive
if git -C Megatron-LM apply --check "${ROOT}/slime/docker/patch/latest/megatron.patch" 2>/dev/null; then
  git -C Megatron-LM apply "${ROOT}/slime/docker/patch/latest/megatron.patch"
fi
"${PIP[@]}" --no-build-isolation -e Megatron-LM

step "torch_memory_saver, Megatron-Bridge, modelopt"
TMS_CUDA_MAJOR=12 "${PIP[@]}" --no-build-isolation --reinstall-package torch_memory_saver \
  "git+https://github.com/fzyzcjy/torch_memory_saver.git@a193d9dd1b877d33c64a41cfb3db9f867df2d926"
"${PIP[@]}" --no-deps --no-build-isolation "git+https://github.com/radixark/Megatron-Bridge.git@bridge"
"${PIP[@]}" --no-build-isolation "nvidia-modelopt[torch]>=0.37.0"

step "slime ${SLIME_COMMIT} + this repo's patch"
"${PIP[@]}" -r slime/requirements.txt "transformers==5.3.0"
if git -C slime apply --check "${REPO}/patches/slime-sft-debug-train-only.patch" 2>/dev/null; then
  git -C slime apply "${REPO}/patches/slime-sft-debug-train-only.patch"
fi
"${PIP[@]}" --no-deps -e slime
"${PIP[@]}" --reinstall-package sglang-router \
  https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-5f8d397/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl
"${PIP[@]}" nvidia-cudnn-cu12==9.16.0.29 "numpy<2" "ml-dtypes<0.6"   # pytorch#168167; numpy 1.x for Megatron (ml-dtypes 0.6+ needs numpy 2)

step "notetaker environments (MiniGrid, ALFWorld)"
"${PIP[@]}" -r "${REPO}/requirements.txt" "numpy<2" "ml-dtypes<0.6"
"${PIP[@]}" alfworld "numpy<2" "ml-dtypes<0.6" "transformers==5.3.0"

step "checks"
python - <<'PY'
import torch, sglang, transformers, megatron.core, slime, flash_attn, transformer_engine, fla, minigrid
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
from importlib.metadata import version
print(*(f"{p} {version(p)}" for p in ("sglang", "transformers", "megatron-core", "transformer-engine", "flash-attn")))
from transformers import AutoConfig  # noqa: F401
from transformers.models.qwen3_5 import Qwen3_5Config  # noqa: F401  (Qwen3.5 support)
import sglang_router; assert "slime" in sglang_router.__version__, sglang_router.__version__
print("ok")
PY
echo "done: source ${ROOT}/activate.sh"
