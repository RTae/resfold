# The CUDA toolkit of the arm MegaFold-random. benchmarks/tier2/ceiling.sh sources this file in its own shell,
# after benchmarks/cluster/gpu_env.sh, so it has no shebang and no set line of its own.
#
# MegaFold's environment holds PyTorch 2.7.0 for CUDA 12.8 (benchmarks/programs/megafold/requirements-torch.lock). Its import
# imports DeepSpeed, which reads CUDA_HOME at import on a GPU node, and gpu_env.sh loads spack's $SF_SPACK_CUDA for
# StreamFold. So this file loads spack's cuda@12.8.0 in its place and sets CUDA_HOME from its nvcc, as the MegaFold
# profiling jobs did. It stops the job, exit 1, when nvcc is missing or its release is not 12.8.
# ceiling.sh runs under set -e, so a spack call that fails must not end the job before the clear check below
[[ -z ${SF_SPACK_CUDA:-} ]] || spack unload "$SF_SPACK_CUDA" >/dev/null 2>&1 || true
spack load cuda@12.8.0 >/dev/null 2>&1 || true
MEGAFOLD_NVCC=$(command -v nvcc || true)
[[ -n "$MEGAFOLD_NVCC" ]] || { echo "FAIL: no nvcc after spack load cuda@12.8.0, so DeepSpeed cannot import" >&2; exit 1; }
CUDA_HOME=$(dirname "$(dirname "$MEGAFOLD_NVCC")")
export CUDA_HOME
MEGAFOLD_CUDA=$("$MEGAFOLD_NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
[[ "$MEGAFOLD_CUDA" == 12.8 ]] || {
  echo "FAIL: nvcc is CUDA ${MEGAFOLD_CUDA:-unknown}, but MegaFold's PyTorch is built for CUDA 12.8" >&2; exit 1; }
echo "== CUDA toolkit of MegaFold-random: $MEGAFOLD_NVCC, CUDA $MEGAFOLD_CUDA, CUDA_HOME=$CUDA_HOME"
