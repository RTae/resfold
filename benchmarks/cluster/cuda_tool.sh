#!/bin/bash
# Print the selected CUDA profiler tool path without loading an environment.

(( $# == 1 )) || { echo "usage: cuda_tool.sh TOOL" >&2; exit 2; }
spec=${SF_SPACK_CUDA:-$(sed -n 's/^ *export SF_SPACK_CUDA=\(cuda@[^ ;]*\)$/\1/p' \
  "$(dirname "${BASH_SOURCE[0]}")/gpu_env.sh" 2>/dev/null)}
[[ -n $spec ]] || exit 1
root=$(set +u; source "${CUDA_TOOL_SPACK_SETUP:-/home/spack/spack/share/spack/setup-env.sh}" >/dev/null 2>&1 && \
  spack location -i "$spec" 2>/dev/null) || true
[[ -n $root && -x $root/bin/$1 ]] || exit 1
echo "$root/bin/$1"
