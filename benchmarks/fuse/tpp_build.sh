#!/bin/bash
# Build the checked TPP source copy in a CPU job without changing the environment.
# Keep its build diff, library hashes and OpenMP import record. See README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
usage="usage: tpp_build.sh --src CLONE --commit SHA --out DIR"
SRC="" WANT="" OUT=""
while (( $# )); do
  case $1 in
    --src|--commit|--out)
      (( $# >= 2 )) || { echo "FAIL: $1 needs a value. $usage"; exit 2; }
      case $1 in --src) SRC=$2 ;; --commit) WANT=$2 ;; --out) OUT=$2 ;; esac
      shift 2 ;;
    *) echo "FAIL: unknown argument $1. $usage"; exit 2 ;;
  esac
done
[[ -n "$SRC" && -n "$WANT" && -n "$OUT" ]] || { echo "FAIL: name --src, --commit and --out. $usage"; exit 2; }
[[ "$WANT" =~ ^[0-9a-f]{7,40}$ ]] || { echo "FAIL: --commit is 7 to 40 hex digits of the clone's commit, not '$WANT'"; exit 2; }
[[ "$SRC" == /* && "$OUT" == /* ]] || { echo "FAIL: --src and --out are absolute paths"; exit 2; }
for v in SF_NODE SF_CARD SF_REQUIRE_PCI_BUS; do
  [[ -z "${!v:-}" ]] || { echo "FAIL: $v=${!v} is set. It makes gpu_env.sh run the card guard, and this job has no GPU"; exit 2; }
done
CODE_REPO=${BOLTZ_CP_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}
[[ -f "$CODE_REPO/benchmarks/cluster/gpu_env.sh" ]] || {
  echo "FAIL: no gpu_env.sh in $CODE_REPO: export BOLTZ_CP_REPO=<the checkout>, as Slurm runs a spooled copy"; exit 1; }
DRY=${TPP_BUILD_DRY_RUN:-0}
JOBS=${MAX_JOBS:-${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 8)}}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: MAX_JOBS is a whole number of 1 or more, not '$JOBS'"; exit 2; }
JOB=${SLURM_JOB_ID:-dry}

# ------------------------------------------------------------------ the clone
[[ -f "$SRC/setup.py" ]] || { echo "FAIL: no $SRC/setup.py: clone TPP on the login node first"; exit 5; }
HEAD=$(git -C "$SRC" rev-parse HEAD) || { echo "FAIL: $SRC is no git clone"; exit 5; }
[[ "$HEAD" == "$WANT"* ]] || { echo "FAIL: $SRC is at $HEAD, not at $WANT"; exit 5; }
MODIFIED=$(git -C "$SRC" status --porcelain --untracked-files=no) || { echo "FAIL: git status failed in $SRC"; exit 5; }
[[ -z "$MODIFIED" ]] || { echo "FAIL: $SRC has modified tracked files: $(tr '\n' ';' <<< "$MODIFIED")"; exit 5; }
SUBMODULES=$(git -C "$SRC" submodule status --recursive) || { echo "FAIL: git submodule status failed in $SRC"; exit 5; }
BAD=$(grep -E '^[-+U]' <<< "$SUBMODULES")
[[ -z "$BAD" ]] || {
  echo "FAIL: submodules not at the clone's commits (- not initialized, + another commit, U a conflict): $(tr '\n' ';' <<< "$BAD")"
  exit 5; }
for d in src build site tmp; do
  [[ ! -e "$OUT/$d" ]] || { echo "FAIL: $OUT/$d exists: an earlier build. Move or delete it by hand"; exit 1; }
done

# The patch, as one sed program: the source lists of the other models go, make gets a bound on its jobs, and the
# extension reads <cmath> first.
PATCH=(-E -e '/^sources \+= glob\.glob\("src\/csrc\/(bert|llm|gnn|dlrm)\//d' -e "s/\"-j\",/\"-j$JOBS\",/"
       -e 's/^extra_compile_args\.append\("-march=native"\)$/&; extra_compile_args += ["-include", "cmath"]/')
patch_setup() {   # FILE: patch it in place, and check the sources, the makes and the flags that remain
  sed -i.orig "${PATCH[@]}" "$1" && rm -f "$1.orig" || return 1
  local globs
  globs=$(grep -E '^sources \+= glob\.glob\(' "$1")
  [[ "$globs" == 'sources += glob.glob("src/csrc/alphafold/*.cpp")' ]] || { echo "FAIL: the patch leaves the sources: $globs"; return 1; }
  grep -q '"-j",' "$1" && { echo "FAIL: the patch leaves a bare -j"; return 1; }
  [[ $(grep -c "\"-j$JOBS\"," "$1") == 2 ]] || { echo "FAIL: the patch did not bound both makes"; return 1; }
  [[ $(grep -c 'extra_compile_args += \["-include", "cmath"\]' "$1") == 1 ]] || {
    echo "FAIL: the patch did not add -include cmath to the flags of the extension"; return 1; }
}
SCRATCH=$(mktemp -d) || { echo "FAIL: mktemp"; exit 1; }
trap 'rm -rf "$SCRATCH"' EXIT
cp "$SRC/setup.py" "$SCRATCH/setup.py" && patch_setup "$SCRATCH/setup.py" || { echo "FAIL: the patch does not fit $SRC/setup.py"; exit 5; }
DIFF=$(diff -u --label a/setup.py --label b/setup.py "$SRC/setup.py" "$SCRATCH/setup.py")

BUILD=(setup.py build --build-base "$OUT/build" --build-lib "$OUT/site" --build-temp "$OUT/tmp")
IMPORT=("$CODE_REPO/benchmarks/fuse/openmp_maps.py" torch tpp_pytorch_extension._C tpp_pytorch_extension.alphafold.Alpha_Attention)
if [[ "$DRY" == 1 ]]; then
  echo "clone $SRC at $HEAD"
  echo "submodules $(tr '\n' ';' <<< "$SUBMODULES")"
  echo "patch:"; echo "$DIFF"
  echo "copy: cp -a $SRC $OUT/src"
  echo "build: cd $OUT/src && MAX_JOBS=$JOBS \$PY ${BUILD[*]}"
  echo "sha256: $OUT/tmp/third_party_libs/*.a $OUT/site/tpp_pytorch_extension/_C*.so -> $OUT/tpp_build_${JOB}.sha256"
  echo "import: cd $OUT && PYTHONPATH=$OUT/site:\$PYTHONPATH \$PY ${IMPORT[*]}"
  echo "done"
  exit 0
fi

# ------------------------------------------------------------------ the node
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
HOST=$(hostname -s)
ME=${USER:-$(id -un)}
others() {   # our other running jobs on this node, as "ID NAME" lines. Fails when squeue fails.
  local out
  out=$(squeue -a -h -u "$ME" -w "$HOST" -t RUNNING -o "%i %j") || return 1
  awk -v me="$SLURM_JOB_ID" 'NF && $1 != me' <<< "$out"
}
tries=0
until OTHERS=$(others); do
  tries=$((tries + 1))
  (( tries < 3 )) || { echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown; no build started"; exit 4; }
  echo "WARN: squeue failed; trying again in ${TPP_BUILD_SQUEUE_RETRY_S:-30} s"
  sleep "${TPP_BUILD_SQUEUE_RETRY_S:-30}"
done
if [[ -n "$OTHERS" ]]; then
  echo "== other jobs of $ME on $HOST: $(tr '\n' ';' <<< "$OTHERS")"
  [[ "${TPP_BUILD_ALLOW_SHARED:-0}" == 1 ]] || {
    echo "FAIL: a build must not run beside a time job of $ME; set TPP_BUILD_ALLOW_SHARED=1 when none of these times" \
      "anything"; exit 3; }
fi
COMMIT=$(git -C "$CODE_REPO" rev-parse HEAD) || { echo "FAIL: $CODE_REPO is no checkout"; exit 1; }
SF_REPO="$CODE_REPO"
set +u
source "$CODE_REPO/benchmarks/cluster/gpu_env.sh"   # $PY, the project's Python; it changes to $SF_REPO
set -u
[[ -z "${TPP_BUILD_TOOLS:-}" ]] || export PATH="$TPP_BUILD_TOOLS:$PATH"
export MAX_JOBS=$JOBS
mkdir -p "$OUT" || { echo "FAIL: cannot make $OUT"; exit 1; }
RECORDS=$OUT/tpp_build_${JOB}_records.txt
SUMS=$OUT/tpp_build_${JOB}.sha256

{
  echo "== start $(date -Is) job $JOB node $HOST checkout $CODE_REPO commit $COMMIT"
  echo "clone $SRC at $HEAD"
  echo "submodules"; sed 's/^/   /' <<< "$SUBMODULES"
  echo "patch"; echo "$DIFF"
  echo "gcc $(gcc -dumpfullversion 2>&1 | head -1) g++ $(g++ -dumpfullversion 2>&1 | head -1) $(make --version 2>&1 | head -1)"
  echo "march native: $(gcc -march=native -Q --help=target 2>&1 | grep -E '^ +-march=' | tr -s ' ')"
  echo "ninja $(command -v ninja || echo none), MAX_JOBS $MAX_JOBS, PATH $PATH"
  echo "cpu $(lscpu | sed -n 's/^Model name: *//p') flags $(grep -owE 'amx_bf16|amx_tile|avx512_bf16' /proc/cpuinfo | sort -u | paste -sd' ' -)"
  echo "job cpus $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
  echo "python $PY: $("$PY" -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__, "cxx11 abi", torch._C._GLIBCXX_USE_CXX11_ABI)' 2>&1)"
  echo "-- every job on $HOST: job, user, state, CPUs, memory, GPUs, name"
  squeue -a -h -w "$HOST" -o "%i %u %T %C %m %b %j" 2>&1 | awk -v me="$JOB" '{print "   " $0 ($1 == me ? "   <- this job" : "")}'
} 2>&1 | tee -a "$RECORDS"

echo "== $(date -Is) copy $SRC to $OUT/src"
cp -a "$SRC" "$OUT/src" || { echo "FAIL: the copy failed"; exit 1; }
patch_setup "$OUT/src/setup.py" || { echo "FAIL: the patch failed on the copy"; exit 1; }
echo "== $(date -Is) build: cd $OUT/src && MAX_JOBS=$MAX_JOBS $PY ${BUILD[*]}"
start=$(date +%s)
( cd "$OUT/src" && "$PY" "${BUILD[@]}" )
rc=$?
echo "== $(date -Is) build exit $rc after $(( $(date +%s) - start )) s" | tee -a "$RECORDS"
(( rc == 0 )) || { echo "FAIL: the build failed"; exit 6; }

shopt -s nullglob
LIBS=("$OUT"/tmp/third_party_libs/*.a)
EXT=("$OUT"/site/tpp_pytorch_extension/_C*.so)
(( ${#LIBS[@]} >= 2 && ${#EXT[@]} == 1 )) || {
  echo "FAIL: the build left ${#LIBS[@]} static libraries and ${#EXT[@]} _C libraries, not 2 or more and 1"; exit 6; }
sha256sum "${LIBS[@]}" "${EXT[@]}" | tee "$SUMS"
echo "-- the import check: torch, then TPP's _C and its attention module, and the OpenMP libraries mapped" | tee -a "$RECORDS"
out=$(cd "$OUT" && PYTHONPATH="$OUT/site:${PYTHONPATH:-}" "$PY" "${IMPORT[@]}" 2>&1)
rc=$?
echo "$out" | tail -12 | tee -a "$RECORDS"
(( rc == 0 )) || { echo "FAIL: the import of the build failed"; exit 7; }
echo "== end $(date -Is)" | tee -a "$RECORDS"
echo "done"
exit 0
