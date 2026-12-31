#!/usr/bin/env bash
# Run unmodified official accuracy, compute-time, and peak-memory baselines
# for AlphaFold 3, Boltz-2 (v2.2.1), and OpenFold3 (0.4.3 preview2).
#
# Supports three input modes:
#   1) --targets TARGETS.tsv                (3 columns: id fold_input.json reference.cif)
#   2) --prepared-dir DIR [--cases LIST]    (whole-PDB assembly folders from prepare_inputs.sh)
#   3) --prepared-dir DIR --crops LIST      (flat n<N> crop folders with source assembly cropping)
#
# Stages:
#   prep   (CPU): resolve/convert inputs, crop references if needed, write targets_resolved.tsv + prep_manifest.json
#   fold   (GPU): run one fresh subprocess per (model, target, seed) via tools/official_baseline/{af3,boltz2,openfold3,bioir}.py
#   score  (CPU): score TM-score, CA lDDT, local covalent geometry, and optional interfaces via score_baseline.py
#   all         : prep -> fold -> score

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd -P)

usage() {
  cat <<'EOF'
Usage: run_official_baseline.sh --out DIR (--targets TSV | --prepared-dir DIR) [options]

Input selection (choose one):
  --targets FILE              TSV with lines: id fold_input.json reference.cif
  --prepared-dir DIR          Root produced by benchmarks/inputs/prepare_inputs.sh
  --cases LIST                Comma-separated folder names under --prepared-dir (default: manifest case_names)
  --crops LIST                Comma-separated token lengths N under --prepared-dir/n<N>

Run control:
  --out DIR                   Output root directory (required)
  --stage STAGE               prep | fold | score | all (default: all)
  --models LIST               Comma-separated subset of af3,boltz2,openfold3,bioir_boltz2,bioir_openfold3, or 'all' (default: af3,boltz2,openfold3)
  --seeds LIST                Comma-separated integer seeds (default: 1)
  --allow-partial             Keep going cleanly for scoring and exit 0 when partial results are expected
  --stop-after-oom            Stop running larger targets for a (model, seed) after its first GPU OOM
  --allow-unpinned            Allow unpinned/dirty upstream checkouts
  --dry-run                   Print planned prep/fold/score steps without writing files or launching inference

Precision and runtime options:
  --af3-precision MODE        official | fp32 (default: official)
  --b2-precision MODE         bf16-mixed | 32-true (default: bf16-mixed)
  --of3-precision MODE        32-true | bf16-mixed (default: 32-true)
  --bioir-precision MODE      bf16-mixed | 32-true (default: bf16-mixed)
  --bioir-cuda-graph MODE     auto | off (default: auto)
  --bioir-frame-reuse MODE    auto | exact (default: auto)
  --bioir-compact-confidence 0|1  Use BioIR compact confidence reduction (default: 1)
  --of3-deepspeed MODE        off | on | auto (default: off)
  --af3-memory MODE           docker | unified-docker (default: docker)
  --af3-flash-attention MODE  triton | xla | cudnn (default: triton)
  --allocator MODE            default | expandable (default: default)
  --warmup 0|1                Untimed warm-up pass before timed repeats (default: 0)
  --repeats N                 Measured repeats per cell (default: 1)
  --samples N                 Diffusion samples per seed (default: 5)
  --steps N                   Diffusion sampling steps (default: 200)
  --af3-recycles N            AF3 trunk recycles (default: 10)
  --b2-recycles N             Boltz-2 trunk recycles (default: 3)
  --of3-recycles N            OpenFold3 trunk recycles (default: 3)
  --of3-chunk-size N          OpenFold3 chunk size (default: 1024)

Scoring options:
  --summary-dir DIR           Optional score summary directory (default: <out>/summary)
  --monlib DIR                Optional verified CCP4 monomer library directory for geometry scoring
  --usalign BIN               Path to USalign executable
  --with-interfaces           Also run DockQ / ligand RMSD scoring via score_interfaces_ligands.py
  --ccd FILE                  CCD extract required when --with-interfaces is set
  --all-samples               Also write baseline_all_samples.csv
  --markdown-out FILE         Write a Markdown baseline summary generated from baseline_summary.json
  --markdown-title TEXT       Heading text for --markdown-out
  --dataset-note TEXT         Dataset description shown in --markdown-out
  --overwrite-markdown        Allow overwriting an existing --markdown-out file
  -h, --help                  Show this help and exit
EOF
}

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

refuse() {
  echo "REFUSED: $*" >&2
  exit 1
}

resolve_abs() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

OUT=""
TARGETS=""
PREPARED_DIR=""
CASES=""
CROPS=""
STAGE="all"
MODELS="af3,boltz2,openfold3"
SEEDS="1"
AF3_PRECISION="official"
B2_PRECISION="bf16-mixed"
OF3_PRECISION="32-true"
BIOIR_PRECISION="bf16-mixed"
BIOIR_CUDA_GRAPH="auto"
BIOIR_FRAME_REUSE="auto"
BIOIR_COMPACT_CONFIDENCE=1
OF3_DEEPSPEED="off"
AF3_MEMORY="docker"
AF3_FLASH_ATTENTION="triton"
ALLOCATOR="default"
WARMUP=0
REPEATS=1
SAMPLES=5
STEPS=200
AF3_RECYCLES=10
B2_RECYCLES=3
OF3_RECYCLES=3
OF3_CHUNK_SIZE=1024
SUMMARY_DIR=""
MONLIB=""
USALIGN_ARG="${USALIGN:-}"
WITH_INTERFACES=0
CCD=""
ALL_SAMPLES=0
ALLOW_PARTIAL=0
STOP_AFTER_OOM=0
ALLOW_UNPINNED=0
DRY_RUN=0
MARKDOWN_OUT=""
MARKDOWN_TITLE=""
DATASET_NOTE=""
OVERWRITE_MARKDOWN=0

need_val() {
  (( $# >= 2 )) || fail "missing value for $1"
}

while (( $# > 0 )); do
  case "$1" in
    --targets) need_val "$@"; TARGETS="$2"; shift 2 ;;
    --prepared-dir) need_val "$@"; PREPARED_DIR="$2"; shift 2 ;;
    --cases) need_val "$@"; CASES="$2"; shift 2 ;;
    --crops) need_val "$@"; CROPS="$2"; shift 2 ;;
    --out) need_val "$@"; OUT="$2"; shift 2 ;;
    --stage) need_val "$@"; STAGE="$2"; shift 2 ;;
    --models) need_val "$@"; MODELS="$2"; shift 2 ;;
    --seeds) need_val "$@"; SEEDS="$2"; shift 2 ;;
    --af3-precision) need_val "$@"; AF3_PRECISION="$2"; shift 2 ;;
    --b2-precision) need_val "$@"; B2_PRECISION="$2"; shift 2 ;;
    --of3-precision) need_val "$@"; OF3_PRECISION="$2"; shift 2 ;;
    --bioir-precision) need_val "$@"; BIOIR_PRECISION="$2"; shift 2 ;;
    --bioir-cuda-graph) need_val "$@"; BIOIR_CUDA_GRAPH="$2"; shift 2 ;;
    --bioir-frame-reuse) need_val "$@"; BIOIR_FRAME_REUSE="$2"; shift 2 ;;
    --bioir-compact-confidence) need_val "$@"; BIOIR_COMPACT_CONFIDENCE="$2"; shift 2 ;;
    --of3-deepspeed) need_val "$@"; OF3_DEEPSPEED="$2"; shift 2 ;;
    --af3-memory) need_val "$@"; AF3_MEMORY="$2"; shift 2 ;;
    --af3-flash-attention) need_val "$@"; AF3_FLASH_ATTENTION="$2"; shift 2 ;;
    --allocator) need_val "$@"; ALLOCATOR="$2"; shift 2 ;;
    --warmup) need_val "$@"; WARMUP="$2"; shift 2 ;;
    --repeats) need_val "$@"; REPEATS="$2"; shift 2 ;;
    --samples) need_val "$@"; SAMPLES="$2"; shift 2 ;;
    --steps) need_val "$@"; STEPS="$2"; shift 2 ;;
    --af3-recycles) need_val "$@"; AF3_RECYCLES="$2"; shift 2 ;;
    --b2-recycles) need_val "$@"; B2_RECYCLES="$2"; shift 2 ;;
    --of3-recycles) need_val "$@"; OF3_RECYCLES="$2"; shift 2 ;;
    --of3-chunk-size) need_val "$@"; OF3_CHUNK_SIZE="$2"; shift 2 ;;
    --summary-dir) need_val "$@"; SUMMARY_DIR="$2"; shift 2 ;;
    --monlib) need_val "$@"; MONLIB="$2"; shift 2 ;;
    --usalign) need_val "$@"; USALIGN_ARG="$2"; shift 2 ;;
    --ccd) need_val "$@"; CCD="$2"; shift 2 ;;
    --with-interfaces) WITH_INTERFACES=1; shift ;;
    --all-samples) ALL_SAMPLES=1; shift ;;
    --allow-partial) ALLOW_PARTIAL=1; shift ;;
    --stop-after-oom) STOP_AFTER_OOM=1; shift ;;
    --allow-unpinned) ALLOW_UNPINNED=1; shift ;;
    --markdown-out) need_val "$@"; MARKDOWN_OUT="$2"; shift 2 ;;
    --markdown-title) need_val "$@"; MARKDOWN_TITLE="$2"; shift 2 ;;
    --dataset-note) need_val "$@"; DATASET_NOTE="$2"; shift 2 ;;
    --overwrite-markdown) OVERWRITE_MARKDOWN=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option: $1" ;;
  esac
done

[[ -n "$OUT" ]] || fail "--out is required"
OUT=$(resolve_abs "$OUT")

case "$STAGE" in
  prep|fold|score|all) ;;
  *) fail "invalid --stage '$STAGE' (expected prep, fold, score, or all)" ;;
esac

if [[ -n "$TARGETS" && -n "$PREPARED_DIR" ]]; then
  fail "--targets and --prepared-dir are mutually exclusive"
fi
if [[ -n "$CASES" && -n "$CROPS" ]]; then
  fail "--cases and --crops are mutually exclusive"
fi
if [[ -n "$TARGETS" && ( -n "$CASES" || -n "$CROPS" ) ]]; then
  fail "--cases and --crops require --prepared-dir, not --targets"
fi
if [[ -z "$TARGETS" && -z "$PREPARED_DIR" ]]; then
  if [[ "$STAGE" == prep || "$STAGE" == all ]]; then
    fail "provide either --targets TSV or --prepared-dir DIR"
  fi
  if (( DRY_RUN == 0 )) && [[ ! -f "$OUT/targets_resolved.tsv" ]]; then
    fail "provide --targets or --prepared-dir (or run --stage prep into $OUT first)"
  fi
fi

[[ -z "$TARGETS" ]] || TARGETS=$(resolve_abs "$TARGETS")
[[ -z "$PREPARED_DIR" ]] || PREPARED_DIR=$(resolve_abs "$PREPARED_DIR")
[[ -z "$SUMMARY_DIR" ]] || SUMMARY_DIR=$(resolve_abs "$SUMMARY_DIR")
[[ -z "$MONLIB" ]] || MONLIB=$(resolve_abs "$MONLIB")
[[ -z "$CCD" ]] || CCD=$(resolve_abs "$CCD")
[[ -z "$MARKDOWN_OUT" ]] || MARKDOWN_OUT=$(resolve_abs "$MARKDOWN_OUT")

case "$AF3_PRECISION" in official|fp32) ;; *) fail "invalid --af3-precision '$AF3_PRECISION'" ;; esac
case "$B2_PRECISION" in bf16-mixed|32-true) ;; *) fail "invalid --b2-precision '$B2_PRECISION'" ;; esac
case "$OF3_PRECISION" in 32-true|bf16-mixed) ;; *) fail "invalid --of3-precision '$OF3_PRECISION'" ;; esac
case "$OF3_DEEPSPEED" in off|on|auto) ;; *) fail "invalid --of3-deepspeed '$OF3_DEEPSPEED'" ;; esac
case "$BIOIR_PRECISION" in bf16-mixed|32-true) ;; *) fail "invalid --bioir-precision '$BIOIR_PRECISION'" ;; esac
case "$BIOIR_CUDA_GRAPH" in auto|off) ;; *) fail "invalid --bioir-cuda-graph '$BIOIR_CUDA_GRAPH'" ;; esac
case "$BIOIR_FRAME_REUSE" in auto|exact) ;; *) fail "invalid --bioir-frame-reuse '$BIOIR_FRAME_REUSE'" ;; esac
case "$BIOIR_COMPACT_CONFIDENCE" in 0|1) ;; *) fail "invalid --bioir-compact-confidence '$BIOIR_COMPACT_CONFIDENCE'" ;; esac
case "$AF3_MEMORY" in docker|unified-docker) ;; *) fail "invalid --af3-memory '$AF3_MEMORY'" ;; esac
case "$AF3_FLASH_ATTENTION" in triton|xla|cudnn) ;; *) fail "invalid --af3-flash-attention '$AF3_FLASH_ATTENTION'" ;; esac
case "$ALLOCATOR" in default|expandable) ;; *) fail "invalid --allocator '$ALLOCATOR'" ;; esac
case "$WARMUP" in 0|1) ;; *) fail "invalid --warmup '$WARMUP' (expected 0 or 1)" ;; esac
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || fail "--repeats must be >= 1"
[[ "$SAMPLES" =~ ^[1-9][0-9]*$ ]] || fail "--samples must be >= 1"
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || fail "--steps must be >= 1"
[[ "$AF3_RECYCLES" =~ ^[0-9]+$ ]] || fail "--af3-recycles must be >= 0"
[[ "$B2_RECYCLES" =~ ^[0-9]+$ ]] || fail "--b2-recycles must be >= 0"
[[ "$OF3_RECYCLES" =~ ^[0-9]+$ ]] || fail "--of3-recycles must be >= 0"
[[ "$OF3_CHUNK_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "--of3-chunk-size must be >= 1"

if (( WITH_INTERFACES )); then
  [[ -n "$CCD" && -f "$CCD" ]] || fail "--with-interfaces requires existing --ccd FILE"
fi
if [[ -n "$MONLIB" && ! -d "$MONLIB" ]]; then
  fail "--monlib directory not found: $MONLIB"
fi
if [[ -n "$TARGETS" && ! -f "$TARGETS" ]]; then
  fail "--targets file not found: $TARGETS"
fi
if [[ -n "$PREPARED_DIR" && ! -d "$PREPARED_DIR" ]]; then
  fail "--prepared-dir directory not found: $PREPARED_DIR"
fi

MODEL_LIST=()
append_model_unique() {
  local cand="$1" existing
  for existing in ${MODEL_LIST[@]+"${MODEL_LIST[@]}"}; do
    [[ "$existing" == "$cand" ]] && return 0
  done
  MODEL_LIST+=("$cand")
}
IFS=, read -r -a RAW_MODELS <<< "$MODELS"
for m in ${RAW_MODELS[@]+"${RAW_MODELS[@]}"}; do
  m=${m//[[:space:]]/}
  [[ -n "$m" ]] || continue
  case "$m" in
    all)
      for k in af3 boltz2 openfold3 bioir_boltz2 bioir_openfold3; do
        append_model_unique "$k"
      done
      ;;
    af3|boltz2|openfold3|bioir_boltz2|bioir_openfold3) append_model_unique "$m" ;;
    *) fail "unknown model '$m' in --models (expected subset of af3,boltz2,openfold3,bioir_boltz2,bioir_openfold3, or 'all')" ;;
  esac
done
(( ${#MODEL_LIST[@]} > 0 )) || fail "--models must name at least one model"
MODELS_RESOLVED=$(IFS=,; echo "${MODEL_LIST[*]}")

SEED_LIST=()
IFS=, read -r -a RAW_SEEDS <<< "$SEEDS"
for s in ${RAW_SEEDS[@]+"${RAW_SEEDS[@]}"}; do
  s=${s//[[:space:]]/}
  [[ -n "$s" ]] || continue
  [[ "$s" =~ ^[0-9]+$ ]] || fail "invalid seed '$s' in --seeds"
  SEED_LIST+=("$s")
done
(( ${#SEED_LIST[@]} > 0 )) || fail "--seeds must name at least one integer seed"

has_model() {
  local want="$1" item
  for item in "${MODEL_LIST[@]}"; do
    [[ "$item" == "$want" ]] && return 0
  done
  return 1
}

# Python interpreter resolution.
if [[ -z "${SF_PY:-}" ]]; then
  if [[ -x "$REPO/.venv/bin/python" ]]; then
    SF_PY="$REPO/.venv/bin/python"
  else
    SF_PY=$(command -v python3 || true)
  fi
fi
[[ -n "${SF_PY:-}" ]] || fail "python3 / SF_PY not found"

AF3_REPO="${AF3_REPO:-}"
AF3_PY="${AF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3/bin/python}"
AF3_MODEL_DIR="${AF3_MODEL_DIR:-/mnt/fuse4_data/tae/alphafold3-weights}"

B2_REPO="${B2_REPO:-}"
B2_PY="${B2_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/boltz2-sm120/bin/python}"
B2_WEIGHTS_DIR="${B2_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/boltz2}"

OF3_REPO="${OF3_REPO:-}"
OF3_PY="${OF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/openfold3-p2-0.4.3/bin/python}"
OF3_WEIGHTS_DIR="${OF3_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/openfold3}"

BIOIR_REPO="${BIOIR_REPO:-}"
BIOIR_PY="${BIOIR_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python}"
BOLTZ_CCD_PATH="${BOLTZ_CCD_PATH:-/mnt/fuse4_data/tae/bioir-two-models-20261005-v011/assets/ccd.pkl}"

if [[ -z "${SCORE_PY:-}" ]]; then
  if [[ -x "/mnt/fuse4_data/tae/venvs/boltz-cp-scoring/bin/python" ]]; then
    SCORE_PY="/mnt/fuse4_data/tae/venvs/boltz-cp-scoring/bin/python"
  else
    SCORE_PY="$SF_PY"
  fi
fi

# Choose a Python interpreter capable of running gemmi for CIF cropping / scoring.
resolve_crop_py() {
  local cand
  for cand in "$SF_PY" "$SCORE_PY" "$AF3_PY"; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c "import gemmi" >/dev/null 2>&1; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  printf '%s\n' "$SCORE_PY"
}

run_prep_plan() {
  local helper_py="$SF_PY"
  local crop_py
  if (( DRY_RUN )); then
    crop_py="$SCORE_PY"
  else
    crop_py=$(resolve_crop_py)
  fi
  BASELINE_REPO="$REPO" \
  BASELINE_OUT="$OUT" \
  BASELINE_TARGETS="$TARGETS" \
  BASELINE_PREPARED_DIR="$PREPARED_DIR" \
  BASELINE_CASES="$CASES" \
  BASELINE_CROPS="$CROPS" \
  BASELINE_MODELS="$MODELS_RESOLVED" \
  BASELINE_SEEDS="$SEEDS" \
  BASELINE_CONVERT_PY="$SF_PY" \
  BASELINE_CROP_PY="$crop_py" \
  BASELINE_DRY_RUN="$DRY_RUN" \
  "$helper_py" - <<'PY'
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

repo = Path(os.environ["BASELINE_REPO"])
out = Path(os.environ["BASELINE_OUT"])
targets_env = os.environ["BASELINE_TARGETS"].strip()
prepared_env = os.environ["BASELINE_PREPARED_DIR"].strip()
cases_env = os.environ["BASELINE_CASES"].strip()
crops_env = os.environ["BASELINE_CROPS"].strip()
models = [m.strip() for m in os.environ["BASELINE_MODELS"].split(",") if m.strip()]
seeds = [int(s.strip()) for s in os.environ["BASELINE_SEEDS"].split(",") if s.strip()]
convert_py = os.environ["BASELINE_CONVERT_PY"]
crop_py = os.environ["BASELINE_CROP_PY"]
dry_run = os.environ["BASELINE_DRY_RUN"] == "1"


def find_case_fold_input(case_dir: Path) -> Path:
    candidate = case_dir / "fold_input.json"
    if candidate.is_file():
        return candidate
    skip = {"af3_input.json", "manifest.json", "source_meta.json"}
    jsons = sorted(p for p in case_dir.glob("*.json") if p.name not in skip and not p.name.startswith("."))
    if len(jsons) == 1:
        return jsons[0]
    raise FileNotFoundError(f"Expected fold_input.json (or 1 JSON) in {case_dir}, found {jsons}")


def find_whole_cif(case_dir: Path) -> Path:
    for meta_name in ("source_meta.json", "manifest.json"):
        meta_path = case_dir / meta_name
        if meta_path.is_file():
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            cif_rel = doc.get("cif_file")
            if cif_rel:
                p = Path(cif_rel) if Path(cif_rel).is_absolute() else case_dir / cif_rel
                if p.is_file():
                    return p
    hits = sorted(case_dir.glob("*-assembly1.cif")) + sorted((case_dir / "raw").glob("*-assembly1.cif"))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return hits[0]
    raise FileNotFoundError(f"No *-assembly1.cif reference found in {case_dir}")


def find_crop_source_cif(prep_root: Path, case_dir: Path) -> Path:
    manifest_path = case_dir / "manifest.json"
    pdb_hint = None
    if manifest_path.is_file():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        pdb_hint = (doc.get("pdb_id") or doc.get("source") or "").strip().lower()
    if pdb_hint:
        for pat in (
            f"source/*/{pdb_hint}-assembly1.cif",
            f"source/{pdb_hint}/{pdb_hint}-assembly1.cif",
            f"source/*/raw/{pdb_hint}-assembly1.cif",
            f"{pdb_hint}-assembly1.cif",
        ):
            hits = sorted(prep_root.glob(pat))
            if hits:
                return hits[0]
    hits = (
        sorted(prep_root.glob("source/*/*-assembly1.cif"))
        + sorted(prep_root.glob("source/*/raw/*-assembly1.cif"))
        + sorted(prep_root.glob("*-assembly1.cif"))
    )
    unique_hits = list(dict.fromkeys(p.resolve() for p in hits))
    if len(unique_hits) == 1:
        return unique_hits[0]
    if not unique_hits:
        raise FileNotFoundError(f"No source *-assembly1.cif found under {prep_root} for crop {case_dir.name}")
    raise ValueError(f"Multiple source assembly CIFs under {prep_root}: {unique_hits}; cannot pick for {case_dir.name}")


def discover_prepared_entries() -> list[dict]:
    prep_root = Path(prepared_env)
    entries: list[dict] = []
    if crops_env:
        raw_crops = [c.strip().lstrip("nN") for c in crops_env.split(",") if c.strip()]
        if not raw_crops:
            raise ValueError("--crops must specify at least one integer token length")
        for c in raw_crops:
            if not re.fullmatch(r"[1-9][0-9]*", c):
                raise ValueError(f"Invalid crop length {c!r} in --crops")
            case_dir = prep_root / f"n{c}"
            if not case_dir.is_dir():
                raise FileNotFoundError(f"Prepared crop directory missing: {case_dir}")
            fold_input = find_case_fold_input(case_dir)
            src_cif = find_crop_source_cif(prep_root, case_dir)
            entries.append(
                {
                    "id": f"n{c}",
                    "fold_input": str(fold_input.resolve()),
                    "reference": str((out / "refs" / f"n{c}.cif").resolve()),
                    "crop_source_cif": str(src_cif.resolve()),
                    "prepared_case_dir": str(case_dir.resolve()),
                }
            )
        return entries

    case_names: list[str]
    if cases_env:
        case_names = [x.strip() for x in cases_env.split(",") if x.strip()]
    else:
        manifest = prep_root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Specify --cases or --crops, or provide {manifest}")
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if doc.get("case_names"):
            case_names = [str(x) for x in doc["case_names"]]
        elif doc.get("cases"):
            case_names = [str(c.get("dir") or c.get("id")) for c in doc["cases"]]
        elif doc.get("lengths"):
            return [
                {
                    "id": f"n{int(n)}",
                    "fold_input": str(find_case_fold_input(prep_root / f"n{int(n)}").resolve()),
                    "reference": str((out / "refs" / f"n{int(n)}.cif").resolve()),
                    "crop_source_cif": str(find_crop_source_cif(prep_root, prep_root / f"n{int(n)}").resolve()),
                    "prepared_case_dir": str((prep_root / f"n{int(n)}").resolve()),
                }
                for n in doc["lengths"]
            ]
        else:
            raise ValueError(f"{manifest} has no case_names, cases, or lengths")

    for name in case_names:
        case_dir = prep_root / name
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Prepared case directory missing: {case_dir}")
        fold_input = find_case_fold_input(case_dir)
        ref_cif = find_whole_cif(case_dir)
        entries.append(
            {
                "id": name,
                "fold_input": str(fold_input.resolve()),
                "reference": str(ref_cif.resolve()),
                "crop_source_cif": None,
                "prepared_case_dir": str(case_dir.resolve()),
            }
        )
    return entries


def load_tsv_entries(tsv_path: Path) -> list[dict]:
    entries: list[dict] = []
    base = tsv_path.parent
    for line_no, raw in enumerate(tsv_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cols = stripped.split()
        if len(cols) < 3:
            raise ValueError(f"{tsv_path}:{line_no}: expected 'id fold_input reference', got {raw!r}")
        tid, fold_raw, ref_raw = cols[0], cols[1], cols[2]
        fold_p = Path(fold_raw)
        if not fold_p.is_absolute():
            fold_p = (base / fold_p) if (base / fold_p).exists() else Path(fold_p).resolve()
        ref_p = Path(ref_raw)
        if not ref_p.is_absolute():
            ref_p = (base / ref_p) if (base / ref_p).exists() else Path(ref_p).resolve()
        if not fold_p.is_file():
            raise FileNotFoundError(f"{tsv_path}:{line_no}: missing fold_input {fold_p}")
        if not ref_p.is_file():
            raise FileNotFoundError(f"{tsv_path}:{line_no}: missing reference CIF {ref_p}")
        entries.append(
            {
                "id": tid,
                "fold_input": str(fold_p.resolve()),
                "reference": str(ref_p.resolve()),
                "crop_source_cif": None,
                "prepared_case_dir": None,
            }
        )
    if not entries:
        raise ValueError(f"No targets found in {tsv_path}")
    return entries


manifest_path = out / "prep_manifest.json"
if targets_env:
    entries = load_tsv_entries(Path(targets_env))
elif prepared_env:
    entries = discover_prepared_entries()
else:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}; pass --targets or --prepared-dir or run --stage prep first")
    print(manifest_path.read_text(encoding="utf-8"), end="")
    sys.exit(0)

# Resolve per-model input files and execute prep conversions if live.
resolved_targets: list[dict] = []
for item in entries:
    tid = item["id"]
    fold_input = Path(item["fold_input"])
    ref_cif = Path(item["reference"])
    crop_src = Path(item["crop_source_cif"]) if item["crop_source_cif"] else None
    case_dir = Path(item["prepared_case_dir"]) if item["prepared_case_dir"] else None

    if crop_src is not None:
        cmd = [
            crop_py,
            str(repo / "tools/official_baseline/score_baseline.py"),
            "--crop-reference",
            str(crop_src),
            "--fold-input",
            str(fold_input),
            "--out-cif",
            str(ref_cif),
        ]
        if dry_run:
            print(f"[DRY-RUN][prep] {shlex.join(cmd)}", file=sys.stderr)
        elif not (ref_cif.is_file() and ref_cif.stat().st_size > 0):
            subprocess.run(cmd, check=True)

    # AF3 input + optional pre-featurized per-seed examples.
    af3_fold_input = fold_input
    af3_examples: dict[str, str] = {}
    if case_dir is not None:
        if (case_dir / "af3_input.json").is_file():
            af3_fold_input = (case_dir / "af3_input.json").resolve()
        feat_dir = case_dir / "af3_features"
        if feat_dir.is_dir():
            for s in seeds:
                hits = sorted(feat_dir.glob(f"*_seed-{s}_example.pkl.zst"))
                if len(hits) == 1 and hits[0].is_file():
                    af3_examples[str(s)] = str(hits[0].resolve())

    # Boltz-2 YAML.
    b2_yaml: Path | None = None
    if "boltz2" in models or "bioir_boltz2" in models:
        existing_yamls = sorted((case_dir / "boltz2").glob("*.yaml")) if case_dir is not None and (case_dir / "boltz2").is_dir() else []
        if len(existing_yamls) == 1:
            b2_yaml = existing_yamls[0].resolve()
        else:
            b2_out_dir = out / "inputs" / tid / "boltz2"
            already = sorted(b2_out_dir.glob("*.yaml")) if b2_out_dir.is_dir() else []
            if len(already) == 1:
                b2_yaml = already[0].resolve()
            else:
                cmd = [
                    convert_py,
                    str(repo / "tools/port_accuracy/convert.py"),
                    "--pair",
                    "boltz2",
                    "--fold-input",
                    str(fold_input),
                    "--out-dir",
                    str(b2_out_dir),
                ]
                if dry_run:
                    print(f"[DRY-RUN][prep] {shlex.join(cmd)}", file=sys.stderr)
                    b2_yaml = (b2_out_dir / f"{tid.lower()}.yaml").resolve()
                else:
                    subprocess.run(cmd, check=True)
                    created = sorted(b2_out_dir.glob("*.yaml"))
                    if len(created) != 1:
                        raise RuntimeError(f"Expected 1 YAML in {b2_out_dir}, found {created}")
                    b2_yaml = created[0].resolve()

    # OpenFold3 query.json.
    of3_query: Path | None = None
    if "openfold3" in models or "bioir_openfold3" in models:
        if case_dir is not None and (case_dir / "openfold3" / "query.json").is_file():
            of3_query = (case_dir / "openfold3" / "query.json").resolve()
        else:
            of3_out_dir = out / "inputs" / tid / "openfold3"
            q_path = of3_out_dir / "query.json"
            if q_path.is_file():
                of3_query = q_path.resolve()
            else:
                cmd = [
                    convert_py,
                    str(repo / "tools/port_accuracy/convert.py"),
                    "--pair",
                    "openfold3",
                    "--fold-input",
                    str(fold_input),
                    "--out-dir",
                    str(of3_out_dir),
                ]
                if dry_run:
                    print(f"[DRY-RUN][prep] {shlex.join(cmd)}", file=sys.stderr)
                    of3_query = q_path.resolve()
                else:
                    subprocess.run(cmd, check=True)
                    if not q_path.is_file():
                        raise RuntimeError(f"Missing converted OpenFold3 query.json at {q_path}")
                    of3_query = q_path.resolve()

    resolved_targets.append(
        {
            "id": tid,
            "fold_input": str(fold_input.resolve()),
            "reference": str(ref_cif.resolve()),
            "af3_fold_input": str(af3_fold_input),
            "af3_examples": af3_examples,
            "boltz2_yaml": str(b2_yaml) if b2_yaml is not None else None,
            "openfold3_query": str(of3_query) if of3_query is not None else None,
        }
    )

payload = {
    "out": str(out),
    "models": models,
    "seeds": seeds,
    "targets": resolved_targets,
}

if not dry_run:
    out.mkdir(parents=True, exist_ok=True)
    tsv_lines = ["# id\tfold_input\treference"]
    for item in resolved_targets:
        tsv_lines.append(f"{item['id']}\t{item['fold_input']}\t{item['reference']}")
    tsv_path = out / "targets_resolved.tsv"
    tmp_tsv = out / f".targets_resolved.{os.getpid()}.tmp"
    tmp_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    tmp_tsv.replace(tsv_path)

    tmp_json = out / f".prep_manifest.{os.getpid()}.tmp"
    tmp_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(manifest_path)

print(json.dumps(payload))
PY
}

MANIFEST_JSON=$(run_prep_plan)

if [[ "$STAGE" == prep ]]; then
  echo "prep complete: $OUT/targets_resolved.tsv"
  exit 0
fi

FOLD_FAILURES=0

run_fold_stage() {
  if (( DRY_RUN == 0 )); then
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
      if [[ "${BASELINE_ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
        refuse "--stage fold requires running inside a Slurm job (or set BASELINE_ALLOW_LOCAL_GPU=1 for an approved local GPU)"
      fi
      if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
        refuse "BASELINE_ALLOW_LOCAL_GPU=1 set, but no CUDA GPU is visible"
      fi
    fi

    has_model af3 && { [[ -x "$AF3_PY" ]] || fail "missing executable AF3_PY: $AF3_PY"; }
    has_model boltz2 && { [[ -x "$B2_PY" ]] || fail "missing executable B2_PY: $B2_PY"; }
    has_model openfold3 && { [[ -x "$OF3_PY" ]] || fail "missing executable OF3_PY: $OF3_PY"; }
    ( has_model bioir_boltz2 || has_model bioir_openfold3 ) && { [[ -x "$BIOIR_PY" ]] || fail "missing executable BIOIR_PY: $BIOIR_PY"; }

    mkdir -p "$OUT/cache/xdg" "$OUT/cache/cuda" "$OUT/cache/triton" \
             "$OUT/cache/jax" "$OUT/cache/torch" "$OUT/cache/openfold3" "$OUT/cache/tmp"
    export XDG_CACHE_HOME="$OUT/cache/xdg"
    export CUDA_CACHE_PATH="$OUT/cache/cuda"
    export TRITON_CACHE_DIR="$OUT/cache/triton"
    export JAX_COMPILATION_CACHE_DIR="$OUT/cache/jax"
    export TORCH_HOME="$OUT/cache/torch"
    export OPENFOLD_CACHE="$OUT/cache/openfold3"
    if (( ${#OUT} + 10 <= 48 )); then
      export TMPDIR="$OUT/cache/tmp"
    else
      export TMPDIR="/tmp/rf-ob-$(id -u)"
      mkdir -p "$TMPDIR"
    fi
    export HF_HUB_OFFLINE=1
    export PYTHONDONTWRITEBYTECODE=1
  fi

  local rows_text
  rows_text=$(BASELINE_MANIFEST="$MANIFEST_JSON" "$SF_PY" - <<'PY'
import json
import os

doc = json.loads(os.environ["BASELINE_MANIFEST"])
for item in doc["targets"]:
    ex = item.get("af3_examples") or {}
    ex_pairs = ",".join(f"{k}={v}" for k, v in ex.items())
    fields = [
        item["id"],
        item["af3_fold_input"],
        item.get("boltz2_yaml") or "",
        item.get("openfold3_query") or "",
        ex_pairs,
    ]
    if any("|" in f for f in fields):
        raise ValueError(f"target row field contains '|': {fields!r}")
    print("|".join(fields))
PY
)

  local OOM_KEYS=()
  local OOM_TARGETS=()

  oom_target_for() {
    local want="$1" idx=0
    while (( idx < ${#OOM_KEYS[@]} )); do
      if [[ "${OOM_KEYS[$idx]}" == "$want" ]]; then
        printf '%s\n' "${OOM_TARGETS[$idx]}"
        return 0
      fi
      idx=$((idx + 1))
    done
    return 1
  }

  record_oom_target() {
    local key="$1" tgt="$2" idx=0
    while (( idx < ${#OOM_KEYS[@]} )); do
      if [[ "${OOM_KEYS[$idx]}" == "$key" ]]; then
        return 0
      fi
      idx=$((idx + 1))
    done
    OOM_KEYS+=("$key")
    OOM_TARGETS+=("$tgt")
  }

  write_skipped_after_oom() {
    local m="$1" t="$2" s="$3" oom_t="$4" out_d="$5" in_f="$6"
    "$SF_PY" - "$REPO" "$m" "$t" "$s" "$oom_t" "$out_d" "$in_f" \
      "$AF3_PRECISION" "$B2_PRECISION" "$OF3_PRECISION" "$ALLOCATOR" \
      "$AF3_MODEL_DIR" "$B2_WEIGHTS_DIR" "$OF3_WEIGHTS_DIR" \
      "$SAMPLES" "$STEPS" "$AF3_RECYCLES" "$B2_RECYCLES" "$OF3_RECYCLES" "$WARMUP" "$REPEATS" "$BIOIR_PRECISION" <<'PY'
import sys
from pathlib import Path

repo = Path(sys.argv[1])
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

from tools.official_baseline._common import (
    OFFICIAL_SOURCES,
    file_sha256,
    refuse_existing_dir,
    timing_summary,
    unified_memory_block,
    unified_record,
    unified_status,
    write_json_atomic,
)

model = sys.argv[2]
target = sys.argv[3]
seed = int(sys.argv[4])
oom_target = sys.argv[5]
out_dir = Path(sys.argv[6])
in_file = Path(sys.argv[7])
af3_prec, b2_prec, of3_prec, allocator_arg = sys.argv[8], sys.argv[9], sys.argv[10], sys.argv[11]
af3_w, b2_w, of3_w = sys.argv[12], sys.argv[13], sys.argv[14]
samples, steps = int(sys.argv[15]), int(sys.argv[16])
af3_r, b2_r, of3_r = int(sys.argv[17]), int(sys.argv[18]), int(sys.argv[19])
warmup, repeats = bool(int(sys.argv[20])), int(sys.argv[21])
bioir_prec = sys.argv[22]

src = OFFICIAL_SOURCES[model]
if model == "af3":
    precision = af3_prec
    allocator = "xla default"
    mem_counter = "xla.peak_bytes_in_use"
    mem_region = "compiled_forward"
    weights_path = af3_w
    recycles = af3_r
elif model == "boltz2":
    precision = b2_prec
    allocator = "pytorch default" if allocator_arg == "default" else "expandable_segments:True"
    mem_counter = "torch.cuda.max_memory_allocated"
    mem_region = "predict_step"
    weights_path = b2_w
    recycles = b2_r
elif model == "bioir_boltz2":
    precision = bioir_prec
    allocator = "pytorch default" if allocator_arg == "default" else "expandable_segments:True"
    mem_counter = "PyTorch max_memory_allocated / max_memory_reserved"
    mem_region = "FoldingEngine.execute isolated forward"
    weights_path = b2_w
    recycles = b2_r
elif model == "bioir_openfold3":
    precision = bioir_prec
    allocator = "pytorch default" if allocator_arg == "default" else "expandable_segments:True"
    mem_counter = "PyTorch max_memory_allocated / max_memory_reserved"
    mem_region = "FoldingEngine.execute isolated forward"
    weights_path = of3_w
    recycles = of3_r
else:
    precision = of3_prec
    allocator = "pytorch default" if allocator_arg == "default" else "expandable_segments:True"
    mem_counter = "torch.cuda.max_memory_allocated"
    mem_region = "run"
    weights_path = of3_w
    recycles = of3_r

refuse_existing_dir(out_dir)
rec = unified_record(
    program=src["program"],
    model=model,
    target=target,
    seed=seed,
    status="skipped_after_oom",
    failure_class="skipped_after_oom",
    first_error_line=f"skipped after GPU OOM at {oom_target}",
    precision=precision,
    allocator=allocator,
    memory_counter=mem_counter,
    memory_region=mem_region,
    gpu={"available": False},
    workload={
        "recycles": recycles,
        "trunk_passes": recycles + 1,
        "samples": samples,
        "steps": steps,
        "warmup": warmup,
        "repeats": repeats,
    },
    tokens=None,
    padded_tokens=None,
    atoms=None,
    input_sha256=file_sha256(in_file) if in_file.is_file() else None,
    weights_path=weights_path,
    weights_sha256=None,
    repo_root=str(repo),
    official_repo={"path": str(repo / src["path"]), "expected_commit": src["commit"]},
    timing_s=timing_summary([], warmup=warmup),
    memory_gib=unified_memory_block(),
    coords_finite=None,
    structures=[],
    ranking_csv=None,
)
write_json_atomic(out_dir / "record.json", rec)
write_json_atomic(out_dir / "status.json", unified_status(rec))
PY
  }

  local tid af3_input b2_yaml of3_query ex_pairs seed model seed_dir oom_prev
  while IFS='|' read -r tid af3_input b2_yaml of3_query ex_pairs; do
    [[ -n "$tid" ]] || continue
    for model in "${MODEL_LIST[@]}"; do
      for seed in "${SEED_LIST[@]}"; do
        seed_dir="$OUT/$model/$tid/seed-$seed"

        if (( DRY_RUN == 0 )) && ( [[ -e "$seed_dir" ]] || [[ -L "$seed_dir" ]] ); then
          if "$SF_PY" - "$seed_dir" <<'PY'
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
rec_p = d / "record.json"
if not rec_p.is_file():
    sys.exit(1)
rec = json.loads(rec_p.read_text(encoding="utf-8"))
if rec.get("status") != "fit":
    sys.exit(1)
csvs = list((d / "structures").glob("*/*_ranking_scores.csv"))
if not csvs or csvs[0].stat().st_size == 0:
    sys.exit(1)
sys.exit(0)
PY
          then
            echo "SKIP (verified fit): $model/$tid/seed-$seed"
            continue
          else
            refuse "pre-existing non-fit output directory: $seed_dir (remove or move it explicitly before rerunning)"
          fi
        fi

        if (( STOP_AFTER_OOM )) && (( DRY_RUN == 0 )); then
          if oom_prev=$(oom_target_for "${model}:${seed}"); then
            local src_in="$af3_input"
            [[ "$model" == boltz2 || "$model" == bioir_boltz2 ]] && src_in="$b2_yaml"
            [[ "$model" == openfold3 || "$model" == bioir_openfold3 ]] && src_in="$of3_query"
            write_skipped_after_oom "$model" "$tid" "$seed" "$oom_prev" "$seed_dir" "$src_in"
            echo "SKIP (after OOM at $oom_prev): $model/$tid/seed-$seed"
            continue
          fi
        fi

        local cmd=()
        case "$model" in
          af3)
            cmd=(
              "$AF3_PY" "$REPO/tools/official_baseline/af3.py"
              --fold-input "$af3_input"
              --model-dir "$AF3_MODEL_DIR"
              --out-dir "$seed_dir"
              --target "$tid"
              --seed "$seed"
              --precision "$AF3_PRECISION"
              --recycles "$AF3_RECYCLES"
              --samples "$SAMPLES"
              --steps "$STEPS"
              --warmup "$WARMUP"
              --repeats "$REPEATS"
              --flash-attention "$AF3_FLASH_ATTENTION"
              --memory "$AF3_MEMORY"
            )
            [[ -z "$AF3_REPO" ]] || cmd+=(--af3-repo "$AF3_REPO")
            local pkl="" kv
            IFS=, read -r -a _ex_arr <<< "$ex_pairs"
            for kv in ${_ex_arr[@]+"${_ex_arr[@]}"}; do
              [[ "${kv%%=*}" == "$seed" ]] && pkl="${kv#*=}"
            done
            [[ -z "$pkl" ]] || cmd+=(--example-pklzst "$pkl")
            ;;
          boltz2)
            cmd=(
              "$B2_PY" "$REPO/tools/official_baseline/boltz2.py"
              --input-yaml "$b2_yaml"
              --weights-dir "$B2_WEIGHTS_DIR"
              --out-dir "$seed_dir"
              --target "$tid"
              --seed "$seed"
              --precision "$B2_PRECISION"
              --recycles "$B2_RECYCLES"
              --samples "$SAMPLES"
              --steps "$STEPS"
              --warmup "$WARMUP"
              --repeats "$REPEATS"
              --allocator "$ALLOCATOR"
            )
            [[ -z "$B2_REPO" ]] || cmd+=(--boltz-repo "$B2_REPO")
            ;;
          openfold3)
            cmd=(
              "$OF3_PY" "$REPO/tools/official_baseline/openfold3.py"
              --query-json "$of3_query"
              --weights-dir "$OF3_WEIGHTS_DIR"
              --out-dir "$seed_dir"
              --target "$tid"
              --seed "$seed"
              --precision "$OF3_PRECISION"
              --recycles "$OF3_RECYCLES"
              --samples "$SAMPLES"
              --steps "$STEPS"
              --chunk-size "$OF3_CHUNK_SIZE"
              --deepspeed "$OF3_DEEPSPEED"
              --warmup "$WARMUP"
              --repeats "$REPEATS"
              --allocator "$ALLOCATOR"
            )
            [[ -z "$OF3_REPO" ]] || cmd+=(--of3-repo "$OF3_REPO")
            ;;
          bioir_boltz2)
            cmd=(
              "$BIOIR_PY" "$REPO/tools/official_baseline/bioir.py"
              --model boltz2
              --input-yaml "$b2_yaml"
              --weights-dir "$B2_WEIGHTS_DIR"
              --ccd-path "$BOLTZ_CCD_PATH"
              --out-dir "$seed_dir"
              --target "$tid"
              --seed "$seed"
              --precision "$BIOIR_PRECISION"
              --recycles "$B2_RECYCLES"
              --samples "$SAMPLES"
              --steps "$STEPS"
              --cuda-graph "$BIOIR_CUDA_GRAPH"
              --frame-reuse "$BIOIR_FRAME_REUSE"
              --compact-confidence "$BIOIR_COMPACT_CONFIDENCE"
              --warmup "$WARMUP"
              --repeats "$REPEATS"
              --allocator "$ALLOCATOR"
            )
            [[ -z "$BIOIR_REPO" ]] || cmd+=(--bioir-repo "$BIOIR_REPO")
            ;;
          bioir_openfold3)
            cmd=(
              "$BIOIR_PY" "$REPO/tools/official_baseline/bioir.py"
              --model openfold3
              --query-json "$of3_query"
              --weights-dir "$OF3_WEIGHTS_DIR"
              --out-dir "$seed_dir"
              --target "$tid"
              --seed "$seed"
              --precision "$BIOIR_PRECISION"
              --recycles "$OF3_RECYCLES"
              --samples "$SAMPLES"
              --steps "$STEPS"
              --cuda-graph "$BIOIR_CUDA_GRAPH"
              --frame-reuse "$BIOIR_FRAME_REUSE"
              --compact-confidence "$BIOIR_COMPACT_CONFIDENCE"
              --warmup "$WARMUP"
              --repeats "$REPEATS"
              --allocator "$ALLOCATOR"
            )
            [[ -z "$BIOIR_REPO" ]] || cmd+=(--bioir-repo "$BIOIR_REPO")
            ;;
        esac
        (( ALLOW_UNPINNED )) && cmd+=(--allow-unpinned)

        if (( DRY_RUN )); then
          printf '[DRY-RUN][fold] %q' "${cmd[0]}"
          printf ' %q' "${cmd[@]:1}"
          printf '\n'
          continue
        fi

        echo "=== Fold $model/$tid/seed-$seed ==="
        local rc=0
        set +e
        "${cmd[@]}"
        rc=$?
        set -e
        if (( rc != 0 )); then
          FOLD_FAILURES=$((FOLD_FAILURES + 1))
          echo "WARNING: $model/$tid/seed-$seed exited $rc (preserving status/record for summary)" >&2
          if (( STOP_AFTER_OOM )); then
            local is_oom=0
            if (( rc == 3 )); then
              is_oom=1
            elif [[ -f "$seed_dir/status.json" ]] && "$SF_PY" - "$seed_dir/status.json" <<'PY'
import json, sys
from pathlib import Path
sys.exit(0 if json.loads(Path(sys.argv[1]).read_text()).get("status") == "oom" else 1)
PY
            then
              is_oom=1
            fi
            if (( is_oom )); then
              record_oom_target "${model}:${seed}" "$tid"
              echo "NOTE: recorded GPU OOM for $model seed-$seed at $tid; larger targets will be marked skipped_after_oom"
            fi
          fi
        fi
      done
    done
  done <<< "$rows_text"
}

run_score_stage() {
  local summary_out="${SUMMARY_DIR:-$OUT/summary}"
  local score_cmd=(
    "$SCORE_PY" "$REPO/tools/official_baseline/score_baseline.py"
    --baseline-root "$OUT"
    --targets "$OUT/targets_resolved.tsv"
    --models "$MODELS_RESOLVED"
    --seeds "$SEEDS"
    --out-dir "$summary_out"
  )
  [[ -z "$USALIGN_ARG" ]] || score_cmd+=(--usalign "$USALIGN_ARG")
  [[ -z "$MONLIB" ]] || score_cmd+=(--monlib "$MONLIB")
  if (( WITH_INTERFACES )); then
    score_cmd+=(--with-interfaces --ccd "$CCD")
  fi
  (( ALL_SAMPLES )) && score_cmd+=(--all-samples)
  (( ALLOW_PARTIAL )) && score_cmd+=(--allow-partial)
  [[ -z "$MARKDOWN_OUT" ]] || score_cmd+=(--markdown-out "$MARKDOWN_OUT")
  [[ -z "$MARKDOWN_TITLE" ]] || score_cmd+=(--markdown-title "$MARKDOWN_TITLE")
  [[ -z "$DATASET_NOTE" ]] || score_cmd+=(--dataset-note "$DATASET_NOTE")
  (( OVERWRITE_MARKDOWN )) && score_cmd+=(--overwrite-markdown)

  if (( DRY_RUN )); then
    printf '[DRY-RUN][score] %q' "${score_cmd[0]}"
    printf ' %q' "${score_cmd[@]:1}"
    printf '\n'
    return 0
  fi

  [[ -x "$SCORE_PY" ]] || fail "missing executable SCORE_PY: $SCORE_PY"
  "${score_cmd[@]}"
}

SCORE_RC=0
if [[ "$STAGE" == fold || "$STAGE" == all ]]; then
  run_fold_stage
fi

if [[ "$STAGE" == score || "$STAGE" == all ]]; then
  set +e
  run_score_stage
  SCORE_RC=$?
  set -e
fi

if (( DRY_RUN )); then
  exit 0
fi

if (( FOLD_FAILURES > 0 && ALLOW_PARTIAL == 0 )); then
  echo "ERROR: $FOLD_FAILURES fold cell(s) failed/OOMed (rerun with --allow-partial to ignore partial cells)" >&2
  exit 1
fi

exit "$SCORE_RC"
