# Benchmark figures

Render `figures4papers`-styled PNG (300 dpi) and header-free PDF figures from committed or audited JSON data files. Do not commit generated scratch plots into `src/` or link repository scripts to external vault paths.

## Install

Build the environment as described in [../../README.md](../../README.md#install). Set `MPLCONFIGDIR` to a writable scratch directory before invoking matplotlib scripts when the default home directory is read-only.

## How to run

Every plotting script reads audited JSON inputs from `--data-root` (or explicit JSON flags) and writes figures to `--out-dir`:

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_concept_evidence.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_gate58_motivation.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_motivation.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_split_mantissa.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_split_mantissa_section12.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_empirical_study.py --data-root DATA_DIR --out-dir OUT_DIR
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_resfold_results.py --data-root DATA_DIR --out-dir OUT_DIR
```

To render the 14 standalone motivation figures (`fig-mot-*`) use [plot_motivation.py](plot_motivation.py), to render the four standalone empirical-study figures (`fig-empirical-*`) use [plot_empirical_study.py](plot_empirical_study.py), to render the three Gate 76 AF3 biology 4-bit anatomy and causal figures (`fig-empirical-gate76-*`) from [gate76_biology_probe_35945.json](../result-data/gate76_biology_probe_35945.json) use [plot_gate76_biology_4bit.py](plot_gate76_biology_4bit.py), and to render the 17 standalone ResFold evaluation figures (`fig-resfold-*`) use [plot_resfold_results.py](plot_resfold_results.py).

To render multi-length benchmark speed, peak memory, and E2E accuracy figures from [resfold_benchmark.py](../run/resfold_benchmark.py) (with optional [official_baseline](../accuracy/README.md) overlay) using [plot_resfold_benchmark.py](plot_resfold_benchmark.py):

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_resfold_benchmark.py --summary OUT_DIR/summary/benchmark_summary.json --official-summary BASELINE_DIR/summary/baseline_summary.json --out-dir OUT_DIR/figures
```

To render the four standalone Host-GPU communication figures (`fig-comm-trunk-{breakdown,bandwidth}`, `fig-comm-diff-{breakdown,bandwidth}`) from [resfold_comm_bench.py](../kernels/resfold_comm_bench.py) using [plot_comm_profile.py](plot_comm_profile.py):

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_comm_profile.py --data COMM.json --out-dir OUT_DIR
```

To render the five audited official baseline figures (`ceilings`, `memory`, `time`, `accuracy`, `pareto`) across the nine real assemblies on RTX PRO 6000 using [plot_official_baselines.py](plot_official_baselines.py):

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_official_baselines.py --data benchmarks/result-data/official_baselines_pro6000.json --out-dir OUT_DIR
```

To render the 11 unified ResFold RTX PRO 6000 phase, E2E, PCIe, and forest accuracy figures (`memory-{trunk,diffusion}`, `time-{trunk,diffusion}`, `e2e-{memory,time}`, `pcie-{trunk,diffusion}`, `accuracy-internal-{af3,boltz2}`, `accuracy-external`) from committed [resfold_pro6000.json](../result-data/resfold_pro6000.json), [official_baselines_pro6000.json](../result-data/official_baselines_pro6000.json), and [external_references_batcha.json](../result-data/external_references_batcha.json) using [plot_resfold_pro6000.py](plot_resfold_pro6000.py):

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_resfold_pro6000.py --data benchmarks/result-data/resfold_pro6000.json --official-data benchmarks/result-data/official_baselines_pro6000.json --external-refs benchmarks/result-data/external_references_batcha.json --out-dir OUT_DIR
```

To plot 2D pair-table and diffusion outlier maps with [plot_pair_zl_outlier.py](plot_pair_zl_outlier.py), pass explicit JSON inputs and `--option-a` or `--option-b`:

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run python benchmarks/figures/plot_pair_zl_outlier.py --outlier-json OUTLIER.json --surfaces-json SURFACES.json --target L1 --option-b --out-dir OUT_DIR
```

Shared plotting rules and output path helpers live in [figstyle.py](figstyle.py) and [figure_folders.py](figure_folders.py). Follow [../../AGENTS.md](../../AGENTS.md#writing-and-figures) and the `paper-figures` skill rules whenever adding or restyling figures.

## Test

Run the repository figure and style tests after any edit to [figstyle.py](figstyle.py) or the `plot_*.py` scripts:

```bash
uv run pytest tests/accuracy/
```
