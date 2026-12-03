# Kernel and offload copy benchmarks

Measure and verify Triton and SM90 CuTe triangle-attention kernels, low-bit attention quantization probes, and host-device pair-grid transfers inside approved Slurm GPU jobs. Do not treat single-kernel microbenchmarks as whole-model speedups.

## Install

Build the environment as described in [../../README.md](../../README.md#install). Inside a Slurm job on `fuse`, source [../cluster/gpu_env.sh](../cluster/gpu_env.sh) so `TRITON_CACHE_DIR` points off `/home` and the card guard enforces the requested PCI bus.

## Benchmark

Run every CUDA benchmark inside an approved Slurm job on the matching card role (`fuse1` `h100` Gen5 for SM90 CuTe and HBM/PCIe timing; `fuse3` `pro6000` or `fuse1` `rtx4090` where targeted). Validate arguments without a GPU first using `--dry-run`.

### Triangle-attention kernel and operation benchmark

[triattn_bench.py](triattn_bench.py) compares Triton triangle-attention schedules (`ours`, `ours-copy`, tile variants, `sm90`, `sm90-fab1-n8-pv`) against external comparators (`cueq`, `k10`, `claude-kit`) alone and inside the full triangle-attention operation:

```bash
uv run python benchmarks/kernels/triattn_bench.py --step steady --env ours --out runs/triattn_steady.csv --dry-run
```

Available `--step` workflows are `check`, `smoke`, `order`, `order-long`, `order-short`, `tiles`, `rows`, `rows-smoke`, `steady`, and `real` (`--real-target L1`, `9RVY`, or `9GK2`).

### Mixed-precision INT8 and FP8 SM90 benchmark

[triattn_int8_bench.py](triattn_int8_bench.py) verifies and pairs INT8 IGMMA and FP8 E4M3 QGMMA attention variants against the kept BF16 SM90 baseline:

```bash
uv run python benchmarks/kernels/triattn_int8_bench.py verify --out runs/int8_verify.json
uv run python benchmarks/kernels/triattn_int8_bench.py real --out runs/int8_real.json
uv run python benchmarks/kernels/triattn_int8_bench.py all --out runs/int8_all.json
```

Use subcommand `ncu-call` with `--ncu-kernel`, `--ncu-target`, and `--ncu-node` when profiling under Nsight Compute (`benchmarks/cluster/cuda_tool.sh ncu`).

### Accuracy probes and SM90 CuTe diagnostics

- [cute_sm90_probe.py](cute_sm90_probe.py): inspect CuTe DSL toolchain, compile flags, shared-memory races, SASS output, and `sm_90a` attention replicas (`compile-one`, `replica-case`, `attention-case`, `run-one`, `compile`, `run`, `cache-verdict`, `env-check`, `race-summary`, `sass`, `cache`).
- [triattn_sm90_emulate.py](triattn_sm90_emulate.py): emulate Hopper vs production Triton attention arithmetic bit-for-bit on seeded cases (can run on CPU).
- [triattn_fp16pv_probe.py](triattn_fp16pv_probe.py): Level-2 accuracy screen on real AF3 cells for FP16-accumulated PV, HADD2 row-sums, and 1-byte bias encodings.
- [triattn_bigleap_probe.py](triattn_bigleap_probe.py): Level-2 accuracy screen for `u8_max` bias, `u8 P x s8 V`, and fast `exp2` approximations across real AF3 cells.

### Host-device band copy timing

[offload_copy_bench.py](offload_copy_bench.py) times pageable vs pinned whole-grid and row/column band transfers (alone and overlapped with spin kernels) using shared CUDA events from [cuda_timing.py](cuda_timing.py):

```bash
uv run python benchmarks/kernels/offload_copy_bench.py --tokens 2048 4096 --rounds 5 --out runs/offload_copy.csv
```

## Test

Run kernel accuracy, shared-memory, and SM90 emulation tests locally or inside a GPU Slurm job:

```bash
uv run pytest tests/core/kernels/
```
