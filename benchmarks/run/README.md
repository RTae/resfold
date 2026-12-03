# Model runners and E2E verification

Run multi-length ResFold end-to-end checks (`resfold e2e`), measure single model runs (`resfold run`), invoke per-model drivers directly, write structured run records, and capture trace or sparsity diagnostics. Run commands from the repository root, and run GPU compute inside approved Slurm jobs.

## Install

Build the environment as described in [../../README.md](../../README.md#install) and set the checkpoint variables when folding real inputs:

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [../cluster/gpu_env.sh](../cluster/gpu_env.sh) sets these weight variables, `TRITON_CACHE_DIR`, and `PY`, and sources the PCIe card guard. Hardware rows and data paths live in [../cluster/README.md](../cluster/README.md).

## How to run

### Verify ResFold end-to-end (`resfold e2e`)

`resfold e2e` ([resfold_e2e.py](resfold_e2e.py)) is the functional verification harness for AF3, Boltz-2, and OpenFold3. By default it tests three sequence lengths (`2048,4096,8192`) in a single pass per arm (`--recycles 0`, `--steps 3`, `--samples 1`) and verifies finite coordinates, packed diffusion cache telemetry parity, and coordinate drift relative to `control_bf16`. It returns exit status `0` only when every requested length and arm passes.

1. Run a local CPU smoke verification across multiple small token counts:

   ```bash
   uv run resfold e2e --model af3 --synthetic --tokens 16,24 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run real multi-length AF3 verification inside an approved GPU Slurm job using `--input-template`:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --input-template /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst --tokens 2048,4096,8192 --recycles 0 --steps 3 --samples 1 --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Submit the full-family (`af3`, `boltz2`, `openfold3`) verification job [../cluster/resfold_e2e_job.sh](../cluster/resfold_e2e_job.sh) on `fuse3` (`pro6000`) or `fuse1` (`h100`) after checking queues with `squeue -a` and receiving owner approval.

Supported arms are `control_bf16`, `resfold_mxfp8_int4`, `resfold_mxfp8_u2max3d`, `resfold_mxfp8_res`, `resfold_mxfp8_tiered`, and `resfold_int4_tiered`. For Boltz-2 and OpenFold3 `control_bf16`, the driver uses `mode="recompute"` (plus host pair offload) to avoid full float32 diffusion-logit allocation at 8192 tokens, while keeping `mode="store"` with packed caches for `resfold_*` arms.

### Measure a single configuration (`resfold run`)

Use `resfold run` ([streamfold_run.py](streamfold_run.py)) to run one AF3 or Boltz-2 configuration and write `record.json`, `status.json`, and `run.log`:

```bash
uv run resfold run --model af3 --mode recompute --offload pair:trunk+diffusion+confidence --input BATCH.pkl.zst --samples 1 --passes 1 --steps 20 --warmup 1 --repeats 1 --out runs/test_single
```

On Slurm, wrap the call with [../run_job.sh](../run_job.sh) and export `SF_REPO=/home/tae/resfold` plus `--open-mode=append`.

### Run per-model drivers directly

- AF3 benchmark driver: [official_model.py](official_model.py) (`--batch`, `--mode`, `--offload`, `--diffusion-cache`, `--status-json`, `--memory-history`).
- AF3 standard fold writer: [fold_target.py](fold_target.py) and probe wrapper [record_fold.py](record_fold.py).
- Boltz-2 benchmark driver: [boltz2_model.py](boltz2_model.py) (uses JSON manifest [../../tools/parity/boltz2/assets_fuse_boltz2.json](../../tools/parity/boltz2/assets_fuse_boltz2.json)).
- OpenFold3 benchmark driver: [openfold3_model.py](openfold3_model.py) (uses JSON manifest [../../tools/parity/openfold3/assets_fuse_openfold3_preview2.json](../../tools/parity/openfold3/assets_fuse_openfold3_preview2.json)).

## Profiling, records, and probes

| File | Purpose |
| --- | --- |
| [record.py](record.py) | Convert driver `status.json` outputs into normalized `record.json` records and inspect job time left |
| [failure_rules.py](failure_rules.py) | Classify framework OOM, outside-allocator OOM, SIGTERM timeouts, and device provenance |
| [gate_status.py](gate_status.py) | Standardized exit codes (`0` fit, `3` OOM, `4` non-finite, `5` refused) and status writers |
| [op_marks.py](op_marks.py) | Environment switches (`SF_TIMED_FORWARDS`, `SF_OP_MARKS`, `SF_PROFILE_WINDOW`) |
| [profile_window.py](profile_window.py) | Run one `torch.profiler` window and emit per-kernel and per-range TSV tables |
| [memory_marks.py](memory_marks.py) | Confidence-stage allocator telemetry hooks without extra synchronization |
| [nvtx_marks.py](nvtx_marks.py) | NVTX range wrappers for AF3 denoiser, graph replay, and Pairformer blocks |
| [trace_to_curve.py](trace_to_curve.py) | Convert `--memory-history-phase all` pickles into memory event curves |
| [attention_kernel.py](attention_kernel.py) | Shared triangle-attention kernel and tile CLI argument validation |
| [triattn_capture.py](triattn_capture.py) | Capture real AF3 trunk pair activations with scalar SHA provenance |
| [triattn_sparsity.py](triattn_sparsity.py) | Probe triangle-attention key mass and sparse-output accuracy (`probe`, `verdict`, `gain`, `versions`) |
| [update_margin_probe.py](update_margin_probe.py) | Record trunk update magnitudes and softmax score margins |

## Test

Run E2E driver and runtime/port unit tests from the repository root:

```bash
uv run pytest tests/core/test_resfold_e2e_driver.py tests/ports/
```
