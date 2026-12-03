# Benchmarks

Run end-to-end ResFold comparisons, measure single model configurations, prepare inputs, and score outputs. Run commands from the repository root, and run all GPU and cluster compute inside approved Slurm jobs.

## Set up once

Build the environment as described in [../README.md](../README.md#install) and point the weight variables to your local or cluster checkpoints:

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [cluster/gpu_env.sh](cluster/gpu_env.sh) sets these checkpoint paths, `TRITON_CACHE_DIR`, and `PY`, and sources the card guard. Hardware rows and data paths live in [cluster/README.md](cluster/README.md).

## Run ResFold end-to-end

Compare `control_bf16` against ResFold arms (`resfold_mxfp8_int4`, `resfold_mxfp8_u2max3d`, `resfold_mxfp8_res`, `resfold_mxfp8_tiered`, `resfold_int4_tiered`) using `resfold e2e`:

1. Local CPU smoke test on a deterministic synthetic batch:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_tiered \
     --synthetic --tokens 16 --recycles 0 --steps 3 --samples 1 --band-rows 16 \
     --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. GPU comparison on a real 1,024-token input (run inside a Slurm GPU job):

   ```bash
   uv run resfold e2e --model af3 \
     --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered \
     --input /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n1024_c0f97eda2f1f.pkl.zst \
     --recycles 1 --steps 20 --samples 1 --band-rows 64 --warmup 1 --repeats 1 \
     --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Full-family Slurm job on `fuse3` (`PRO6000`): generate the `sbatch` prefix locally (`node_cards.py` must not run on login node `fuse0`), check all users' queues with `squeue -a` and `scontrol show node fuse3 -d`, keep total jobs per cluster at most 10, and submit [cluster/resfold_e2e_job.sh](cluster/resfold_e2e_job.sh) after owner approval:

   ```bash
   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 240G
   ```

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
   ```

## Run one configuration

Measure one AF3 or Boltz-2 configuration and write `record.json`, `status.json`, and `run.log` with `resfold run`:

```bash
uv run resfold run --model af3 --mode recompute --offload pair:trunk+diffusion+confidence \
  --input /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n1024_c0f97eda2f1f.pkl.zst \
  --samples 1 --passes 1 --steps 20 --warmup 1 --repeats 1 --out runs/test_single
```

On Slurm, wrap the call with `benchmarks/run_job.sh` and include `SF_REPO=/home/tae/resfold` plus `--open-mode=append` in the `sbatch` export list so card-guard retries keep the log and run the cluster checkout cleanly. Add `--dry-run` to inspect the underlying driver command without executing it.

| Option | Use |
| --- | --- |
| `--model af3` or `boltz2` | Model driver to run |
| `--mode store` or `recompute` | Keep pair logits or recompute per denoiser step |
| `--offload LIST` | Host-memory placement (`none` keeps tensors on GPU) |
| `--samples N --passes N --steps N` | Workload dimensions (`--passes` is one plus recycles) |
| `--warmup 1 --repeats N` | Separate cold compile forward from warm repeats |
| `--allocator expandable` or `default` | PyTorch CUDA caching allocator policy |
| `--save-outputs`, `--same-bits-as RUN` | Save output arrays or check bit identity on one card |

Report primary `max_memory_allocated` alongside secondary `max_memory_reserved` per named stage, synchronize before reading timers, and pair timing comparisons within one job on one card.

## Prepare inputs, score, and collect

Run input preparation, scoring, and record collection on the CPU (inside a Slurm CPU job on `fuse`):

```bash
bash benchmarks/prepare_inputs.sh --fold-inputs fold_inputs --complexes 8AQL --out prepared --dry-run
bash benchmarks/accuracy/score.sh all AF3:/mnt/fuse4_data/tae/runs/af3:/mnt/fuse4_data/tae/bench_v2/targets.tsv
uv run python benchmarks/collect.py runs runs/ --out runs.csv --ceilings ceilings.csv
uv run python benchmarks/collect.py ratio runs/A runs/B --metric time --quantity seconds --forward warm
```

Extend an existing synthetic length ladder on CPU with `benchmarks/prepare_synthetic_inputs.sh --node fuse2 --first 12416 --last 14848 --step 128`. Inspect predicted outputs with `benchmarks/accuracy/compare_outputs.py` and confidence/accuracy metrics with `benchmarks/accuracy/verdict.py`.

## Monitor jobs and links

Source [cluster/job_monitor.sh](cluster/job_monitor.sh) inside a job to sample GPU state (`SF_CARD_BUS`) and detect PCIe link drops (`sf_monitor_link_check`). Use [cluster/cuda_tool.sh](cluster/cuda_tool.sh) to resolve `nsys` or `ncu`, [cluster/node_load.sh](cluster/node_load.sh) to sample node CPU load, and [cluster/pcie_probe.py](cluster/pcie_probe.py) to measure pinned host-device transfer rates inside an approved GPU job.

## Folder map

| Folder | Purpose | Documentation |
| --- | --- | --- |
| `cluster/` | Hardware table, PCIe card guard, GPU env, and Slurm E2E job script | [cluster/README.md](cluster/README.md) |
| `run/` | E2E driver, per-model runners, record schema, and memory/NVTX marks | [run/README.md](run/README.md) |
| `accuracy/` | Structure/ligand scorers, target tables, verdict checks, and output comparer | `benchmarks/accuracy/` |
| `kernels/` | Attention timing harnesses, SM90 CuTe probes, and offload copy bench | [kernels/README.md](kernels/README.md) |
| `figures/` | `figures4papers` figure style and plotting scripts | [figures/README.md](figures/README.md) |
| `fuse/` | Target featurization (`prep_target.py`), mmCIF export, and length probes | `benchmarks/fuse/` |
| `programs/` | Pinned reference environment setup for Boltz-2 and OpenFold3 | [programs/README.md](programs/README.md) |
| `targets/` | PDB target selection and ColabFold MSA client | [targets/README.md](targets/README.md) |
