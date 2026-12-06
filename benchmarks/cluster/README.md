# Cluster hardware

This folder holds the hardware and card settings of the independent fuse and ja Slurm clusters.
The [runtime table](#runtime-table) is the card table. `node_cards.py` and `card_guard.sh` read it.
The [benchmark README](../README.md#how-to-run) shows how to run jobs on these cards.

## Files

- `README.md`: the hardware note, the card table and the guard contract.
- `node_cards.py`: prints the head of the `sbatch` line for one card (`head`) or the columns of its row (`row`).
- `card_guard.sh`: keeps a job on the card that it names, and puts it back in the queue from any other card.
- `gpu_env.sh`: runs the card guard, then sets the Python, the weights and the caches. Every GPU job sources it.
- `job_monitor.sh`: samples the job's card and node from inside the job.
- `node_load.sh`: samples the load of a node from inside an approved job.
- `cuda_tool.sh`: prints the path of `nsys` or `ncu` from the spack CUDA that `gpu_env.sh` names.
- `pcie_probe.py`: copies 2 GiB each way on every card of the job and records the link state.

## Where things live

The fuse paths were checked on 2026-11-17. The ja paths come from `gpu_env.sh` and were not checked.

| What | fuse | ja |
|---|---|---|
| Repository (`resfold`) and shared `.venv` | `/home/tae/resfold` (`PY=/home/tae/boltz-cp/.venv/bin/python`) | the same path |
| Official AF3 environment | `/home/tae/boltz-cp/benchmarks-models/alphafold3/.venv` | the same path |
| Data root, `SF_DATA` | `/mnt/fuse4_data/tae` | `/home/tae/sf_data` |
| Weights, `STREAMFOLD_AF3_WEIGHTS` | `/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst` | `/home/tae/alphafold3-weights/af3.bin.zst` |
| Triton cache | `$SF_DATA/cache/triton-resfold` | the same |
| Reference dumps | `$SF_DATA/streamfold-reference` | the same |
| Test batches of 1024 to 8192 tokens | `/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst`, with `tokens` in `1024, 2048, 3072, 4096, 6144, 8192` | `$SF_DATA/inputs`, comparison profile, see `batch_for` in `gpu_env.sh` |
| Real complexes, featurised, seed 1 | `/mnt/fuse4_data/tae/run/accuracy_20260924`, `run/accuracy_long_20260924`, `bench_v2/tier1_inputs_20261002/complexes` and `long_input/run_whole`. The [real complexes](#real-complexes) table lists each batch | not checked |
| Run output and logs | `/mnt/fuse4_data/tae/measure/runs` and `/mnt/fuse4_data/tae/measure/logs` | a folder under `$SF_DATA` |

`gpu_env.sh` sets `PY`, `SF_DATA`, the weights and the caches in every job, so a job needs no export for them.
Keep the weights outside the repository. Their terms of use forbid sharing them.

## Test inputs on fuse

### Synthetic batches

A quick test needs no prepare step. Fuse holds synthetic batches of 1024, 2048, 3072, 4096, 6144 and 8192 tokens:

```
/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst
```

Pass `query_only_official_n2048_c0f97eda2f1f.pkl.zst`, `n4096`, or `n8192` to `--input`, or use `--input-template` with `--tokens 2048,4096,8192` in `resfold e2e`.

### Real complexes

Fuse also holds featurised batches of real complexes. Each path below is the seed-1 batch (checked 2026-11-17). Paths start at `/mnt/fuse4_data/tae`.

| Length | Complex | Tokens | Batch |
|---|---|---|---|
| about 1k | R1, 7ewl | selected at 900 to 1,100 | `run/accuracy_20260924/features/R1/7ewl-assembly1_seed-1_batch.pkl.zst` |
| about 1k | R2, 8e90 | selected at 900 to 1,100 | `run/accuracy_20260924/features/R2/8e90-assembly1_seed-1_batch.pkl.zst` |
| about 2k | L1, 7uxt | selected at 1,800 to 2,560 | `run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst` |
| about 2k | L2, 7vo1 | selected at 1,800 to 2,560 | `run/accuracy_long_20260924/features/L2/7vo1-assembly1_seed-1_batch.pkl.zst` |
| about 3k | 7suc | 2,748 | `bench_v2/tier1_inputs_20261002/complexes/7suc/7suc_seed-1_batch.pkl.zst` |
| about 4k | 9rvy | 3,708 | `bench_v2/tier1_inputs_20261002/complexes/9rvy/9rvy_seed-1_batch.pkl.zst` |
| about 4k | 9lay | 4,371 | `bench_v2/tier1_inputs_20261002/complexes/9lay/9lay_seed-1_batch.pkl.zst` |
| about 5k | 7N5D | 5,460 | `long_input/run_whole/features/7N5D/7n5d_seed-1_batch.pkl.zst` |
| about 5k | 9CAP | 5,828 | `long_input/run_whole/features/9CAP/9cap_seed-1_batch.pkl.zst` |
| about 5k | 9OT1 | 5,839 | `long_input/run_whole/features/9OT1/9ot1_seed-1_batch.pkl.zst` |
| about 8k | 9Z6Z | 7,560 | `long_input/run_whole/features/9Z6Z/9z6z_seed-1_batch.pkl.zst` |
| about 8k | 8ZSH | 7,664 | `long_input/run_whole/features/8ZSH/8zsh_seed-1_batch.pkl.zst` |
| about 8k | 9GK2 | 7,776 | `long_input/run_whole/features/9GK2/9gk2_seed-1_batch.pkl.zst` |
| about 9k to 10k | 7ADZ | 8,742 | `long_input/run_whole/features/7ADZ/7adz_seed-1_batch.pkl.zst` |
| about 9k to 10k | 8FNV | 9,588 | `long_input/run_whole/features/8FNV/8fnv_seed-1_batch.pkl.zst` |
| about 9k to 10k | 9QX1 | 9,694 | `long_input/run_whole/features/9QX1/9qx1_seed-1_batch.pkl.zst` |

The token counts of 5k and above come from `benchmarks/figures/data/streamfold/long_input_accuracy_h100.csv`. The 3k and 4k counts come from the manifest of `bench_v2/tier1_inputs_20261002`.

For an input of 5k tokens or more, run ResFold split-precision arms (`resfold_mxfp8_u2_pruned` or `resfold_mxfp8_head_mixed`) and set `--time` above the 1-hour quick verification window described in the [benchmark README](../README.md#how-to-run).

## Data folders on fuse

### New layout

These real folders exist under `/mnt/fuse4_data/tae`, checked on 2026-11-17. They are not symlinks. The new destinations are empty; `venvs/` already existed and is unchanged. No existing files have been moved into this layout.

```text
/mnt/fuse4_data/tae/
├── weights/
│   ├── af3/
│   └── programs/
├── venvs/
├── inputs/
│   ├── synthetic/
│   ├── real/
│   └── native/
├── runs/
│   ├── output/
│   └── logs/
└── archive/
```

The paths in [Where things live](#where-things-live) remain in use. Migration has not started: native input JSON files and environment launchers contain absolute paths. Repair these references and deploy matching code defaults before the cutover.

### Inventory before cleanup

This table records the inventory before the owner's cleanup on 2026-11-17. Sizes came from `du` and are not current usage. The root held about 358 GB. At that check, `/home` had 3.4 GB free and its uv cache used 29 GB.

| Folder | Size | Holds |
|---|---|---|
| `run` | 212G | result folders of finished experiments, named by topic and date |
| `venvs` | 54G | environments of the other programs, the scoring environment and the CuTe environments |
| `weights` | 28G | weights of the other programs and of the AF3 torch kit |
| `data` | 17G | PDB structures and CCD data |
| `cache` | 16G | Triton and uv caches, and installer work folders |
| `envs` | 8.7G | the AF3 kit environment and two TPP environments |
| `streamfold-reference*` | 9.5G | reference dumps of AF3 and the ports |
| `caches` | 4.1G | one PDB cache |
| `long_input` | 3.0G | fold inputs, cores, whole assemblies and features of the long-input runs |
| `bench_v2` | 2.5G | synthetic batches, real targets with their MSAs, and the converted inputs of the other programs |
| `src` | 933M | pinned sources of the AF3 kits and the TPP extension |
| `alphafold3-weights` | 974M | `af3.bin.zst` |
| `port_accuracy_long` | 559M | the long port-accuracy set of ja |
| `alphafold3-memory` | 301M | September memory probes and the 1024 and 2048 comparison batches |
| `scratch`, `tmp`, `jobs`, `queues` | under 260M | old smoke runs, job scripts and queue files |
| `measure` | 88M | README quick tests: `runs/` and `logs/` |
| `checkouts`, `cleanup-recovery` | 121M | one per-run checkout and a git-only copy of `/home/tae/boltz-cp` |

Kept code names `alphafold3-weights`, `weights`, `venvs`, `bench_v2`, `long_input`, `streamfold-reference*` and parts of `run` by absolute path. Moving one of them means editing the files that name it. A uv environment records absolute paths, so a moved environment needs a repair or a rebuild.

## Hardware and card settings

This is recorded hardware, not live availability. Check `squeue -a` and `scontrol show node fuse1 -d` (replace `fuse1` with the target node) before planning.

| Node | Logical CPUs | NUMA placement | GPUs |
|---|---:|---|---|
| fuse1 | 128 | H100: 0; RTX 4090: 2; A10: 3; MI100: 1 | 2 H100, 2 RTX 4090, 2 A10, 2 MI100; Slurm's MI210 entry is unverified |
| fuse2 | 128 | H100: 3; RTX 5090: 2 | 1 H100 and 2 RTX 5090 |
| fuse3 | 256 | All cards: 0 | 4 RTX PRO 6000 visible; Slurm manages 2 |
| octave | 256 | One A100 per NUMA node, 0–7 | 8 A100 PCIe 40GB |
| ja3, ja4 | 256 each | V100: 6 | 1 V100 PCIe 16GB each |
| ja1, ja2 | 256 each | Unverified | 1 scheduler-advertised V100 each; model and capacity unverified |

The GPUs connect over PCIe, without NVLink. On fuse2, `--gres=gpu:H100:1` gives the H100 at bus `D8:00.0`, and
`--gres=gpu:5090:2` gives the two RTX 5090 cards at `98:00.0` and `A8:00.0` (checked with probe jobs on 2026-11-17).
The `fuse2 h100` row below requests the H100 this way. Check the mapping again after any change of the Slurm setup.
An exclusive fuse2 allocation exposes all three cards, so the ordinary two-card row does not apply to a whole-node audit.
Such an audit allows `98:00.0,A8:00.0,D8:00.0` explicitly and leaves `SF_NODE` and `SF_CARD` unset.
Bind host-copy audits to NUMA node 3. A strict memory bind also limits available host memory to that NUMA node.

### Recorded host-copy rates

These pinned-buffer probes copy 2 GiB ten times per direction, after two warm-up round trips.
Rates are total bytes divided by elapsed time, not model throughput.
The probe samples the active link every 0.2 seconds and records both device and bridge link state from sysfs.
The September audit used the original script with MD5 `a5dbef3445e6f8b8b4e68e67c818ef54`
(`script_md5` in `pcie_audit_20260930.csv`); its source was kept with that audit's cluster job files.

| Node and card | PCI bus | To GPU (GiB/s) | To host (GiB/s) | Probe date |
|---|---|---:|---:|---|
| fuse1 H100, generation 5 | 27:00.0 | 51.77 | 48.37 | 2026-09-30 |
| fuse1 H100, generation 2 | 38:00.0 | 6.77 | 6.77 | 2026-10-20 |
| fuse2 RTX 5090 | 98:00.0 | 52.49 | 51.17 | 2026-11-16 |
| fuse2 RTX 5090 | A8:00.0 | 52.49 | 51.47 | 2026-11-16 |
| fuse2 H100 | D8:00.0 | 51.74 | 51.37 | 2026-11-16 |

The fuse2 probe requests `--exclusive` and `numactl --cpunodebind=3 --membind=3`.
Its CSV and logs are under `/mnt/fuse4_data/tae/run/hw_probe_fuse2_20261116/`.
The log records no code revision, process affinity or final Slurm exit code.

### Runtime table

This single fenced TSV block is also machine-readable configuration. Preserve tabs between fields.
`bus` selects one PCI bus or a space-separated priority list of candidate buses. `guard_buses` lists every bus allowed in its allocation.
`guard_tries` limits attempts, `numa` selects the NUMA node, and `max_mem` caps the requested host memory.
`gres` is the exact Slurm resource request. `roles` records the permitted uses.
On `fuse3`, one-GPU runs should use `pro6000-any` (or `pro6000-16` / `pro6000-one`) so the second Slurm PRO 6000 stays free for other users (`16:00.0` measured full Gen5 x16 at `52.45` / `53.13` GiB/s in the 1 GiB probe `comm_profile_pro6000_29620.json`), keeping two-card `pro6000` only as an optional exclusive fallback.

```tsv
node	card	bus	gres	guard_buses	guard_tries	numa	roles	max_mem
fuse1	h100	27:00.0	gpu:H100:1	27:00.0	170	0	time,host-copies,ceilings-of-record	1000G
fuse1	h100-gen2	38:00.0	gpu:H100:1	38:00.0	170	0	searches-without-host-copies	1000G
fuse1	h100-gen2-both	38:00.0	gpu:H100:2	38:00.0 27:00.0	1	0	kernel-trials	1000G
fuse2	h100	D8:00.0	gpu:H100:1	D8:00.0	1	3	searches,accuracy-folds	250G
fuse1	rtx4090	98:00.0	gpu:4090:1	98:00.0	12	2	budget-memory,bits	1000G
octave	a100	61:00.0	gpu:a100:1	61:00.0	12	0	time,host-copies	480G
fuse3	pro6000	38:00.0	gpu:PRO6000:2	38:00.0 16:00.0 49:00.0 5A:00.0	1	0	time,host-copies,kernel-trials	480G
fuse3	pro6000-one	38:00.0	gpu:PRO6000:1	38:00.0 49:00.0 5A:00.0	20	0	time,kernel-trials	480G
fuse3	pro6000-16	16:00.0	gpu:PRO6000:1	16:00.0 49:00.0 5A:00.0	20	0	time,host-copies,kernel-trials	480G
fuse3	pro6000-any	38:00.0 16:00.0	gpu:PRO6000:1	38:00.0 16:00.0 49:00.0 5A:00.0	1	0	time,host-copies,kernel-trials	480G
fuse2	5090	A8:00.0	gpu:5090:2	A8:00.0 D8:00.0	1	2	kernel-trials	250G
```

### Reader and guard contract

`head` prints an `sbatch` prefix. `row` prints the selected card as `NAME=VALUE` lines.
`SF_NODE_CARDS=PATH` selects the Markdown table for Python readers and the runtime guard.
An explicit `--table PATH` takes precedence in the Python reader; set `SF_NODE_CARDS` for a job's guard too.
Neither option changes the table format.
Readers require exactly one complete TSV fence and reject duplicate rows, malformed fields and invalid buses.
Append extra variables to the existing `--export`; a second `--export` replaces the first.
Memory requests must not exceed `max_mem`. A request of `--mem=0` is refused.

Source `card_guard.sh` in the job shell. Do not execute it as a child process when selecting a row.
Use either `SF_NODE` with `SF_CARD`, or `SF_REQUIRE_PCI_BUS` with optional `SF_REQUIRE_PCI_BUS_TRIES`, never both modes.
`SF_REQUIRE_PCI_BUS_DELAY` controls the delay between retries.
In explicit-bus mode the defaults are 12 total attempts and a 10-minute delay. A delay of 0 leaves Slurm's own wait.
Row mode takes its attempts from `guard_tries`. The guard checks every visible allocated bus, including any explicitly
allowed unmanaged cards. When `bus` names a space-separated priority list (`pro6000-any`), it picks the first visible candidate in order while keeping the second card free on `fuse3`. Source it so the job shell can finish its requeue update despite Slurm's termination signal.
The row mode exports `CUDA_DEVICE_ORDER`, `CUDA_VISIBLE_DEVICES` and `SF_CARD_BUS` for the selected card.

| Exit code | Meaning |
|---|---|
| 0 | Allocation accepted |
| 1 | GPU identity cannot be read |
| 2 | Invalid configuration |
| 69 | Wrong or missing card; no retry remains |
| 75 | Job requeued before computation |
