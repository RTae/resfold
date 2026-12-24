# ResFold

Native Triton physics- and geometry-guided 2D pair memory and residual quantization for the AlphaFold 3 family (`af3`, `boltz2`, `openfold3`). Branched from the frozen `/Users/rtae/workspace/thu/lab/streamfold` baseline. Read `README.md`, `benchmarks/README.md`, and `benchmarks/cluster/README.md` before repository work.

## Workspace and layout

- **Code repository:** `/Users/rtae/workspace/thu/lab/resfold` (CLI command `resfold`, package folder `src/`).
  - `src/`: five strict layers in dependency order:
    - `src/kernels/`: GPU kernels (Triton and Hopper SM90 CuTe DSL) and PyTorch reference primitives.
    - `src/ops/`: model-independent banded operations (triangle attention, triangle multiplication, attention, MSA, transition) taking typed weights.
    - `src/runtime/`: execution policy, pinned host-memory residency/streamed residual quantization, packed logits, allocators, and CUDA graphs.
    - `src/stacks/`: shared trunk blocks composed from `ops/` and `runtime/`.
    - `src/models/`: model-specific config, checkpoint loading, weight binding, and wiring (`af3`, `boltz2`, `openfold3`).
  - `benchmarks/`: run drivers (`run/`), kernel harnesses (`kernels/`), accuracy and geometry scorers (`accuracy/`), cluster card-guard and env tools (`cluster/`), and paper figure scripts (`figures/`).
  - `tools/`: `parity/<model>/` reference writers, `port_accuracy/`, and native adapters.
  - `benchmarks-models/`: pinned upstream programs as git submodules. Never copy them.
  - `tests/`: `tests/core/` mirrors `src/`; `tests/accuracy/` and `tests/ports/` hold scoring and port checks.
  - `autoresearch/`: gitignored local scratchpads for iterative experiment campaigns.
  - `.agents/`: project subagents (`.agents/agents/<name>.md`) and workspace skills (`.agents/skills/<name>/SKILL.md`), beside global skills in `~/.gemini/config/skills/`.
- **Research vault (external repository):** `/Users/rtae/workspace/thu/lab/streamfold-note/`:
  - `1-experiments/streamfold/`: `streamfold-index.md`, `01-design/`, `02-results/`, `03-benchmark/`, `04-how-to-reproduce.md`, and `figures/`.
  - `update-slide/<yyyymmdd>/`: dated weekly meeting folders (`task-log.md`, `weekly-report.md`, `slide.md`, decks; never leave loose decks at `update-slide/` root).
- **Strict boundary:** never link repository code, tests, or READMEs to the research vault. Never commit or push the vault without explicit owner approval.

## How we think and work

- **Question before compute:** Define the research question, baseline, decision rule, and stop rules before writing kernels or launching jobs. Localize the real bottleneck (memory peak, time share, hardware limiter) before optimizing.
- **Four-level evidence ladder:** Establish (1) transform equivalence, (2) operation accuracy, (3) task accuracy against experimental structures, and (4) deployment benefit, in that order. Never claim a higher level from a lower one, and never claim an unimplemented stage.
- **No shortcuts from microbenchmarks:** A win in one operation is not a model-level win. Emulation and CPU checks prove no GPU speed, memory, or length benefit. Keep a tile or schedule change only after it wins inside the real operation and in a paired whole-model run.
- **Radical honesty:** Report failures, regressions, and skipped checks exactly. State refuted predictions plainly. Never replace a failed check with a weaker one. A run where every test skips proves nothing.
- **Iterative loop and distillation:** Work live loops in `autoresearch/`. Summarize each experiment round in four parts: (1) What we built, (2) What we found, (3) Potential fix, (4) How it relates to our goal. Distill settled milestones into permanent notes under `02-results/` and log daily settled runs in the active `update-slide/<yyyymmdd>/task-log.md`.

## Commands

- `uv sync --locked --extra dev --extra cuda --extra official` builds the environment (omit `--extra cuda` on macOS).
- `uv run pytest` runs `tests/core` without slow tests; `uv run pytest tests -m ''` runs every active group.
- `uv run ruff check <changed files>` lints changed files only.
- `uv run resfold doctor|run|e2e` is the CLI.

## Architecture and code rules

- **Layer boundaries:** A layer imports only earlier layers; nothing below `models` imports a model. Use absolute imports.
- **Explicit conventions:** Shared operations take typed weights, never a model parameter store. Model-specific numerical conventions are explicit required arguments; reject unsupported values.
- **Pair grid invariants:** Update the persistent pair grid in place by row or column band without reordering a reduction or softmax. Cache a diffusion component only when positions and noise do not affect it.
- **Backends and limits:** Keep a PyTorch reference path. Fail clearly when a requested GPU/Triton backend is unavailable; never label fallback execution as Triton or GPU kernel execution. Float32 Triton launches must fit `101,376` bytes of shared memory (RTX 4090).
- **Code hygiene:** Prefer a boring focused design. Remove dead code and migrate every caller on interface changes. Keep comments short and about invariants, citing behavior as `file:line`. Put setup and run commands in READMEs, explain a workflow once, and link to it. Keep upstream licenses and source references; never copy an upstream model wholesale.

## Measurement and tests

- **Full provenance:** Every number names its metric, counter, and full configuration (program, mode, samples, trunk passes, steps, input, GPU, allocator, and relevant flags).
- **Memory:** Allocated peak is primary and reserved peak is secondary. Reset peak counters before each measured region and name the region and allocator. Never form a ratio between PyTorch peaks and official AF3's XLA in-use peak.
- **Time and speedups:** Run an untimed warm-up, synchronize before reading clocks, and report median, repeat count, and spread (differences inside spread are unresolved). Keep cold, warm, and compile times apart. Pair time ratios inside one job on one card with no other job of ours on the node, except on `fuse3` RTX PRO 6000 where concurrent jobs on separate cards are allowed for non-host-copy runs (keep `fuse3` isolated only for final host-copy/PCIe-offload timings). Report speedups higher-is-faster (`baseline_time / candidate_time`), phrased as "times as fast as" (never "times faster than"), naming the baseline explicitly.
- **Length ceilings:** Probe each length in its own process and report `[largest fit, smallest GPU OOM)` at the step size. A time limit does not bound a memory ceiling. Read the failure class before changing a setting.
- **Accuracy and bit identity:** Measure a resolution floor per model, GPU, and target set. Compare paired seed statistics against a current control on the same code, environment, GPU, and shared featurized batch (pinned CCD; never regenerate official AF3's CCD for an existing comparison). Promise bit identity only where the design guarantees it, checked at two lengths on one GPU with matching settings.
- **Tests:** Guard reference outputs, promised bit identity, layer boundaries, long-input safety, and record correctness. Cover smallest case, tail, largest affordable case, and both orientations where relevant. Test shared behavior once; never pin wording, defaults, incidental constants, or line numbers.

## Writing and figures

- **Prose (owner style):** Keep prose direct, plain, and scannable: short structured bullets with clear Problem -> Observation -> Method -> Evidence flow instead of dense text walls. Minimize inline parentheses `(...)` in body prose (keep them only for required math or `file:line` citations). Follow `unslop` and ASD-STE100 rules in `.agents/agents/notes-writer.md`. Use `weekly-thesis-report` for weekly reports and slides, and `systems-paper-profile` with `bib-verify` for systems papers and thesis chapters.
- **Data figures:** Draw measured results with matplotlib in the `figures4papers` style via the `paper-figures` skill and `benchmarks/figures/figstyle.py`, from committed data files only, guarded by real matplotlib tests.
- **Concept figures (Drawdy mandatory):** Draw design and architecture diagrams in Drawdy (never matplotlib, and never substitute ASCII or Mermaid for vault concept figures) via the `drawdy` MCP server (`drawdy-slide-pictures` skill), saving verified `check_board` PNG renders into the vault. Keep diagrams visual-first with short 1–4 word labels (never blocks of text), and use GPU top lane / PCIe middle bus / CPU bottom lane for hardware-flow diagrams. Place every slide figure in a vault note first and check the `check_board` render before sharing.

## Git and cluster

- **Approvals and commits:** Commits, pushes, merges, and cluster jobs each require explicit owner approval; approval for one does not cover another. Use Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `style`, `revert`, `docs`, `test`, `chore`, `build`, `data`), imperative subject around 50 characters, no trailing period, no authorship/generated-by trailers. One logical change per commit; stage explicit paths (never `git add -A`); never bypass hooks. Never commit or share AF3 weights, converted checkpoints, or reference dumps made with them.
- **Cluster execution:** Move code via git only (never `scp`/`rsync`), running from `/home/tae/resfold` with no extra worktrees or per-run checkouts unless asked. Run all compute (tests, compilation, scoring, model loads) inside Slurm jobs, never on login nodes. Follow the `login-node-command-allowlist` skill on `fuse0` and `yes`, keep SSH host-key checking on, and serialize SSH calls to `fuse`. `sacct` is disabled on `fuse`; track jobs via `squeue`, logs, and output files.
- **Queue and hardware discipline:** Keep at most 10 running plus pending jobs per cluster (including requeues) and check all users' queues before placing jobs. The owner may run concurrent sessions on the cluster: never touch or cancel jobs outside the active session's workflow, and keep timed nodes free of other jobs of ours (except separate RTX PRO 6000 cards on `fuse3` for non-host-copy runs, keeping `fuse3` isolated only for final host-copy/PCIe-offload timings). Honor the card guard via `benchmarks/cluster/node_cards.py`, pick the shortest eligible queue matching the card's role, use the card of record for timed/host-copy runs, run `benchmarks/run_job.sh` when invoking `resfold run`, name the commit each job runs, and keep data, logs, and caches off `/home` on `fuse`.
- **Cluster hardware and data overview** (PCIe only, no NVLink; full card table, PCIe rates, guard rules, and test input paths live in `benchmarks/cluster/README.md` and `benchmarks/cluster/gpu_env.sh`):
  - **`fuse` (`ssh fuse`, login `fuse0`, `SF_DATA=/mnt/fuse4_data/tae`, `SF_SPACK_CUDA=cuda@12.9.0`, partition `Star` on `fuse1`-`fuse3`, `a100 -A a100` on `octave`):**
    - `fuse1` (128 CPUs): 2x H100 PCIe 80GB (`27:00.0` Gen5 card of record, `38:00.0` Gen2), 2x RTX 4090, 2x A10, 2x MI100.
    - `fuse2` (128 CPUs): 1x H100 PCIe 80GB (`D8:00.0` Gen5, max 250G), 2x RTX 5090.
    - `fuse3` (256 CPUs): 4x RTX PRO 6000 visible (2 Slurm-managed, max 480G).
    - `octave` (256 CPUs): 8x A100 PCIe 40GB (one per NUMA 0-7, max 480G).
  - **`ja` (`ssh yes`, login `yes`, `SF_DATA=/home/tae/sf_data`, torch wheel brings CUDA):**
    - `ja3`, `ja4` (256 CPUs each): 1x V100 PCIe 16GB each.
    - `ja1`, `ja2` (256 CPUs each): 1x scheduler-advertised V100 each (unverified; confirm before relying on them).

## Subagents

`.agents/agents/<name>.md` defines project roles for `invoke_subagent`: `planner`, `gate-designer`, `literature-researcher`, `notes-writer`, `weekly-report-writer` (`inherit`/`pro`); `builder`, `data-figure-maker`, `concept-figure-maker` (`inherit`); `mechanical-builder` (`flash`); read-only verifiers `verifier`, `data-auditor`, `notes-reviewer`, `figure-reviewer` (`inherit`/`pro`). Always delegate vault concept/results note writing to `notes-writer`, Drawdy concept diagrams to `concept-figure-maker` (or `define_subagent(EnableMCPTools=true)` if MCP resolution fails), data figures to `data-figure-maker`, and independent reviews to `notes-reviewer` / `figure-reviewer` rather than writing them inline. A reviewer never reviews its own work. Read-only restrictions apply to `run_command` too (scratch reads only; no edits, git writes, or cluster changes). Give every subagent its goal, allowed files, and required checks; use `Workspace: "share"` for parallel editing builders.
