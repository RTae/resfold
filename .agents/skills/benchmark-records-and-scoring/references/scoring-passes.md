# Score a partial target list with step pre, never all

Run every partial scoring pass of `benchmarks/accuracy/score.sh` with step `pre`. Run `all` only once, on the complete list, as the last pass.

- `all` on a partial list writes the root-level `accuracy.csv`. A later pass then skips that root, and its targets go unscored.
- A target whose folds are not finished stays out of the list. `pre` keeps an empty per-target file and never rescores that target.
- Check readiness with the committed collector, not with a job log's end line. A log can end cleanly while a seed still has no ranking file.
- A scorer skips a program that has no ranking file. Name each missing seed in the report, so the gap is never silent.
- Write a structure file into a live results folder only after the owner approves it, even when a verifier passes the command.
- Check the submit line with `sbatch --test-only` before the real submit, and keep the job list in the same output folder for every pass.
- Size `SCORE_WORKERS` to the node's free memory, not its CPU count. Read `FreeMem` with `scontrol show node NODE` first, and keep workers times per-process memory under it. A job that exits 137 with `Reason=NonZeroExitCode` was killed by the out-of-memory killer, so record it as a memory failure. Retry on a node with more free memory, such as fuse1, with a memory cap. The retry resumes in the same output folder and reuses the finished per-target files.
- Before a rerun after a fix, move aside every output the rerun would write, such as the accuracy CSVs and the per-root folder. The wrapper skips any output that already exists, so a stale file from an earlier run, with only one side's rows, keeps the other program unscored and passes silently.
- A pass merges nothing when any target fails. The wrapper logs `no merge: the scorer failed on <targets>` and writes no root `accuracy.csv`. Each finished per-target file stays reusable. Fix the failing target, then rerun the pass.
- A failure that says `residues differ in name, so the residue numbers do not agree` comes from the scorer's safety check, not a crash. Do not pass `--residue-match align` to hide it. Check whether US-align's chain map pairs chains of different entities or sequences. Only then fix the chain map, and prove that every target that scored before still gives byte-identical rows. See `references/chain-map.md`.
- Before the final `all` pass, list the targets that lack a per-target score file and read each log's last error line. Name each one in the report.
- A scorer job can end `FAILED` with `ExitCode=1:0` while its summary line says `bad=0`. Read each root's `scored N of M targets` line before you count a target as done. A root that scored 32 of 35 leaves 3 targets unscored, and the report must name them.
