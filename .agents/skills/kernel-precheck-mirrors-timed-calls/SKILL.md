---
name: kernel-precheck-mirrors-timed-calls
description: Use when a kernel pre-check runs before a timed GPU run.
---
# Pre-check a kernel with the calls the timed run makes

Directive: a safety pre-check of a GPU kernel must call each prepared kernel the way the timed run calls it. Call it at least twice, on the same inputs the timed run uses, including fully masked rows and the partial tail band.

- The kernel kit's `launch()` takes a cached direct path from the second call on. One call per band size never reaches that path, so a sticky error there passes the check and then kills the later rows.
- Build the pre-check inputs with the same capture function as the timed run. A synthetic band with no masked rows does not count.
- Bound the wall time. Once one child times out, mark the remaining lengths not runnable. Five children at 900 s each can exceed a 1:10:00 job limit.
- Set the pre-check timeout against the job's own limit. The bench's `--precheck-timeout` defaults to 900 s (`benchmarks/kernels/triattn_bench.py:2974`), which equals a 15-minute job limit, so one hung child can use the whole job. Pass `--precheck-timeout=120` on a short job. Run the bench's own `--dry-run` with the job's options, because the job's dry mode may not parse every option.
- Guard the pre-check with a CPU test that fails when the tail band is dropped. See `mutant-check-new-tests`.
- A pre-check child that fails marks only its own rows as not runnable. It does not end the job.
- The first timed call after the bits step runs slow and reads high. In one gate it was the largest round in 11 of 12 cases and set the noise floor. Warm each order with one untimed call before the first timed round, or drop that round from the statistic (`benchmarks/kernels/token_attention_reads.py:229-241`, `:116-118`).
