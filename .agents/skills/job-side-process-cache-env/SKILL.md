---
name: job-side-process-cache-env
description: Use when a job helper process may write caches to /home.
---

# Give every job helper the job's cache placement

Directive: a helper process that a job starts gets the same cache variables as the job's own processes, and every cache path lands under the run folder. `/home` is full on fuse, so no helper may write a cache there.

- Take the cache variables from the job's own dry plan or its cache function. Do not copy the variable list into the helper.
- Point each cache at a folder under the run, for example `<run>/runs/cache/<env>/`.
- Stop before any run when the plan names no cache variable, or when a path arrives quoted wrongly.
- Add a test that the helper's command carries those variables and that none of them starts with `/home`.
