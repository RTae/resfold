---
name: kernel-time-share-from-trace
description: Use when sizing a GPU phase's time share from a trace.
---

# Kernel and phase time share from an existing trace

Read the share from a profile that already exists, and bound a change with it before any GPU job. Count only the replay kernels inside the phase window. Take whole-run phase shares only from warm rows.

- Run `python3 -I scripts/kernel_share.py TRACE.sqlite PHASE.json diffusion` on a copy of the trace. The script opens the trace read-only. It prints the replay kernel time per replay and each kernel's share.
- The phase window is the `phase_ns` pair in the run's phase JSON. Do not use wall-clock times.
- Check that the trace folder and the CSV name the same run ID before you combine them.
- Kernels with a null `graphNodeId` run once per phase, not once per replay. Report their time apart from the replay time.
- Group kernels into three classes before you sum: flash attention, matrix products, and everything else (elementwise, reduce, softmax, gather). Only the first two change under a lower number format.
- Take a whole-run share only from rows with `forward == 'warm'` and `metric == 'time'`. Each run also has cold rows. Mixing them gave 29.1% where the warm rows give 29.9%.
- State a whole-run ceiling as: share × (1 − 1/speedup cap) × fraction of steps that use the change. Name the basis of the cap, such as a format limit or a design argument.
- Write the bar into the note before you read the numbers.
- Before you sum a phase's share from a kernel table, check each row for a blank kernel name. A blank row with tens of thousands of launches means the table does not name the kernels inside it. On the RTX PRO 6000 profile (job 22250), the diffusion phase appeared as one blank row at about 50% of the phase, with no kernel names. Do not classify a blank row as attention or matrix time. Read the per-kernel GPU metrics from the run's SQLite export (the `read/` folder) for that window instead, and say in the note that the kernel table hid the phase.
- A profile of CUDA-graph replays can put the whole replay in one range. Then the phase's kernel split comes from the database, not from the summary CSV.
- Save the output of every metric read to a file in the run's folder before you cite it. A DRAM share read from a printed table, with no saved file, cannot be checked later. Before any attribution, close its implied byte total against the tensor sizes of the phase. A total several times the tensor sizes means the window, the unit or the metric is wrong. Example: DRAM shares of 46.1% read and 33.4% write in the diffusion window implied about 290 GB per call, with no saved file to check them.

The script is in `scripts/kernel_share.py`.
