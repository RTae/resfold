# Card placement

## Naming a card

- Name a card by the bus ID and node that its card guard prints, such as "the GPU at bus 27:00.0, the card of SF_NODE=fuse1 SF_CARD=h100". Do not name it by a row name alone.
- A `--gres` label reaches the card that label names, not the card the owner named. On fuse2, `--gres=gpu:5090:2` gives both cards: the RTX 5090 at bus A8:00.0 and the H100 at bus D8:00.0, with Slurm indexes 1 and 2.
- Pin the H100 on fuse2 with `SF_NODE=fuse2 SF_CARD=h100`, so the card guard checks its bus.
- Before a report names a job's card, read the submit line's `--gres` and the guard's bus, and name the card the job got.
- `nvidia-smi -L` lists every card of the job, whatever `CUDA_VISIBLE_DEVICES` says. A count from it cannot prove that one card is visible. When the guard pins a bus, count the devices from the process's own view, with `torch.cuda.device_count()` and the device's PCI bus. Print the pinned card's index, name, UUID and bus in the log.
- Before you place a check on a node, read the GPU count its script assumes. On fuse2 the H100 is reached through a two-GPU request. A check that exits on two GPUs stops there.

## Sweeping old references

- When the card of record or a node's card label changes, grep every note, queue file, job script and README for the old bus ID and the old row name. Fix all hits in one pass before a new job line is written.
- Search for the old bus ID, the old row names and the old Slurm label. Count the hits per file, and fix each one against the card rule in CLAUDE.md and the card table in `benchmarks/cluster/README.md`.
- Fix a stale card in a gate note before the gate's next job line is copied, since a gate's Answers line may rest on it.
- Report hit counts before and after the sweep for each file. Keep each hit left unchanged with its reason, such as a record of an earlier run or a card fact not yet confirmed on the new card. Carry each unresolved hit as a named open item.
- A stale comment that names the old card or a removed time window is a hit to fix in the same pass.
- A memory or bandwidth figure measured on one node's card is not the other node's figure. Say so in the note, and list it as an open item for the margin that rests on it.
- After a placeholder substitution in a queue file, grep for the placeholder tokens and expect 0. Then grep the new value in each `sbatch` line.
- Leave a removed time window or a removed `--begin` or `--deadline` out of every copy. Check the copy with a grep before a launch.

## Offering an idle card

- Read the StreamFold environment with its own Python and print `torch.cuda.get_arch_list()` and `torch.version.cuda`. Look for the card's `sm_` value.
- Read the official AF3 environment, `alphafold3/.venv`. List its `jax*`, `jax_cuda*` and `nvidia-*` packages. A JAX build with a CUDA plugin for the card's runtime is required.
- Read the card's Slurm state with `sinfo` and `scontrol show node`.
- Map each Slurm GPU label to its physical bus before you read a `squeue` or `GresUsed` row as a co-tenant. On a node whose labels do not match its cards, `H100:1` can name a different card.
- A card can sit idle only because a time job on the same node refuses to start beside another job of ours. The isolation rule counts only jobs on that node. Say the card is idle by rule, and name the rule, before you propose it.
- Before you propose a non-record card, check whether the job copies between host and GPU. A copy of logits, peaks or outputs to the host counts. Such a job runs only on the card of record of its GPU type. Offer the other card only with an explicit owner yes, and name the rule that you ask to waive.
- When the owner names the cards to use, plan only on those cards. List each other row as "parked: other cards" in the plan.
- Split the claims before you propose a card. Task accuracy does not depend on the card when both programs of a comparison run on one GPU type. Time and memory depend on the card, so they stay on the card of record.
- Check the memory fit of each planned cell on that card, at its length and parallel size. A fit on an 80 GB card does not show a fit on a 40 GB card.
- Name the PCIe link generation and bus of a card before the owner picks it. A card on a slower link runs a valid off-and-on comparison, but its copy-time gain is larger. Do not describe a slow-link run as a generation 5 result.
- Before you propose a third-party kernel library or DSL, read the GPU architectures its README names. RTX 4090 is sm_89, H100 is sm_90 and RTX 5090 is sm_120. A library that names only sm_90 and sm_100 does not cover the 4090 or the 5090 until a trial runs there.
- Propose a one-job smoke test first, sized at about half a GPU-hour, before any queue of targets. Join the two programs' steps of a smoke with `;`, not `&&`, so one failure does not hide the other result.
