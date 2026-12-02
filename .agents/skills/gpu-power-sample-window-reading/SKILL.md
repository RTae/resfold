---
name: gpu-power-sample-window-reading
description: Use when reading nvidia-smi power per timed GPU row.
---
# Read GPU power per timed row only from aligned, fine-grained samples

Align the monitor's clock with the job's clock before you read any row. Read a row's power only from the samples that fall in its window.

- **Clock offset.** nvidia-smi writes host local time. A job's `started_utc` is UTC. Convert with the host's offset, and confirm the offset on the idle samples before the first row. Idle samples must read the idle draw and clock of the card.
- **Sample rate.** A 1 s monitor gives 2 to 4 samples in a 3 to 4 s row. Its max is then a weak estimate. Use a faster sampler, or a row long enough for about 20 samples, before you price a short row or a byte.
- **Per row, print** n, each sample's power, the max and median power, and the SM clock at the max. Print `clocks_event_reasons.active` beside them, so a power-capped sample is told apart from one that is not.
- **Empty windows.** A row with no sample reads "no sample". Never read it as zero watts.
- **Counter-evidence.** A row's max is a single sample. Quote the median and n with it.
