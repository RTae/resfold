2. note/3-experiments/streamfold/03-benchmark/03-how-to-reproduce.md:442 (batch 1, outside the 51 rows) excludes
   every `*.npz`, so the S12 collect finds no `coords_raw.npz` and rebuilds a different
   `tier2_ceiling_probes_h100_expandable.csv`: rows 5, 10, 11 (19158 at 4096, 19167 at 3328 and 3456) lose
   `output_samples`, `output_tokens` and get "output not checked: no coords_raw.npz in the mirror" for "ok".