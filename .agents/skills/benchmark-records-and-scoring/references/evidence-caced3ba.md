- :2329 `gap_batch2_rows` adds fixture rows (jobs 19202/19203 among them) on top of `gap_rows(plot)`, which now
     holds the real batch-2 rows. The record cells mix both: "warm ... (E-docker): 885.0 s" is not printed.
   - :2443 `assert len(fig.axes) == 1` fails: the committed record now gives the warm panel (2 axes).