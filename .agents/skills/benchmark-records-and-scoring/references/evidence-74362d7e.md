3. The peak_phase semantics change: list every reader of peak_phase, in collectors, figures and notes, and check each still reads the meaning it needs.

1. Old records still collect to the same rows. Rebuild every committed data file that collect.py makes on main, byte for byte, with the branch's collector, and list any file whose bytes change, with why.

- peak_phase now names the phase of the peak, and a new failed_phase names the phase that failed;