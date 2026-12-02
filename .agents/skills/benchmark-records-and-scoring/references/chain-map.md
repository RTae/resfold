# Keep a US-align chain pair only when its residues agree

Directive: In the chain map that feeds lDDT, release a US-align chain pair only when its residues differ in name and its sequence identity is below 0.9. Give the freed reference chain the best chain of the same sequence through the existing search. Keep the pair when no such chain exists, so a true sequence mismatch still stops the run.

- The cause sits in `complete_chain_map` in `score_structures.py` (:317-324). It keeps every US-align pair and never compares sequences, so lDDT compares unlike residues and the safety check fires.
- Diagnose before you change code. List each sample whose map crosses entities. Compare its TM-score under US-align's own map with its TM-score under the same-entity map (`-chainmap`). If the two differ by no more than the target's seed floor, only the lDDT map is affected.
- Keep the CSV columns unchanged. The merge refuses a changed header.
- Replay every row that already scored with the fixed code, in a detached worktree at the pushed commit. The files must match byte for byte before any rescore.
- Rule 3 (interface ligand scoring) already drops entity-crossing pairs, so it needs no change.
- Never force a score past the safety check. If it still fires after the fix, report the sample.
- Keep US-align's TM-score for a crossed sample. Only the lDDT map changes. Name the sample in the note's Limits when its TM-score differs from the same-entity TM-score by more than the seed floor (a real entity swap, such as 22QV seed 5 at TM 0.9695 against 0.6426 same-entity).
- Prove byte identity without a rerun first: replay the lDDT step on the recorded US-align output and compare with the stored rows. Then run one real end-to-end rerun on a few files to confirm the replay.
- The identity test can disagree with the entity groups. A short reference chain can read identity 1.0 against a long chain of another entity (seen on 9MUW and 9RVY). Check the rows for residue-name mismatches after any change to the pairing.
