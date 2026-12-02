---
name: output-comparer-nan-exemption
description: Use when the output comparer sees NaN or inf in iptm.
---

# Only named AF3 confidence NaNs compare equal, and only at matching places

Directive: in the output comparer, a NaN or an inf never counts as equal. The one exception is a NaN at the same places on both sides of an ipTM-type score.

- Exempt names, exact match only: `iptm`, `ptm_iptm_average` and `chain_pair_iptm`. The constant `NAN_BY_DESIGN` in `benchmarks/accuracy/compare_outputs.py` holds them. Official AF3 returns NaN for these by design.
- Passes: a NaN at the same positions on both sides.
- Fails: a NaN on one side only, a NaN at different positions, any inf, and any NaN under any other key. `ptm` is not exempt. Nested keys and keys such as `foo_iptm` are not exempt.
- The key `iptm` also appears in Boltz-2 outputs (`benchmarks/run/boltz2_model.py:127`). Its exemption there is a choice. Say so in the record.
- Tests: a protein plus one ion with matching NaN passes. One-side NaN, different NaN places and an inf each fail for `chain_pair_iptm`. The strict `ptm` case stays strict. Dropping one name from `NAN_BY_DESIGN` must fail a test.
- A NaN by design is not "not finite". A row whose NaN is exempt and has no NaN mismatch is skipped in the non-finite count and in the value message. Test a protein plus an ion with one finite difference, so the message does not name `chain_pair_iptm` as not finite.
- Name matching is exact. Add rows for lookalike keys such as `foo_iptm` and `x/iptm`, and require each to read non-finite. A suffix test such as `endswith` lets such mutants survive unless these rows exist.
- Boltz-2's `iptm` is exempt by name but is never NaN by design (`src/models/boltz2/heads.py:166`). A NaN there still fails through `confidence_score`. Say so beside the constant.
- In `benchmarks/run/streamfold_run.py`, a `--same-bits-as` record never says "fit" for a non-finite array outside this exemption.
- The comparer's rows carry a `nan_by_design` column as their last field. Every reader of those rows must accept it. After any column change, rerun each reader, such as `collect_onoff` and `commit_bits.sh`, because the old reader form breaks on the new row.
