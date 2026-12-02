---
name: novelty-and-prior-art-audit
description: Use when auditing whether a systems or scientific-ML research idea is novel, distinguishing it from adjacent LLM or diffusion systems, separating scientific findings from patch engineering, or checking rival-paper claims in design notes and comparison tables.
---

# Novelty and Prior-Art Audit (CCF-A Systems + Scientific ML)

Use this workflow alongside `deep-research`, `systems-paper-profile`, and `bib-verify` whenever checking novelty, drafting a Related Work / "Why prior work does not transfer" section, or stress-testing a paper story against hostile CCF-A systems reviewers.

## 1. Three-Stream + Adversarial Search Protocol

Build a search matrix covering four explicit query families so confirmation bias cannot hide prior art:

1. **Stream A — Adjacent ML systems (LLMs, MoE, KV/weight offload, progressive/split precision):** Query both general terms (`split-mantissa`, `residual offload`, `progressive quantization`, `nested bit-plane`, `selective precision streaming`) and known flagship lineages (`Any-Precision LLM`, `DecDEC`, `StrataFlux`, `BitStack`, `ShadowKV`, `InfiniGen`, `KVQuant`, `KIVI`, `Quest`, `FlexGen`).
2. **Stream B — Target scientific domain (biomolecular folding, pair representations, kernels, protein quantization):** Query architecture, memory/offload, kernel, and quantization lines (`AlphaFold 2/3`, `Boltz-2`, `OpenFold 3`, `Protenix`, `LMI4Boltz`, `LightNobel`, `PTQ4Protein`, `MegaFold`, `TurboPairFormer`, `FlashBias`, `Pairmixer`, `Blitz`, `DCFold`, `FastFold`, `AutoChunk`, `ScaleFold`).
3. **Stream C — Adjacent generative/hardware/validation foundations:** Cover diffusion quantization/offload (`SVDQuant`, `QuaRTZ`, `TR-DQ`, weight-streaming), hardware microscaling formats (`OCP MX`, `MXFP8/MXFP4`, `NVFP4`), and physical-validity benchmarks (`MolProbity`, `PoseBusters`).
4. **Stream D — Adversarial counter-evidence queries:** Explicitly search for the *exact intersection* you hope is empty (e.g., `"2D" "attention bias" OR "pair representation" quantization offload softmax GPU CPU`, `"3D" "contact" sparse offload AlphaFold`, `"covalent" "bond length" quantization protein`). Report every near-miss honestly.

## 2. Deterministic Citation Gate (`bib_verify.py`)

Never cite from model memory:
1. Run `python3 ~/.gemini/config/skills/bib-verify/scripts/bib_verify.py fetch` (`--doi`, `--arxiv`, or `--query`) for every candidate paper.
2. Inspect every returned entry — verify authors, title, year, and venue match the intended paper (reject ResearchGate or wrong-title matches).
3. Upgrade preprints to published peer-reviewed DOIs whenever CrossRef or Semantic Scholar reports a published conference/journal version (`PPoPP`, `OSDI`, `ISCA`, `DAC`, `NeurIPS`, `ICML`, `ICLR`, `ISC`, `BIBM`, `Nature`, etc.).
4. Run `bib_verify.py check <file>.bib --json <audit>.json` and require **exit code 0** (`0 MISMATCH`, `0 NOT_FOUND`, `0 STRUCT_ERROR`). Any unconfirmable paper is dropped (`gray zone = FAIL`).

## 3. Primary-Source Mechanism Audit (Anti-Strawman Check)

Before writing a "Why prior work does not transfer" section or drawing a comparison table/figure, verify each closest rival on six concrete axes from primary text (not guesses):

| Axis | Question to verify from primary source |
| --- | --- |
| **Target tensor & scaling** | Static weights, append-only 1D cache (`O(N)`), or mutable/static 2D grid (`O(N^2)`)? |
| **Mutability & traffic direction** | Read-only `H2D` only, or read-write bidirectional `H2D + D2H` across nonlinear iterations? |
| **Precision grid** | Symmetric zero-centered, non-uniform LUT, microscaled FP, or asymmetric peak-anchored? |
| **Selection mechanism** | Activation outliers (`|x|`), 1D token locality/recency, low-rank keys, or physical 3D spatial geometry + noise schedule? |
| **Fusion & math linearity** | Post-compute linear merge (e.g., GPU residual GEMV + `atomicAdd`), or nonlinear pre-softmax register fusion before `exp()`? |
| **Hardware / retraining cost** | Off-the-shelf GPU with released weights, custom ASIC silicon, or model retraining/distillation? |

**Action on mismatch:** If any existing concept note or figure misstates a rival mechanism (for example, attributing GPU zero-copy `atomicAdd` to CPU compute), flag `file:line` immediately and fix both prose and figure before claiming novelty.

## 4. Finding-vs-Patch & Hostile-PC Stress Test

Answer these four questions explicitly in every audit output:

1. **Strongest counter-argument (steel-man):** Write the toughest CCF-A reviewer objection verbatim (*"Isn't this just [Closest Rival] applied to [Our Workload]?"*).
2. **Exact structural breakdown of naive transfer:** Show which specific mathematical, physical, or memory-hierarchy invariants break when applying the closest rival directly (supported by primary-source mechanics and measured evidence).
3. **Generalizable finding vs patch engineering:** Separate domain-level principles (scaling laws like `O(1/N)` steric packing, nonlinear fusion requirements, metric blindness where global `TM-score` hides covalent-bond breakage) from implementation heuristics (fixed pass thresholds or one-card tuning). Flag any remaining heuristic openly as an open gap to eliminate.
4. **Honest scope limits and Unresolved section:** State clearly what was verified from full text vs abstracts/summaries, list conflicting findings or unverified rival details in a brief `Unresolved` section, and state what empirical gates (multi-seed targets, real whole-model hardware peaks) still remain open.
