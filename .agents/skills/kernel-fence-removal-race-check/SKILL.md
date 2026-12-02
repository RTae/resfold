---
name: kernel-fence-removal-race-check
description: Use when a kernel removes a fence, barrier or membar sync.
---
# A change that removes a memory fence needs a race argument, a SASS read and a control

Directive: a change that drops a fence passes no value test. Before its job or merge, it needs three things: a written argument for the wait that replaces the fence, a SASS read that shows the removed opcodes gone and the replacing wait present, and a race trial that fails on a planted early release.

## Before the job
- Name the wait that now orders the last read before the producer's next write. Write the argument in one paragraph and name its weakest point.
- Read the compiled SASS of the changed branch. Count the removed opcodes and confirm the replacing wait still appears. A count from the PTX or a desk estimate is not a SASS read.
- Build the control first: a variant that releases the slot early on purpose. The race trial must fail on it. A trial that cannot fail on a planted bug proves nothing.
- Name the number of trial processes and the GPU in the log. Report the failure count of the change and of the control together.
- Put a padded length, such as 1,001 tokens with a tail band, into the accuracy cases before the change's first GPU job. A job that fails only at that length spends one of the loop's approved jobs.

## Keep rules
- Run the accuracy rule at a length with padded query rows, such as 1,001 tokens with 128-row bands, not only at full-band lengths. A release that passed at 512 and 4,096 tokens failed at 1,001 with differences about ten times today's. The failing band held 128 valid rows, so the early release raced in every row, not only in padded ones. Passes at other lengths are luck, not proof.
- In the argument, say whether padded rows are covered by the replacing wait. If they are not, keep the fence for those rows and release plainly only in valid rows.
- One clean run proves nothing about a race. Count failures over the whole trial.
- Before a failure is put down to padded rows, read the failing band's row mask and count its valid rows. A failing band with valid rows refutes a padded-only cause. Check the SASS order of the bias arrival against the wait that ends the product, since the compiler may place the arrival after each bias load.
- The switch stays off by default, so every existing build compiles to the same code.
- A change that fails its SASS read or its trial is reverted, and the try log says so in one line.
- A padded-row check must read every row slot's valid mask. A check that drops one slot can pass a padded band: in one candidate's CPU check, the padded-row case passed the gate that drops slot 3, and only the valid row caught the fault.
- A removed-fence try's speed is reported only after its accuracy cases read. A time ratio of 0.970 with 4 of 12 cases failing is a discard, not a gain.
- A candidate that has never compiled is "pending compile", not "passes".
- CPU lifetime models must reject early-release and arrive-before-fence mutants across valid, padded and mixed paths. Compare complete parent event traces at identical feature settings, without filtering events.
- A SASS fixture must preserve distinct load-address and barrier-slot identities. Unknown addresses, unresolved predicates, branches, dependencies or row coverage leave safety UNVERIFIED. Source order or a warpgroup fence alone does not prove that loads complete before release.
- Keep CPU fixture success, actual compilation, reviewed generated SASS and GPU race-trial acceptance as separate verdicts. A wrapper or race-summary exit of zero does not establish race safety.
- Freeze accepted detector signs before trials. Test overlapping faults: an earlier failed-wait classification can hide differing calls. A wait-only, timeout-only or CUDA-error-only control is inconclusive unless the pre-run rule explicitly accepts that sign. Do not broaden the classifier after observing results.
- Expected nonzero compile/control exits require artifact-by-artifact acceptance, not a numeric failure-count whitelist. `afterany` and holds establish ordering only. Record prerequisite acceptance before any dependent GPU submission, including a held submission; a held job does not waive admission. Inspect every exact-signature compile entry rather than trusting an aggregate feature-only `all_ok`. Freeze a manifest that matches each trial's shapes, strides, dtype, scalar arguments, orientation and tail view to its compile entry and SASS checks. Preserve old fake-argument defaults. Start position must also reproduce runtime mask semantics, not just change an entry name. Count actual entries before pricing compilation; a listing for one shape does not certify another tensor signature.
