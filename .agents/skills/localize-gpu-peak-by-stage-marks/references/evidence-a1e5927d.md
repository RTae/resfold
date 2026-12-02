1. **`gpu_checks.md:72-77` (the acceptance rule for row 1).** The rule can reject a correct row, and it accepts a trunk fall of any size.
     - Evidence: `Phases.start` resets the peaks (`benchmarks/run/official_model.py:359`, at `:444`). That happens before the sampler empties the cache (`src/models/af3/diffusion.py:1221-1224`). So the diffusion phase's reserved peak can carry the trunk's leftover memory and fall with it.
     - Fix:
       - every allocated peak outside the trunk must stay equal;
       - the trunk's allocated peak may fall by 0 to two BF16 `[1024,N,64]` copies: at most 0.25 GiB at 1,024 and 0.5 GiB at 2,048;
       - the diffusion phase's reserved peak may fall by no more than the trunk's reserved fall;
       - any other change is a finding to read.