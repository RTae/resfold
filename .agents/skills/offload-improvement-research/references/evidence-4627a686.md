user: do we have a msurement to compare prefetch and withour prefetch ?
assistant: **No.** Our offload has prefetched one band ahead since it was first built, and no run has ever turned that off. So we have no prefetch-on against prefetch-off measurement.

What we do have:
- **Offload against no offload, on the H100 at 8,192 tokens:** the trunk's offload adds 78.4 s, 4.35% of the run.
...
The A100 test you approved (781 a) compares prefetch depths 1, 2 and 3, but not 0. Adding depth 0, prefetch off, would show how much the existing prefetch already hides.