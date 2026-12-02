---
name: stack-switch-pairs-results
description: Use when migrating CUDA, torch or Triton on fuse or ja.
---

# Pair every result with one CUDA, torch and Triton stack

Before a cluster's CUDA, torch or Triton version changes, list every result that the switch would mix with the old stack. Keep each comparison on one stack. When a switch falls between two arms of one comparison, rerun the control arm on the new stack.

- Record the CUDA runtime, torch, Triton and cuBLAS versions in each run's record, so every number names its stack.
- Print the loaded CUDA in the log of the GPU test job before its tests run. Print the spack CUDA variable and the path of `nvcc`, so the log proves which stack ran. Read that line in the first job after a switch, before you trust its results.
- After a switch, check bit identity of store against recompute on the new stack, then run the parity tests, before any timing.
- Time one control run on the new stack before a ratio uses it.
- Keep the old environment on disk until the owner retires it.
- Finish every open paired comparison on the old stack before a migration starts. When no run is open on the old stack, the switch needs no control rerun. Owner, 2026-11-01 (76 a): with no benchmark run on the old CUDA, the cluster does not keep two CUDA versions, one for the job and one for its profilers. Move the job to the newest spack CUDA the tools load, and keep an older CUDA only with a recorded reason. It needs the bit-identity and parity checks on each card type the new stack serves, and the new stack's versions in every record. A queued job keeps the stack of the checkout it names, so a pull to main does not change it. Owner, 2026-10-22: "let's do after row 27 check". Newest spack CUDA serves the tools that spack loads, such as ncu and nvcc. A PyTorch wheel still follows the wheel index, so torch 2.14 keeps its CUDA 13 build on a cluster that has no cu129 or cu124 wheel.
- Build the new environment as a committed Slurm CPU job on the data disk, with the Tsinghua mirror through the installer's `*_PYPI_INDEX`.
- Read the torch wheel index for each CUDA tag (cu129, cu128, cu126, cu124) before you name a target. A spack CUDA with no wheel for the torch version in use cannot build that stack. On 2026-10-22 torch 2.14 had no cu128 or cu129 wheel, cu129 stopped at torch 2.13.0 (Triton 3.7.1), and cu124 stopped at torch 2.6.0.
- Keep the torch CUDA build that the code runs today unless a needed tool ships only for another CUDA, or the driver drops the current one. On 2026-10-22 the owner first asked for each cluster's newest spack CUDA even with an older torch, then dropped that migration (decision 104 a) once spack's ncu 2025.2 read every counter from the CUDA 13 build. Spack's newest CUDA serves the tools it loads (ncu, nsys, nvcc) beside the CUDA 13 torch build.
- Before any proposal to switch, name the torch and Triton versions that the target forces and what the switch rebuilds. A Triton change rebuilds every kernel of ours, so it needs more reruns than a change of torch's CUDA alone, and an environment pinned to one CUDA (such as a cu13 kernel wheel) needs its own rebuild.
- Key every compile cache by the environment that built it. When the Python environment is set, point `TRITON_CACHE_DIR` at a folder named for that environment, and use the shared folder only when no environment is set. One stack then never reuses another stack's compiled kernels, and a run's record names the cache it used.
