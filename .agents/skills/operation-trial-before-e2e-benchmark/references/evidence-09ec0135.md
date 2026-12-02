The L2 read calls are too short to time (`matmul_rates.py:409-424` and `:664`).
- With 8 passes, one call lasts 34 to 121 µs at 2,048 and 3,072 tokens.
- Each repeat syncs (`cuda_timing.py:19`), so the event pair also times the Triton launch.
- Nothing measures that launch cost on fuse3. At 5 to 20 µs, the 2,048 row reads 0.63 to 0.92 of the true rate and the 3,072 row 0.79 to 0.96.
- Fix: scale the passes for each case so that one call moves at least 4 GB (about 1 ms). Add a CPU test of the bytes.
...
- nsys has not traced this chip yet. A capture with no kernels still records `fit`, and the job then runs the other two shares (`card_profile.sh:276-281`).