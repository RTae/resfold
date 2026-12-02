A process with both a failed wait and differing calls therefore need not count as detected.
The existing tests explicitly leave wait-only, timeout-only and CUDA-error-only controls undetected
(`tests/scripts/test_cute_sm90_probe.py:1769-1809`).

Suggestion: add the overlapping-fault CPU fixture, keep the rule unchanged, and report inconclusive if the canary cannot detect the control.