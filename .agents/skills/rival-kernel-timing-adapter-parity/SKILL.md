---
name: rival-kernel-timing-adapter-parity
description: Use when a rival kernel is timed through an adapter.
---
# Time a rival kernel through the path its own wrapper uses

Time a rival's operator through the same call path that the rival's own wrapper takes. Do not add a copy, a layout conversion or a dtype cast inside the timed call unless that wrapper runs it for the same input and hardware.

- Read the rival's wrapper and its layout test (`file:line`) before you write the adapter. Copy only when that test fails.
- Always copy for a generic fallback kernel, and record that the copy ran.
- Record in every row whether a copy ran, the kernel family, and the bytes copied per call.
- Check the family label against the table that assigns it. Flag a mismatch in the row instead of dropping it.
- A timing that adds traffic the rival skips biases the ratio against the rival. Name any copy that stays in the record.
- Test the copy decision for one layout that passes the test and one that fails it.
- When one job times rivals in two separate environments, such as a bundle run and a separate smoke run, put the same anchors in both. Use the yardstick's copy and one shared variant. Join the two sets of ratios only when each anchor agrees within the job's noise floor. A disagreement larger than the floor means the rivals cannot be compared across the two environments.
