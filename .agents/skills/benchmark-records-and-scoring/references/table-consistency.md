# Data table consistency: all rows use the same configuration

When you rewrite or reorganize data tables from multiple runs (memory, timing or accuracy tables), verify that every row uses the same fixed configuration before you commit.

**What to check:**
- **Memory tables:** all rows use the same allocator (for example, all expandable segments, or all default PyTorch allocator). If runs used different allocators, they are not comparable. Every peak in a memory table must name its allocator, because the same configuration with different allocators yields measurably different numbers.
- **Timing tables:** all rows measure the same GPU and link generation. Mixed GPUs give misleading speedup ratios.
- **Accuracy tables:** all rows use the same model precision, the same model weights and the same seed set.

**Counting claims:** When a sentence counts rows, such as "only three configurations fit more" or "every other run is slower", count every row of the table it names. Include reference rows outside the main set, such as an official baseline with another memory mode. Then the count holds for the whole table, not only for the rows the sentence means.

**Why it matters:** A table that mixes configurations silently breaks the comparability of its columns. For memory, a "saved" column becomes wrong if one baseline uses expandable segments and another uses the default allocator. The reader cannot tell by looking at the table.

**How to catch it:** Before the final commit, scan each table for its fixed-configuration fields (allocator, GPU, link generation, precision, weights, seeds). Verify that every row carries the same values. If not, split the table with a heading for each configuration, or rerun the outlier rows to match the rest.

**Configuration IDs across queues:** A run that appears in a new queue line must carry the same configuration ID as the table rows of the same settings. Grep the ID in the existing tables before you write the line. Two IDs for one run split one configuration across two names in the data.

**Basis value verification:** When a configuration's basis value (the fixed overhead claimed for the control, for example host-memory storage or a reserved tensor) changes, verify it by reading the code that builds that component. Trace the code paths at the commit the basis claims, with `file:line` citations. Then re-run the config script with both the old and new basis values. The affected rows must change by exactly the difference. Unchanged rows prove the basis is isolated.
