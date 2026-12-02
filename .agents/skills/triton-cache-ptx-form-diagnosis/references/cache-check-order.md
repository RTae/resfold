# Order of the cache check

1. Read the failing job's record first. It names the commit, the card bus and the Python. Its cache label comes from the job script.
2. List the cache folder, then size the compiler folder. An empty or missing cache ends the check, and the job's text output is the next source.
3. Copy the folder into scratch and run the sort script on the copy.
4. Compare the failing group with the passing group. Check the pointer form, the warp count, the row count and the length divisibility, one at a time.
5. Only then plan a GPU rerun, with a short time limit. The rerun reads its own cache, so keep the failed run's cache intact.

The LOG2E constant is `0f3FB8AA3B` in float32. Name it by its value, not by its source name, when you grep PTX.
