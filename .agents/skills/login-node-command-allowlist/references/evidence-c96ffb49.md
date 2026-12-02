+  script. On fuse0, `uv` may also build a Python environment (`uv venv`, `uv sync`, `uv pip install`), with its
+  cache off `/home`. Run every other task that computes as a Slurm job, for example a collection, a scoring step
+  or a test. Commit 6385134f4 "docs: let uv build Python environments on fuse0", pushed to main, 1 file changed, 4 insertions(+), 3 deletions(-) in CLAUDE.md.