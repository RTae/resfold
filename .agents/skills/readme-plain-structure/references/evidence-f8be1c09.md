3. Build official AF3's environment, as DeepMind's
   [installation guide](https://github.com/google-deepmind/alphafold3/blob/main/docs/installation.md) says. Run
   `build_data` one time only. Each run writes a new chemical component file, and a new file changes the features.
   The [how-to note](note/3-experiments/streamfold/04-how-to-reproduce.md#3-weights-and-inputs) gives the SHA-256 of
   the pinned files.

   ```bash
   (cd benchmarks-models/alphafold3 && uv venv --python 3.12 && uv sync && uv run build_data)
   ```

The README rewrite is done, 185 lines. It follows the plain structure