"""Write StreamFold predictions through official AF3's post-processing.

Require matching fold input, seed, bucket, feature digest and atom layout.
The official writer ranks every sample and recomputes confidence from the
saved PAE; report its difference from the port's scores. Commands: README.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

# The script's own folder is first on sys.path, so prep_target.py imports from beside it.
from prep_target import (  # noqa: E402
    DEFAULT_AF3_REPO,
    FORMAT_VERSION,
    load_one_fold_input,
    run_alphafold_module,
    sha256,
)

# The output dictionary of the official forward (model.py:345-353): the samples, the distogram head,
# and the confidence head outputs. The embeddings are off by default (return_embeddings=False).
OFFICIAL_RESULT_KEYS = (
    "diffusion_samples", "distogram", "predicted_lddt", "predicted_experimentally_resolved", "full_pde",
    "average_pde", "full_pae", "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface",
)


def unflatten(arrays) -> dict:
    tree: dict = {}
    for key in arrays.files:
        *parents, leaf = key.split("/")
        node = tree
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = arrays[key]
    return tree


def load_example(path: Path, seed: int, fold_input_sha: str) -> dict:
    """The payload of ``prep_target.py featurise``: the example and its record."""
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("format_version") != FORMAT_VERSION:
        raise SystemExit(f"unsupported example format in {path}")
    if payload.get("seed") != seed:
        raise SystemExit(f"{path} holds seed {payload.get('seed')}, not {seed}")
    if payload.get("fold_input_sha256") != fold_input_sha:
        raise SystemExit(f"{path} was featurised from another fold input (sha256 {payload.get('fold_input_sha256')})")
    return payload


def official_result(path: Path, seed: int, fold_input_sha: str, features: dict) -> tuple[dict, dict]:
    """The official result dictionary from a fold_target.py ``.npz``, and StreamFold's own scores.

    ``features`` is the payload of ``load_example``. The ``.npz`` must come from that example:
    its record names the same fold input, seed, bucket and, when both have it, the same feature
    digest, and its atom array has the example's token and atom slots. Otherwise the gather into
    the atom layout fails, or silently builds a structure from mismatched arrays.
    """
    import json

    import numpy as np

    example = features["example"]
    record_path = path.with_suffix(".json")
    if not record_path.exists():
        raise SystemExit(f"{record_path} is missing; fold_target.py writes it after the .npz, "
                         "so that run did not end")
    record = json.loads(record_path.read_text())
    bucket = int(example["seq_mask"].shape[0])
    expected = {"fold_input_sha256": fold_input_sha, "seed": seed, "bucket": bucket}
    if record.get("features_sha256") and features.get("features_sha256"):
        expected["features_sha256"] = features["features_sha256"]
    wrong = {k: (record.get(k), v) for k, v in expected.items() if record.get(k) != v}
    if wrong:
        raise SystemExit(f"{path} was not folded from this example: "
                         + ", ".join(f"{k} {got!r}, example {want!r}" for k, (got, want) in wrong.items()))
    if record.get("positions_finite") is False:
        raise SystemExit(f"{path} holds non-finite atom positions")

    with np.load(path) as arrays:
        tree = unflatten(arrays)
    missing = [key for key in OFFICIAL_RESULT_KEYS if key not in tree]
    if missing:
        raise SystemExit(f"{path} lacks the official output keys {missing}")
    positions = tree["diffusion_samples"]["atom_positions"]
    slots = tuple(np.shape(example["pred_dense_atom_mask"]))
    if positions.shape[1:3] != slots:
        raise SystemExit(f"{path}: atom positions {positions.shape}, but the example has {slots} token and "
                         "atom slots")
    result = {key: tree[key] for key in OFFICIAL_RESULT_KEYS}
    result["__identifier__"] = tree["__identifier__"].tobytes() if "__identifier__" in tree else b""
    own = {key: tree[key] for key in ("ptm", "iptm", "ranking_confidence") if key in tree}
    return result, own


def max_abs_diff(a, b) -> float:
    import numpy as np

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if (np.isnan(a) != np.isnan(b)).any():
        return float("inf")  # NaN on one side only: ipTM of a single chain is NaN in both
    diff = np.abs(a - b)[~np.isnan(a)]
    return float(diff.max()) if diff.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--af3-repo", type=Path, default=DEFAULT_AF3_REPO)
    parser.add_argument("--fold-input", required=True, help="the staged fold input of prep_target.py stage")
    parser.add_argument("--features", required=True, help="the out-dir of prep_target.py featurise")
    parser.add_argument("--results", required=True, help="the folder of fold_target.py's .npz files")
    parser.add_argument("--output-dir", required=True, help="writes <output-dir>/<name>/, as --output_dir does")
    parser.add_argument("--seeds", type=int, nargs="+", help="a subset of the input's seeds (default: all)")
    parser.add_argument("--force", action="store_true", help="write into a non-empty <output-dir>/<name>")
    args = parser.parse_args()

    import numpy as np
    from alphafold3.model import model

    run_alphafold = run_alphafold_module(args.af3_repo)
    path = Path(args.fold_input)
    fold_input = load_one_fold_input(path)
    seeds = list(args.seeds) if args.seeds else list(fold_input.rng_seeds)
    missing = [s for s in seeds if s not in fold_input.rng_seeds]
    if missing:
        raise SystemExit(f"seeds {missing} are not in {path}")
    fold_input = dataclasses.replace(fold_input, rng_seeds=seeds)
    name = fold_input.sanitised_name()
    digest = sha256(path)
    output_dir = Path(args.output_dir) / name
    # run_alphafold.py:861-870 would switch to a timestamped folder; refuse instead, so the scorer
    # finds one layout per program and target.
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise SystemExit(f"{output_dir} is not empty; pass --force to overwrite")

    all_results = []
    for seed in seeds:
        features = load_example(Path(args.features) / f"{name}_seed-{seed}_example.pkl.zst", seed, digest)
        example = features["example"]
        result, own = official_result(Path(args.results) / f"{name}_seed-{seed}_output.npz", seed, digest,
                                      features)
        inference_results = list(model.Model.get_inference_result(batch=example, result=result,
                                                                  target_name=fold_input.name))
        meta = [r.metadata for r in inference_results]
        ranking = np.array([float(m["ranking_score"]) for m in meta])
        print(f"seed {seed}: ranking score per sample " + " ".join(f"{x:.4f}" for x in ranking)
              + f", top sample {int(np.argmax(ranking))}")
        for key, meta_key in (("ptm", "ptm"), ("iptm", "iptm"), ("ranking_confidence", "ranking_confidence")):
            if key in own:
                diff = max_abs_diff(own[key], [m[meta_key] for m in meta])
                print(f"  StreamFold {key} vs official post-processing: max abs diff {diff:.3e}")
        all_results.append(run_alphafold.ResultsForSeed(seed=seed, inference_results=inference_results,
                                                        full_fold_input=fold_input))

    run_alphafold.write_fold_input_json(fold_input, output_dir)
    run_alphafold.write_outputs(
        all_inference_results=all_results, output_dir=output_dir, job_name=name,
        compress_large_output_files=run_alphafold._COMPRESS_LARGE_OUTPUT_FILES.default,
        save_terms_of_use=run_alphafold._SAVE_TERMS_OF_USE.default)
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
