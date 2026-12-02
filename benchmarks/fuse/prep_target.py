"""Stage and featurize AF3 fold inputs using the official pipeline on the CPU.

Staged inputs inline MSAs/templates. Batch files contain numeric arrays; example
files also retain layouts for the official writer. Digests cover dtype, shape
and bytes in key order. Existing arrays must match a repeated featurization.
Extra buckets are checked on real entries before writing because MSA pairing
can reorder rows. Zero padding is a distinct path: new atom subsets stay empty.
No model runs or weights are read. Commands and options are in README.md.
"""

from __future__ import annotations

import os

# The featuriser imports JAX. A GPU is never needed here, so never take one.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

DEFAULT_AF3_REPO = Path(os.environ.get("AF3_REPO", "/home/tae/boltz-cp/benchmarks-models/alphafold3"))
FORMAT_VERSION = 1


def run_alphafold_module(af3_repo: Path):
    """``run_alphafold.py`` of the checkout, imported as a module for its flag defaults and writers.

    Importing it defines the absl flags without parsing them, so only ``.default`` is read. The
    import writes no bytecode into the checkout.
    """
    sys.dont_write_bytecode = True
    if str(af3_repo) not in sys.path:
        sys.path.insert(0, str(af3_repo))
    import run_alphafold

    return run_alphafold


def af3_revision(af3_repo: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(af3_repo), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batch_digests(batch) -> dict[str, str]:
    """``{key: sha256}`` of each array, over its dtype, its shape and its bytes."""
    import numpy as np

    out = {}
    for key, value in batch.items():
        array = np.ascontiguousarray(value)
        digest = hashlib.sha256(f"{array.dtype.str} {array.shape}\n".encode())
        digest.update(array.tobytes())
        out[key] = digest.hexdigest()
    return out


def features_digest(digests: dict[str, str]) -> str:
    """One digest over the per-array digests, in key order."""
    return hashlib.sha256("".join(f"{k} {digests[k]}\n" for k in sorted(digests)).encode()).hexdigest()


def differing(old: dict[str, str], new: dict[str, str]) -> list[str]:
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def load_one_fold_input(path: Path):
    from alphafold3.common import folding_input

    inputs = list(folding_input.load_fold_inputs_from_path(path))
    if len(inputs) != 1:
        raise ValueError(f"{path} holds {len(inputs)} fold inputs, the gate needs exactly one")
    return inputs[0]


def featurise_args(run_alphafold, extra_bucket: int | None = None) -> dict:
    """The featuriser arguments ``run_alphafold.main`` passes when no flag is given. ``extra_bucket`` adds one
    bucket after the official ones. The pipeline takes the first bucket that holds the tokens (``bisect_left``,
    ``pipeline.py:58-71``), so a run adds one bucket only: a second one would never be taken."""
    buckets = tuple(int(b) for b in run_alphafold._BUCKETS.default)
    if extra_bucket is not None:
        if extra_bucket <= buckets[-1]:
            raise SystemExit(f"--extra-bucket {extra_bucket} must exceed the last official bucket {buckets[-1]}")
        buckets += (extra_bucket,)
    return {
        "buckets": buckets,
        "ref_max_modified_date": dt.date.fromisoformat(run_alphafold._MAX_TEMPLATE_DATE.default),
        "conformer_max_iterations": run_alphafold._CONFORMER_MAX_ITERATIONS.default,
        "resolve_msa_overlaps": run_alphafold._RESOLVE_MSA_OVERLAPS.default,
        "fix_standalone_glycans": run_alphafold._FIX_STANDALONE_GLYCANS.default,
    }


# The fixed axes of an official batch: atoms per token (pipeline.py:141), the atom subsets' queries and keys
# (features.py:1909-2050), the template count, the chain padding (pipeline.py:142) and the MSA crop (pipeline.py:146).
# A bucket whose sizes meet one of them is refused: the check could not tell a fixed axis from a grown one.
FIXED_AXES = (4, 24, 32, 128, 1000, 16384)


def bucket_sizes(bucket: int) -> tuple[int, int, int, int]:
    """The four axis sizes that a bucket sets: tokens, flat atoms (tokens x 24, up to a multiple of 32,
    ``pipeline.py:280-285``), atom subsets of 32 queries and ligand-ligand bonds (tokens x 10, ``features.py:1318``)."""
    atoms = -(-bucket * 24 // 32) * 32
    sizes = (bucket, atoms, atoms // 32, bucket * 10)
    if len(set(sizes)) < 4 or set(sizes) & set(FIXED_AXES):
        raise SystemExit(f"bucket {bucket} gives the axis sizes {sizes}, which meet each other or a fixed axis "
                         f"{FIXED_AXES}; the check cannot tell the axes apart")
    return sizes


# The gathers of the atom modules (features.py:1909-2050, src/models/af3/features.py:252-256) and the source layout of
# each. Their layouts take the bucket's sizes. The other gathers read a layout of the real tokens, or of the bucket
# when a target has no such bond (features.py:1199-1208).
PADDED_LAYOUTS = {
    "token_atoms_to_queries": "token_atoms",
    "tokens_to_queries": "tokens",
    "tokens_to_keys": "tokens",
    "queries_to_keys": "queries",
    "queries_to_token_atoms": "queries",
}


def mapped_shape(value, grow, num_tokens, padded):
    """The ``:input_shape`` array ``value`` at the new sizes. A ``padded`` layout maps every size. Another layout keeps
    a size equal to the real tokens, as the featuriser keeps it, and maps a bucket size."""
    import numpy as np

    value = np.asarray(value)
    out = [grow.get(int(v), int(v)) if padded or int(v) != num_tokens else int(v) for v in value.ravel()]
    return np.asarray(out, value.dtype).reshape(value.shape)


def real_entries(batch, prefix):
    """The entries of the gather ``prefix`` that read a real source slot: the mask is set, and the slot holds a
    real token atom (``pred_dense_atom_mask``), a real token (``seq_mask``) or one of the real flat atoms, which
    come first (``src/models/af3/features.py:290-292``). Each padding entry reads the last slot with the padding
    identifier (:208-230), or the token of that slot with the mask unset (:314-317), so its index moves with the
    bucket. ``None`` when the batch lacks a mask."""
    import numpy as np

    if "pred_dense_atom_mask" not in batch or "seq_mask" not in batch:
        return None
    dense = np.asarray(batch["pred_dense_atom_mask"]).astype(bool).ravel()
    idxs = np.asarray(batch[f"{prefix}:gather_idxs"])
    mask = np.asarray(batch[f"{prefix}:gather_mask"]).astype(bool)
    kind = PADDED_LAYOUTS[prefix]
    if kind == "token_atoms":
        source = dense
    elif kind == "tokens":
        source = np.asarray(batch["seq_mask"]).astype(bool).ravel()
    else:
        source = np.arange(int(np.prod(np.asarray(batch[f"{prefix}:input_shape"])))) < int(dense.sum())
    return mask & np.take(source, idxs, mode="clip")


def compare_on_real_tokens(old, new, old_sizes, new_sizes) -> list[str]:
    """The differences between batch ``new``, at a larger bucket, and batch ``old`` on the real tokens, one
    ``"key: reason"`` per array, sorted by key. Empty when ``new`` holds every array of ``old`` with its dtype, each
    axis is equal or grew from one of ``old_sizes`` to the matching one of ``new_sizes``, and the slice of ``new`` to
    ``old``'s shape equals ``old``. A ``:input_shape`` array holds a layout's shape, so its values must map from
    ``old_sizes`` to ``new_sizes`` (``mapped_shape``). A gather of the atom modules is compared on its real entries
    (``real_entries``): both batches must mark the same entries real, with the same indices."""
    import numpy as np

    grow = dict(zip(old_sizes, new_sizes, strict=True))
    num_tokens = int(np.asarray(old["seq_mask"]).sum()) if "seq_mask" in old else None
    problems = []
    for key in sorted(set(old) | set(new)):
        if key not in new or key not in old:
            problems.append(f"{key}: only in the {'original' if key in old else 'new'} batch")
            continue
        a, b = np.asarray(old[key]), np.asarray(new[key])
        if a.dtype != b.dtype or a.ndim != b.ndim:
            problems.append(f"{key}: {a.dtype} {a.shape} became {b.dtype} {b.shape}")
            continue
        if any(m != n and grow.get(m) != n for m, n in zip(a.shape, b.shape)):
            problems.append(f"{key}: the shape {a.shape} became {b.shape}, not the sizes {old_sizes} -> {new_sizes}")
            continue
        prefix, _, part_name = key.rpartition(":")
        if part_name == "input_shape":
            want = mapped_shape(a, grow, num_tokens, prefix in PADDED_LAYOUTS)
            # With as many real tokens as the bucket, a layout of the real tokens and one of the bucket hold the
            # same size, so either map is right.
            either = mapped_shape(a, grow, num_tokens, True)
            if not (np.array_equal(b, want) or (prefix not in PADDED_LAYOUTS and np.array_equal(b, either))):
                problems.append(f"{key}: holds {b.tolist()}, not {want.tolist()}")
            continue
        part = b[tuple(slice(0, m) for m in a.shape)]
        if prefix in PADDED_LAYOUTS and part_name in ("gather_idxs", "gather_mask"):
            real_old, real_new = real_entries(old, prefix), real_entries(new, prefix)
            if real_old is None or real_new is None:
                problems.append(f"{key}: needs pred_dense_atom_mask and seq_mask in both batches")
                continue
            real_new = real_new[tuple(slice(0, m) for m in a.shape)]
            if not np.array_equal(real_old, real_new):
                problems.append(f"{key}: {int((real_old != real_new).sum())} entries are real in one batch only")
            elif not np.array_equal(part[real_old], a[real_old]):
                problems.append(f"{key}: differs on the real entries of the original's shape {a.shape}")
            continue
        if not np.array_equal(part, a, equal_nan=a.dtype.kind in "fc"):
            problems.append(f"{key}: differs on the original's shape {a.shape}")
    return problems


def load_payload(path: Path) -> dict:
    import zstandard

    with zstandard.open(path, "rb") as handle:
        return pickle.load(handle)


def describe(fold_input) -> list[str]:
    lines = [f"name {fold_input.name!r} (files: {fold_input.sanitised_name()}), seeds {list(fold_input.rng_seeds)}"]
    for chain in fold_input.chains:
        kind = type(chain).__name__
        seq = getattr(chain, "sequence", None)
        length = len(seq) if seq is not None else len(getattr(chain, "ccd_ids", []) or [])
        extra = ""
        unpaired = getattr(chain, "unpaired_msa", None)
        if unpaired is not None:
            rows = sum(1 for line in unpaired.splitlines() if line.startswith(">"))
            paired = getattr(chain, "paired_msa", None) or ""
            paired_rows = sum(1 for line in paired.splitlines() if line.startswith(">"))
            templates = getattr(chain, "templates", None)
            extra = (f", unpaired MSA {rows} rows, paired MSA {paired_rows} rows, "
                     f"{len(templates) if templates is not None else 'no'} templates")
        lines.append(f"  chain {chain.id}: {kind}, length {length}{extra}")
    return lines


def stage(args) -> None:
    from alphafold3.common import folding_input
    from alphafold3.data import featurisation

    run_alphafold_module(args.af3_repo)  # fail here, not in the job, if the checkout is broken
    fold_input = load_one_fold_input(Path(args.fold_input))
    fold_input = dataclasses.replace(fold_input, rng_seeds=list(args.seeds))
    # --norun_data_pipeline needs every protein chain's MSAs and templates in the JSON
    # (featurisation.py:33-44). Check on the CPU before a GPU job finds out.
    featurisation.validate_fold_input(fold_input)
    text = fold_input.to_json()
    out = Path(args.out)
    if out.exists():
        if out.read_text() != text:
            raise SystemExit(f"{out} exists with other content. Official AF3 may have read it; "
                             "remove it only if no run used it.")
        print(f"exists, same content: {out}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        # A name per process: two jobs may stage the same input at once, and each renames its own
        # file. The rename is atomic, and both write the same text.
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
        print(f"wrote {out}")
    # The copy must read back to itself, so the two programs cannot see different inputs.
    again = folding_input.Input.from_json(out.read_text(), out)
    if again.to_json() != text:
        raise SystemExit(f"{out} does not read back to the same fold input")
    for line in describe(again):
        print(line)
    print(f"sha256 {sha256(out)}")


def featurise(args) -> None:
    import jax
    import numpy as np
    import zstandard
    from alphafold3.constants import chemical_components
    from alphafold3.data import featurisation
    from alphafold3.model.components import utils

    if jax.default_backend() != "cpu":
        raise SystemExit("featurise must run with JAX_PLATFORMS=cpu; it must not take a GPU")
    run_alphafold = run_alphafold_module(args.af3_repo)
    path = Path(args.fold_input)
    fold_input = load_one_fold_input(path)
    seeds = list(args.seeds) if args.seeds else list(fold_input.rng_seeds)
    missing = [s for s in seeds if s not in fold_input.rng_seeds]
    if missing:
        raise SystemExit(f"seeds {missing} are not in {path} (seeds {list(fold_input.rng_seeds)})")
    fold_input = dataclasses.replace(fold_input, rng_seeds=seeds)
    name = args.name or fold_input.sanitised_name()
    kwargs = featurise_args(run_alphafold, args.extra_bucket)
    original = None
    if args.against:
        original = load_payload(Path(args.against))
        if original.get("seed") != seeds[0]:
            raise SystemExit(f"{args.against} holds seed {original.get('seed')}, not seed {seeds[0]}")
    revision = af3_revision(args.af3_repo)
    digest = sha256(path)
    if original is not None and original.get("fold_input_sha256") != digest:
        raise SystemExit(f"{args.against} was featurised from another fold input (sha256 "
                         f"{original.get('fold_input_sha256')}, {path} has {digest})")
    for line in describe(fold_input):
        print(line)
    print("featurise_input arguments:", {k: str(v) for k, v in kwargs.items()})

    started = time.perf_counter()
    ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)  # run_alphafold.py:585
    examples = featurisation.featurise_input(fold_input=fold_input, ccd=ccd, verbose=True, **kwargs)
    print(f"featurised {len(examples)} seed(s) in {time.perf_counter() - started:.1f} s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "format_version": FORMAT_VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "af3_revision": revision,
        "feature_profile": "fold_input",
        "fold_input": str(path.resolve()),
        "fold_input_sha256": digest,
        "name": name,
        "featurise_args": {k: str(v) for k, v in kwargs.items()},
    }
    if args.extra_bucket is not None:
        common.update(extra_bucket=args.extra_bucket, padding="featurised",
                      against=str(Path(args.against).resolve()),
                      against_features_sha256=original.get("features_sha256"))
    for seed, example in zip(seeds, examples, strict=True):
        batch = utils.remove_invalidly_typed_feats(example)
        digests = batch_digests(batch)
        bucket = int(example["seq_mask"].shape[0])
        num_tokens = int(np.asarray(example["seq_length"]))
        shapes = {key: [int(x) for x in value.shape] for key, value in batch.items()}
        meta = {**common, "seed": int(seed), "seq_len": bucket, "num_tokens": num_tokens,
                "batch_sha256": digests, "features_sha256": features_digest(digests)}
        if original is not None:
            if bucket != args.extra_bucket:
                raise SystemExit(f"seed {seed} padded to bucket {bucket}, not --extra-bucket {args.extra_bucket}: "
                                 f"its {num_tokens} tokens fit an official bucket")
            problems = compare_on_real_tokens(original["batch"], batch, bucket_sizes(int(original["seq_len"])),
                                              bucket_sizes(bucket))
            if problems:
                raise SystemExit(f"the batch at bucket {bucket} differs from {args.against} in {len(problems)} "
                                 f"arrays, so no file is written:\n  " + "\n  ".join(problems[:12])
                                 + ("\n  ..." if len(problems) > 12 else "")
                                 + "\nPad the original instead (prep_target.py pad).")
            print(f"the batch at bucket {bucket} equals {args.against} on the real tokens in every array")
        written = []
        for kind, payload in (("batch", {**meta, "feature_shapes": shapes, "batch": batch}),
                              ("example", {**meta, "example": dict(example)})):
            target = out_dir / f"{name}_seed-{seed}_{kind}.pkl.zst"
            if target.exists():
                check_existing(target, kind, digest, digests, utils)
                print(f"exists, same features: {target}")
                continue
            tmp = target.with_suffix(target.suffix + ".tmp")
            with zstandard.open(tmp, "wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            if target.exists():  # a second featuriser wrote it meanwhile; keep the first file
                tmp.unlink()
                raise SystemExit(f"{target} appeared while this featuriser ran; run one featuriser at a time")
            tmp.replace(target)
            written.append(target)
            if kind == "example":
                # The example must unpickle, or write_mmcif.py fails after the GPU time is spent.
                with zstandard.open(target, "rb") as handle:
                    back = pickle.load(handle)["example"]
                if set(back) != set(example):
                    raise SystemExit(f"{target} did not read back with the same keys")
        print(json.dumps({"seed": int(seed), "tokens": num_tokens, "bucket": bucket,
                          "extra_bucket": args.extra_bucket, "against_features_sha256": meta.get("against_features_sha256"),
                          "msa_rows_padded": int(batch["msa"].shape[0]),
                          "atoms": int(np.asarray(example["pred_dense_atom_mask"]).sum()),
                          "features_sha256": meta["features_sha256"],
                          "written": [str(t) for t in written]}))


def pad_batch(batch, old_sizes, new_sizes):
    """The arrays of ``batch`` padded with zeros from ``old_sizes`` to ``new_sizes`` on every axis of those sizes, and
    each ``:input_shape`` array mapped to the new sizes (``mapped_shape``). With as many real tokens as the bucket, a
    bond layout of the bucket keeps the old size, where a featurisation would grow it. The model reads only the
    number of its sizes (``src/models/af3/features.py:172``)."""
    import numpy as np

    grow = dict(zip(old_sizes, new_sizes, strict=True))
    num_tokens = int(np.asarray(batch["seq_mask"]).sum()) if "seq_mask" in batch else None
    out = {}
    for key, value in batch.items():
        array = np.asarray(value)
        if key.endswith(":input_shape"):
            out[key] = mapped_shape(array, grow, num_tokens, key.rpartition(":")[0] in PADDED_LAYOUTS)
        elif array.ndim == 0:
            out[key] = array
        else:
            out[key] = np.pad(array, [(0, grow.get(m, m) - m) for m in array.shape])
    return out


def write_payload(target: Path, payload: dict) -> None:
    import zstandard

    if target.exists():
        raise SystemExit(f"{target} exists; it is kept as it is")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with zstandard.open(tmp, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if target.exists():
        tmp.unlink()
        raise SystemExit(f"{target} appeared while this run wrote it; it is kept as it is")
    tmp.replace(target)


def checked_original(path: Path) -> dict:
    """A batch file whose arrays still match its recorded digests."""
    payload = load_payload(path)
    if payload.get("batch_sha256") not in (None, batch_digests(payload["batch"])):
        raise SystemExit(f"{path} does not match its own recorded digests: the file is damaged")
    return payload


def pad(args) -> None:
    source = Path(args.batch)
    original = checked_original(source)
    old_bucket = int(original["seq_len"])
    if args.bucket <= old_bucket:
        raise SystemExit(f"--bucket {args.bucket} must exceed the batch's bucket {old_bucket}")
    old_sizes, new_sizes = bucket_sizes(old_bucket), bucket_sizes(args.bucket)
    batch = pad_batch(original["batch"], old_sizes, new_sizes)
    problems = compare_on_real_tokens(original["batch"], batch, old_sizes, new_sizes)
    if problems:   # the padding must pass the check of a featurisation
        raise SystemExit("the padded batch fails the check:\n  " + "\n  ".join(problems[:12]))
    digests = batch_digests(batch)
    keep = {k: v for k, v in original.items() if k not in ("batch", "feature_shapes", "batch_sha256",
                                                            "features_sha256", "created_utc", "name", "seq_len")}
    payload = {**keep, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "name": args.name,
               "seq_len": args.bucket, "padding": "zeros",
               "padded_from": {"file": str(source.resolve()), "file_sha256": sha256(source), "seq_len": old_bucket,
                               "features_sha256": original.get("features_sha256")},
               "batch_sha256": digests, "features_sha256": features_digest(digests),
               "feature_shapes": {k: [int(x) for x in v.shape] for k, v in batch.items()}, "batch": batch}
    target = Path(args.out_dir) / f"{args.name}_seed-{original['seed']}_batch.pkl.zst"
    write_payload(target, payload)
    print(json.dumps({"seed": original["seed"], "tokens": original.get("num_tokens"), "bucket": args.bucket,
                      "padding": "zeros", "padded_from_features_sha256": original.get("features_sha256"),
                      "features_sha256": payload["features_sha256"], "file_sha256": sha256(target),
                      "written": [str(target)]}))


def check(args) -> None:
    new, old = checked_original(Path(args.batch)), checked_original(Path(args.against))
    problems = compare_on_real_tokens(old["batch"], new["batch"], bucket_sizes(int(old["seq_len"])),
                                      bucket_sizes(int(new["seq_len"])))
    print(f"original {args.against}: seq_len {old['seq_len']}, features_sha256 {old.get('features_sha256')}")
    print(f"new      {args.batch}: seq_len {new['seq_len']}, features_sha256 {new.get('features_sha256')}")
    if problems:
        print(f"FAIL: {len(problems)} arrays differ on the real tokens:")
        for line in problems:
            print(f"  {line}")
        raise SystemExit(1)
    print(f"every array of the new batch equals the original on the real tokens ({len(old['batch'])} arrays)")


def describe_batch(args) -> None:
    path = Path(args.batch)
    payload = load_payload(path)
    recomputed = features_digest(batch_digests(payload["batch"]))
    fields = {"name": payload.get("name"), "seed": payload.get("seed"), "seq_len": payload.get("seq_len"),
              "num_tokens": payload.get("num_tokens"), "padding": payload.get("padding", "none"),
              "extra_bucket": payload.get("extra_bucket"),
              "padded_from": (payload.get("padded_from") or {}).get("file"),
              "buckets": (payload.get("featurise_args") or {}).get("buckets"),
              "fold_input_sha256": payload.get("fold_input_sha256"),
              "features_sha256": payload.get("features_sha256"), "features_sha256_recomputed": recomputed,
              "file_sha256": sha256(path)}
    for key, value in fields.items():
        print(f"{key} {value}")


def check_existing(path: Path, kind: str, fold_input_sha: str, digests: dict[str, str], utils) -> None:
    """Stop unless ``path`` holds the arrays this featurisation produced, from the same fold input."""
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("fold_input_sha256") != fold_input_sha:
        raise SystemExit(f"{path} was featurised from another fold input (sha256 "
                         f"{payload.get('fold_input_sha256')}, now {fold_input_sha}). It is kept as it is.")
    arrays = payload["batch"] if kind == "batch" else utils.remove_invalidly_typed_feats(payload["example"])
    old = batch_digests(arrays)
    if payload.get("batch_sha256") not in (None, old):
        raise SystemExit(f"{path} does not match its own recorded digests: the file is damaged")
    changed = differing(old, digests)
    if changed:
        raise SystemExit(f"{path} differs from this featurisation in {len(changed)} arrays: "
                         f"{', '.join(changed[:12])}{' ...' if len(changed) > 12 else ''}. The featuriser "
                         "is not deterministic on this input, so StreamFold may not see official AF3's "
                         "features (stop rule 6). The file is kept as it is.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--af3-repo", type=Path, default=DEFAULT_AF3_REPO)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage", help="write the self-contained fold input with the gate's seeds")
    p.add_argument("--fold-input", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--out", required=True)
    p.set_defaults(func=stage)
    p = sub.add_parser("featurise", help="featurise a staged fold input, one pair of files per seed")
    p.add_argument("--fold-input", required=True)
    p.add_argument("--seeds", type=int, nargs="+", help="a subset of the input's seeds (default: all)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--extra-bucket", type=int, help="a bucket after the official ones (needs --name and --against)")
    p.add_argument("--name", help="the files' name in place of the input's own (with --extra-bucket)")
    p.add_argument("--against", help="the original batch of the seed, which the new batch must equal on its shape")
    p.set_defaults(func=featurise)
    p = sub.add_parser("pad", help="pad an original batch with zeros to a larger bucket; writes the batch file only")
    p.add_argument("--batch", required=True, help="the original *_batch.pkl.zst")
    p.add_argument("--bucket", type=int, required=True)
    p.add_argument("--name", required=True, help="the name of the padded files")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=pad)
    p = sub.add_parser("check", help="exit 0 only when a batch equals the original batch on the original's shape")
    p.add_argument("--batch", required=True)
    p.add_argument("--against", required=True)
    p.set_defaults(func=check)
    p = sub.add_parser("describe", help="print a batch file's record and digests")
    p.add_argument("--batch", required=True)
    p.set_defaults(func=describe_batch)
    args = parser.parse_args()
    if args.command == "featurise":
        given = [args.extra_bucket is not None, args.name is not None, args.against is not None]
        if any(given) and not all(given):
            parser.error("featurise takes --extra-bucket, --name and --against together")
        if args.against and len(args.seeds or []) != 1:
            parser.error("featurise --against compares one seed: give --seeds with that seed")
    args.func(args)


if __name__ == "__main__":
    main()
