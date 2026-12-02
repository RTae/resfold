"""Validate prepared AF3 inputs and write their manifest and SHA256SUMS.

Array digests cover dtype, shape and bytes; the feature digest uses key order.
Reuse the original CCD and compare determinism before writing. See README.md.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import re
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def batch_digests(batch):
    import numpy as np

    out = {}
    for key, value in batch.items():
        array = np.ascontiguousarray(value)
        digest = hashlib.sha256(f"{array.dtype.str} {array.shape}\n".encode())
        digest.update(array.tobytes())
        out[key] = digest.hexdigest()
    return out


def features_digest(digests):
    return hashlib.sha256("".join(f"{k} {digests[k]}\n" for k in sorted(digests)).encode()).hexdigest()


def load_payload(path):
    import zstandard

    with zstandard.open(path, "rb") as handle:
        return pickle.load(handle)


def ccd_hashes():
    from alphafold3.constants import chemical_component_sets, chemical_components

    ccd = Path(chemical_components._CCD_PICKLE_FILE).resolve()
    sets = Path(chemical_component_sets._CCD_SETS_CCD_PICKLE_FILE).resolve()
    return ccd, sha256(ccd), sets, sha256(sets)


def cmd_ccd(a):
    ccd, ccd_sha, sets, sets_sha = ccd_hashes()
    print(f"ccd {ccd} {ccd_sha}\nccd_sets {sets} {sets_sha}")
    ok = ccd_sha == a.ccd_sha and sets_sha == a.sets_sha
    print("ccd check", "ok" if ok else f"FAIL: expected {a.ccd_sha} and {a.sets_sha}")
    sys.exit(0 if ok else 1)


def cmd_determinism(a):
    rows, bad = [], 0
    for n in a.lengths:
        name = f"query_only_official_n{n}_{a.revision[:12]}.pkl.zst"
        old, new = load_payload(Path(a.old) / name), load_payload(Path(a.new) / name)
        d_old, d_new = batch_digests(old["batch"]), batch_digests(new["batch"])
        arrays = sorted(k for k in set(d_old) | set(d_new) if d_old.get(k) != d_new.get(k))
        meta = sorted(k for k in (set(old) | set(new)) - {"created_utc", "batch"} if old.get(k) != new.get(k))
        row = {"n": n, "file": name, "arrays": len(d_new), "differing_arrays": arrays,
               "differing_metadata": meta, "features_sha256_old": features_digest(d_old),
               "features_sha256_new": features_digest(d_new),
               "same": not arrays and not meta}
        bad += not row["same"]
        print(json.dumps(row))
        rows.append(row)
    Path(a.out_json).write_text(json.dumps(rows, indent=2) + "\n")
    print(f"determinism: {len(rows) - bad} of {len(rows)} lengths equal job 11718's batches")
    sys.exit(1 if bad else 0)


COLUMNS = ["kind", "name", "n", "tokens", "file", "sha256", "bytes", "features_sha256", "fold_input_sha256",
           "source_sha256", "msa_rows", "msa_alignments", "template_slots", "num_atoms", "feature_profile",
           "seed", "af3_revision", "code_commit", "ccd_pickle_sha256", "ccd_sets_sha256", "node", "cpu_model",
           "avx512", "job", "source", "prepare_s", "readback_af3", "readback_streamfold"]


def cmd_manifest(a):
    import numpy as np

    sys.path.insert(0, a.harness_dir)
    import official_af3_memory as harness
    from alphafold3.model import feat_batch
    from alphafold3.model.components import utils

    _, ccd_sha, _, sets_sha = ccd_hashes()
    if (ccd_sha, sets_sha) != (a.ccd_sha, a.sets_sha):
        sys.exit(f"CCD pickles changed: {ccd_sha} {sets_sha}")
    out = Path(a.out)
    with open(a.old_manifest) as f:
        old_rows = {int(r["n"]): r for r in csv.DictReader(f)}
    sf = {}
    if a.sf_readback and Path(a.sf_readback).exists():
        for line in Path(a.sf_readback).read_text().splitlines():
            r = json.loads(line)
            sf[r["file"]] = r["readback_streamfold"]
    common = dict(af3_revision=a.revision[:12], ccd_pickle_sha256=ccd_sha, ccd_sets_sha256=sets_sha)
    here = dict(code_commit=a.commit, node=a.node, cpu_model=a.cpu_model, avx512=a.avx512, job=a.job)
    rows, failed = [], 0

    def struct_facts(batch):
        obj = feat_batch.Batch.from_data_dict(batch)
        return obj, int(np.sum(obj.token_features.mask)), int(np.sum(obj.predicted_structure_info.atom_mask))

    for n in sorted(a.lengths):
        rel = f"query_only_official_n{n}_{a.revision[:12]}.pkl.zst"
        reused = n in a.old_lengths
        row = dict(kind="synthetic", name="synthetic", n=n, tokens=n, file=rel, feature_profile="official",
                   seed=1, **common)
        if reused:
            old = old_rows[n]
            row.update(code_commit=a.old_commit, node=old["node"], cpu_model=old["cpu_model"],
                       avx512=old["avx512"], job=a.old_job, source=f"reused from job {a.old_job}",
                       prepare_s=old["prepare_s"])
        else:
            row.update(**here, source="made")
        try:
            args = argparse.Namespace(batch_cache=str(out / rel), feature_profile="official", seq_len=n, seed=1,
                                      msa_depth=None, templates=None, fold_input_json=None,
                                      af3_revision=a.revision)
            harness._resolve_input(args)
            batch, info = harness._load_batch(args)
            obj, tokens, atoms = struct_facts(batch)
            digests = batch_digests(batch)
            row.update(sha256=sha256(out / rel), bytes=(out / rel).stat().st_size,
                       features_sha256=features_digest(digests), msa_rows=int(batch["msa"].shape[0]),
                       msa_alignments=int(batch["num_alignments"]),
                       template_slots=int(batch["template_aatype"].shape[0]), num_atoms=atoms)
            if not reused:
                log = (out / "logs" / f"prepare_n{n}.log").read_text()
                m = re.search(r'"prepare_seconds": ([0-9.]+)', log)
                row["prepare_s"] = round(float(m.group(1)), 1) if m else None
            assert obj.num_res == n, f"bucket {obj.num_res}"
            assert tokens == n and info["num_tokens"] == n, f"tokens {tokens} / {info['num_tokens']}"
            assert batch["msa"].shape == (16384, n), batch["msa"].shape
            assert batch["template_aatype"].shape[0] == 4
            if reused:
                assert row["sha256"] == old_rows[n]["sha256"], "sha256 differs from job 11718's manifest"
            row["readback_af3"] = "ok"
        except Exception as e:  # noqa: BLE001
            row["readback_af3"] = f"FAIL {type(e).__name__}: {e}"
        row["readback_streamfold"] = sf.get(rel, "missing")
        failed += row["readback_af3"] != "ok" or row["readback_streamfold"] != "ok"
        print(json.dumps(row))
        rows.append(row)

    for spec in a.complexes:
        name, tokens_want, bucket_want = spec.split(":")
        tokens_want, bucket_want = int(tokens_want), int(bucket_want)
        cdir = out / "complexes" / name
        staged = cdir / f"{name}.json"
        src = Path(a.src_dir) / f"{name}.json"
        base = dict(name=name, n=bucket_want, tokens=tokens_want, seed=1, source="made", **common, **here)
        staged_sha = sha256(staged) if staged.exists() else None
        rows.append(dict(base, kind="complex_fold_input", file=str(staged.relative_to(out)), sha256=staged_sha,
                         bytes=staged.stat().st_size if staged.exists() else None, fold_input_sha256=staged_sha,
                         source_sha256=sha256(src) if src.exists() else None, feature_profile="fold_input json",
                         readback_af3="ok" if staged.exists() else "FAIL missing", readback_streamfold=""))
        failed += staged_sha is None
        print(json.dumps(rows[-1]))
        digests_batch = None
        for kind in ("batch", "example"):
            found = sorted(cdir.glob(f"*_seed-1_{kind}.pkl.zst"))
            rel = str(found[0].relative_to(out)) if len(found) == 1 else f"complexes/{name}/<{len(found)} {kind} files>"
            row = dict(base, kind=f"complex_{kind}", file=rel, feature_profile="fold_input",
                       source_sha256=sha256(src) if src.exists() else None)
            try:
                assert len(found) == 1, f"{len(found)} {kind} files"
                path = found[0]
                payload = load_payload(path)
                arrays = payload["batch"] if kind == "batch" else utils.remove_invalidly_typed_feats(payload["example"])
                digests = batch_digests(arrays)
                obj, tokens, atoms = struct_facts(arrays)
                row.update(sha256=sha256(path), bytes=path.stat().st_size, features_sha256=features_digest(digests),
                           fold_input_sha256=payload.get("fold_input_sha256"),
                           msa_rows=int(arrays["msa"].shape[0]), msa_alignments=int(arrays["num_alignments"]),
                           template_slots=int(arrays["template_aatype"].shape[0]), num_atoms=atoms)
                assert payload.get("format_version") == 1
                assert payload.get("feature_profile") == "fold_input"
                assert payload.get("af3_revision") == a.revision, payload.get("af3_revision")
                assert payload.get("seq_len") == bucket_want and obj.num_res == bucket_want, \
                    f"bucket {payload.get('seq_len')} / {obj.num_res}"
                assert payload.get("num_tokens") == tokens_want and tokens == tokens_want, \
                    f"tokens {payload.get('num_tokens')} / {tokens}"
                assert payload.get("fold_input_sha256") == staged_sha, "featurised from another fold input"
                assert payload.get("batch_sha256") == digests, "arrays differ from the recorded digests"
                assert payload.get("features_sha256") == features_digest(digests)
                if kind == "batch":
                    digests_batch = digests
                else:
                    assert digests == digests_batch, "example arrays differ from the batch arrays"
                row["readback_af3"] = "ok"
            except Exception as e:  # noqa: BLE001
                row["readback_af3"] = f"FAIL {type(e).__name__}: {e}"
            row["readback_streamfold"] = sf.get(rel, "missing") if kind == "batch" else ""
            failed += row["readback_af3"] != "ok" or (kind == "batch" and row["readback_streamfold"] != "ok")
            print(json.dumps(row))
            rows.append(row)

    manifest = out / "manifest.csv"
    if manifest.exists():
        os.replace(manifest, out / f"manifest.csv.before_job{a.job}")
    tmp = out / "manifest.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in COLUMNS})
    os.replace(tmp, manifest)
    with open(out / "SHA256SUMS.tmp", "w") as f:
        for r in rows:
            if r.get("sha256"):
                f.write(f"{r['sha256']}  {r['file']}\n")
    os.replace(out / "SHA256SUMS.tmp", out / "SHA256SUMS")
    print(f"rows {len(rows)}, failed {failed}")
    sys.exit(1 if failed else 0)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("ccd")
    c.add_argument("--ccd-sha", required=True)
    c.add_argument("--sets-sha", required=True)
    d = sub.add_parser("determinism")
    d.add_argument("--old", required=True)
    d.add_argument("--new", required=True)
    d.add_argument("--revision", required=True)
    d.add_argument("--lengths", type=int, nargs="+", required=True)
    d.add_argument("--out-json", required=True)
    m = sub.add_parser("manifest")
    for flag in ("--out", "--old-manifest", "--revision", "--commit", "--job", "--old-job", "--old-commit",
                 "--node", "--cpu-model", "--avx512", "--harness-dir", "--ccd-sha", "--sets-sha"):
        m.add_argument(flag, required=True)
    m.add_argument("--src-dir", default="/mnt/fuse4_data/tae/inputs/real/targets/fold_inputs_msa_v3")
    m.add_argument("--lengths", type=int, nargs="+", required=True)
    m.add_argument("--old-lengths", type=int, nargs="+", required=True)
    m.add_argument("--complexes", nargs="*", default=[])
    m.add_argument("--sf-readback")
    a = p.parse_args()
    {"ccd": cmd_ccd, "determinism": cmd_determinism, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()
