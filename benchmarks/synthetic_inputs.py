#!/usr/bin/env python3
"""Link, validate and extend a checksum-pinned synthetic input ladder."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

REVISION = "c0f97eda2f1f482fd94d3a38bece18c7069b4a5c"   # official AF3's revision, which names every batch


def batch_name(n, revision=REVISION):
    return f"query_only_official_n{n}_{revision[:12]}.pkl.zst"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(path):
    """{relative path: SHA-256} of a SHA256SUMS file, as sha256sum writes it."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip().removeprefix("./")] = digest
    return out


def lengths_of(text):
    return sorted({int(x) for x in text.replace(",", " ").split()})


def cmd_link(a):
    old, out = Path(a.old).resolve(), Path(a.out)
    sums = read_sums(old / "SHA256SUMS")
    rows, bad = [], []
    out.mkdir(parents=True, exist_ok=True)
    for n in lengths_of(a.lengths):
        name = batch_name(n, a.revision)
        src, dst = old / name, out / name
        want = sums.get(name)
        if want is None:
            bad.append(f"{name} is not in {old}/SHA256SUMS")
            continue
        if not src.is_file():
            bad.append(f"{src} is missing")
            continue
        have = sha256(src)
        if have != want:
            bad.append(f"{src} has SHA-256 {have}, not {want} of {old}/SHA256SUMS")
            continue
        if dst.is_symlink() or dst.exists():
            if not (dst.is_symlink() and Path(os.readlink(dst)) == src):
                bad.append(f"{dst} exists and is not a link to {src}")
                continue
        else:
            dst.symlink_to(src)
        rows.append((n, name, want, str(src)))
    with open(out / "links.tsv", "w") as f:
        f.write("n\tfile\tsha256\ttarget\n")
        for row in rows:
            f.write("\t".join(map(str, row)) + "\n")
    for line in bad:
        print(f"REFUSED: {line}")
    print(f"linked {len(rows)} of {len(lengths_of(a.lengths))} old lengths into {out}")
    return 1 if bad else 0


def read_one(path, tokens):
    """The checks of tier1_sf_readback_20261002.py:18-30 for one synthetic batch, with the package's current name."""
    from official_model import load_batch

    from src.models.af3.features import batch_from_arrays

    payload = load_batch(path)
    batch = batch_from_arrays(payload["batch"], device="cpu")
    got_bucket, got_tokens = int(batch["seq_mask"].shape[0]), int(batch["seq_mask"].sum())
    row = {"profile": payload.get("feature_profile"), "bucket": got_bucket, "tokens": got_tokens,
           "features": len(batch),
           "shapes": {k: list(v.shape) for k, v in batch.items() if k in ("msa", "template_aatype", "seq_mask")}}
    assert row["profile"] == "official", f"profile {row['profile']}, expected official"
    assert got_bucket == tokens, f"bucket {got_bucket}, expected {tokens}"
    assert got_tokens == tokens, f"tokens {got_tokens}, expected {tokens}"
    return row


def cmd_readback(a):
    out, failed, lengths = Path(a.out), 0, lengths_of(a.lengths)
    with open(a.jsonl, "w") as handle:
        for n in lengths:
            row = {"file": batch_name(n, a.revision)}
            try:
                row.update(read_one(out / row["file"], n))
                row["readback_streamfold"] = "ok"
            except Exception as e:  # noqa: BLE001
                failed += 1
                row["readback_streamfold"] = f"FAIL {type(e).__name__}: {e}"
            line = json.dumps(row)
            print(line)
            handle.write(line + "\n")
    print(f"failed {failed} of {len(lengths)}")
    return 1 if failed else 0


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def cmd_merge(a):
    out = Path(a.out)
    columns, old_rows = read_rows(a.old_manifest)
    new_columns, new_rows = read_rows(a.new_manifest)
    bad = []
    if new_columns != columns:
        bad.append(f"{a.new_manifest} holds the columns {new_columns}, not those of {a.old_manifest}")
    old_by_n = {int(r["n"]): r for r in old_rows if r["kind"] == "synthetic"}
    new_by_n = {int(r["n"]): r for r in new_rows if r["kind"] == "synthetic"}
    linked, made = lengths_of(a.linked), lengths_of(a.made)
    rows = []
    for n in linked:
        row = old_by_n.get(n)
        if row is None:
            bad.append(f"no synthetic row of {n} tokens in {a.old_manifest}")
            continue
        have = sha256(out / row["file"])
        if have != row["sha256"]:
            bad.append(f"{out / row['file']} has SHA-256 {have}, not {row['sha256']} of the old row")
        rows.append(row)
    for n in made:
        row = new_by_n.get(n)
        if row is None:
            bad.append(f"no synthetic row of {n} tokens in {a.new_manifest}")
            continue
        if row["readback_af3"] != "ok" or row["readback_streamfold"] != "ok":
            bad.append(f"{row['file']} read back {row['readback_af3']!r} in official AF3 and "
                       f"{row['readback_streamfold']!r} in StreamFold")
        elif sha256(out / row["file"]) != row["sha256"]:
            bad.append(f"{out / row['file']} changed after {a.new_manifest} was written")
        rows.append(row)
    both = set(linked) & set(made)
    if both:
        bad.append(f"lengths both linked and made: {sorted(both)}")
    if not bad:
        rows.sort(key=lambda r: int(r["n"]))
        tmp = out / "manifest.csv.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, out / "manifest.csv")
        with open(out / "SHA256SUMS.tmp", "w") as f:
            for r in rows:
                f.write(f"{r['sha256']}  {r['file']}\n")
        os.replace(out / "SHA256SUMS.tmp", out / "SHA256SUMS")
    for line in bad:
        print(f"REFUSED: {line}")
    print(f"manifest: {len(linked)} linked and {len(made)} made lengths, {len(bad)} refused"
          + ("" if bad else f", written to {out / 'manifest.csv'} and {out / 'SHA256SUMS'}"))
    return 1 if bad else 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    link = sub.add_parser("link", help="link the old batches after their SHA-256 matches")
    link.add_argument("--old", required=True)
    link.add_argument("--out", required=True)
    link.add_argument("--lengths", required=True, help="lengths, separated by spaces or commas")
    back = sub.add_parser("readback", help="read the new batches with StreamFold's loader")
    back.add_argument("--out", required=True)
    back.add_argument("--lengths", required=True)
    back.add_argument("--jsonl", required=True)
    merge = sub.add_parser("merge", help="write manifest.csv and SHA256SUMS of the new folder")
    merge.add_argument("--out", required=True)
    merge.add_argument("--old-manifest", required=True)
    merge.add_argument("--new-manifest", required=True)
    merge.add_argument("--linked", required=True)
    merge.add_argument("--made", required=True)
    for s in (link, back):
        s.add_argument("--revision", default=REVISION)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return {"link": cmd_link, "readback": cmd_readback, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
