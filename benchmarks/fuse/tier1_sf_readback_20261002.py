"""Read prepared batches through StreamFold's loader on the CPU.

Write one JSON line per batch and fail on any read error. Commands: README.md.
"""

import argparse
import json
import sys
from pathlib import Path

from official_model import load_batch

import src
from src.models.af3.features import batch_from_arrays


def read_one(path: Path, profile: str, tokens: int, bucket: int) -> dict:
    payload = load_batch(path)
    batch = batch_from_arrays(payload["batch"], device="cpu")
    got_bucket = int(batch["seq_mask"].shape[0])
    got_tokens = int(batch["seq_mask"].sum())
    row = {"profile": payload.get("feature_profile"), "bucket": got_bucket, "tokens": got_tokens,
           "features": len(batch),
           "shapes": {k: list(v.shape) for k, v in batch.items()
                      if k in ("msa", "template_aatype", "seq_mask", "ref_pos")}}
    assert row["profile"] == profile, f"profile {row['profile']}, expected {profile}"
    assert got_bucket == bucket, f"bucket {got_bucket}, expected {bucket}"
    assert got_tokens == tokens, f"tokens {got_tokens}, expected {tokens}"
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--lengths", type=int, nargs="+", required=True)
    p.add_argument("--complexes", nargs="*", default=[], help="name:tokens:bucket")
    p.add_argument("--jsonl", required=True)
    a = p.parse_args()
    out = Path(a.out)
    print(f"streamfold from {src.__file__}")
    items = [(f"query_only_official_n{n}_{a.revision[:12]}.pkl.zst", "official", n, n) for n in sorted(a.lengths)]
    for spec in a.complexes:
        name, tokens, bucket = spec.split(":")
        found = sorted((out / "complexes" / name).glob("*_seed-1_batch.pkl.zst"))
        rel = str(found[0].relative_to(out)) if len(found) == 1 else f"complexes/{name}/<{len(found)} batch files>"
        items.append((rel, "fold_input", int(tokens), int(bucket)))
    failed = 0
    with open(a.jsonl, "w") as handle:
        for rel, profile, tokens, bucket in items:
            row = {"file": rel}
            try:
                row.update(read_one(out / rel, profile, tokens, bucket))
                row["readback_streamfold"] = "ok"
            except Exception as e:  # noqa: BLE001
                failed += 1
                row["readback_streamfold"] = f"FAIL {type(e).__name__}: {e}"
            line = json.dumps(row)
            print(line)
            handle.write(line + "\n")
    print(f"failed {failed} of {len(items)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
