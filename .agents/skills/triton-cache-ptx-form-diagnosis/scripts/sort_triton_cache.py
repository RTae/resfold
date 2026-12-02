"""Group the rows-kernel programs of a Triton cache by form and count the fused bias products.

Usage: python3 -I sort_triton_cache.py <cache_dir>
"""
import collections
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for ttgir in sorted(root.glob("*/_flash_fwd_rows.ttgir")):
    text = ttgir.read_text(errors="replace")
    ptx_path = ttgir.with_suffix(".ptx")
    ptx = ptx_path.read_text(errors="replace") if ptx_path.exists() else ""
    warps = re.search(r'"ttg.num-warps" = (\d+) ', text)
    form = ("coded-u8" if "%CODE: !tt.ptr<i8>" in text else
            "coded-i16" if "%CODE: !tt.ptr<i16>" in text else
            "bias-f32" if "%BIAS: !tt.ptr<f32>" in text else
            "bias-bf16" if "%BIAS: !tt.ptr<bf16>" in text else "other")
    rows.append({
        "warps": int(warps.group(1)) if warps else None,
        "dots": text.count("ttng.warp_group_dot "),
        "tk16": "%TK: i32 {tt.divisibility = 16" in text,
        "form": form,
        "fma": len(re.findall(r"fma\.rn\.f32.*0f3FB8AA3B", ptx)),
        "mul": len(re.findall(r"mul\.(?:rn\.)?f32.*0f3FB8AA3B", ptx)),
        "ptx": bool(ptx),
    })
groups = collections.defaultdict(list)
for r in rows:
    groups[(r["form"], r["dots"], r["tk16"], r["warps"])].append(r)
print("form       dots tk16 warps  n  fma(LOG2E)  mul(LOG2E)")
for k in sorted(groups, key=str):
    g = groups[k]
    print(f"{k[0]:10} {k[1]:4} {str(k[2]):5} {str(k[3]):5} {len(g):2}  "
          f"{sorted(set(r['fma'] for r in g))!s:12} {sorted(set(r['mul'] for r in g))}")
print("programs without ptx:", sum(not r["ptx"] for r in rows), "of", len(rows))
