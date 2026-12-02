#!/usr/bin/env python3
"""Sum GPU kernel time of one phase window from a CUPTI sqlite trace.

Usage: python3 -I kernel_share.py TRACE.sqlite PHASE.json PHASE_NAME
PHASE.json maps a phase name to {"phase_ns": [start, end], "replays": N}.
The trace opens read-only.
"""
import collections
import json
import sqlite3
import sys

db, js, phase = sys.argv[1], sys.argv[2], sys.argv[3]
info = json.load(open(js))[phase]
start, end = info["phase_ns"]
replays = info.get("replays", 1)
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
names = dict(con.execute("select id, value from StringIds"))
rows = con.execute(
    "select start, end, shortName, graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL "
    "where start >= ? and end <= ?", (start, end)).fetchall()
replay_t = collections.Counter()
once_t = 0
for s, e, sn, g in rows:
    if g is None:
        once_t += e - s
    else:
        replay_t[names.get(sn, str(sn))] += e - s
total = sum(replay_t.values())
print(f"window {(end - start) / 1e9:.3f} s; replay kernel time {total / 1e9:.3f} s; "
      f"{total / replays / 1e6:.1f} ms per replay; once-kernel time {once_t / 1e9:.3f} s; kernels {len(rows)}")
for n, t in replay_t.most_common(25):
    print(f"{t / total * 100:6.2f}%  {t / replays / 1e6:8.2f} ms/replay  {n[:70]}")
