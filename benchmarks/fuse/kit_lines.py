"""Read AF3 kit logs into per-item statuses and advance isolated length searches.

Classify from log evidence, not overloaded native exit codes. Time limits
never imply OOM. A JAX call's items are seeds and share its process peak;
PyTorch counters retain their per-item/stage scopes. Commands: README.md.
"""

import ast
import hashlib
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ceiling_probe  # noqa: E402  the length-ceiling gate's classifier, standard library only

KIT_PREFIX = r"\[af3-torch-opt\]"   # report.py:14-15: TAG "af3-torch-opt"
ACTIVE_RE = re.compile(KIT_PREFIX + r" ACTIVE (.*)$")
NOT_ACTIVE_RE = re.compile(KIT_PREFIX + r" NOT ACTIVE (.*)$")
# The weights token of the ACTIVE line, `weights=<name> sha256=<12> (pinned|unpinned)` (report.py:67,
# stack.py:186-189). It holds spaces, so it needs its own pattern.
WEIGHTS_RE = re.compile(r"\bweights=(\S+) sha256=([0-9a-f]{12}) \((pinned|unpinned)\)")
UNPINNED_RE = re.compile(KIT_PREFIX + r" weights sha256=([0-9a-f]{12}) UNPINNED\b.*$")   # stack.py:198-206
ITEM_RE = re.compile(KIT_PREFIX + r" ITEM (.*)$")                                       # af3_torch_opt/cli.py:451-455
PHASE_RE = re.compile(KIT_PREFIX + r" PHASE (.*)$")                                     # af3_torch_opt/cli.py:459
FAILED_RE = re.compile(KIT_PREFIX + r" FAILED item=(\S+) seed=(\S+) error=(.*)$")        # af3_torch_opt/cli.py:457
DONE_RE = re.compile(KIT_PREFIX + r" DONE (.*)$")                                       # af3_torch_opt/cli.py:542-547
PARTIAL_RE = re.compile(KIT_PREFIX + r" PARTIAL .*$")                                   # af3_torch_opt/cli.py:535
FORWARD_RE = re.compile(r"^\[forward\] (\S+) seed=(\S+) ok .*?reserved_gb=([\d.]+)")     # forward.py:762
FORWARD_FAILED_RE = re.compile(r"^\[forward\] n_gpu=\d+ FAILED (.*)$")                  # forward.py:457
ITEM_FAILED_RE = re.compile(r"\[forward\] (\S+) seed=(\S+) FAILED (.*)$")                # forward.py:766, on each rank
# The launcher's words in place of an item's own error, when a rank tore the run down (forward.py:451-456) or rank 0
# wrote no entry for the item (af3_torch_opt/cli.py:449)
LAUNCHER_TEXT_RE = re.compile(r"^rank_failed: \w+$|no report entry \(")
SCHEDULE_RE = re.compile(r"^\[[^\]]+\] SCHEDULE rank=(\d+) P=(\d+)(.*)$")              # core evidence.py:163-169
# core dist.py:558-562, through the rank's logger (`[rowpair r<rank>] `, dist.py:437-441) or the hook module's line
COMM_RE = re.compile(r"(?:\[rowpair r(\d+)\] |\[kit-hook\] rank=(\d+) )comm stats: backend=\S+ world=\d+ "
                     r"calls=(\d+) bytes=([\d.]+) GiB host_wait=([\d.]+) s")
BLOCK_RE = re.compile(r"(?:\[rowpair r(\d+)\] )?\[pairstack\] block (\d+)/(\d+) ([\d.]+)s")   # core pairstack.py:277-303
JIT_RE = re.compile(r"^\[af3_torch-kit\] jit cache: (.*)$")                             # run.sh:76
# The refusal's words begin "refused:" (core launch.py:221). MemLeverRefused puts the lever before them,
# `memory lever 'rowpair' refused: refused: ...` (opt_core/mem/primitives.py:47-50).
REFUSED_RE = re.compile(r"RowpairRefused: (?:memory lever '[^']*' refused: )?refused:")
JAX_PREFIX = r"\[af3-jax-opt\]"   # af3_jax/opt/af3_jax_opt/report.py:10-11: TAG "af3-jax-opt"
JAX_ACTIVE_RE = re.compile(JAX_PREFIX + r" ACTIVE (.*)$")                                # report.py:15-44
JAX_NOT_ACTIVE_RE = re.compile(JAX_PREFIX + r" NOT ACTIVE\b.*$")                         # report.py:45, configs/h100.env
# variants.py:127-136: `WEIGHTS weights=p2 sha256=<12> (pinned)` or `WEIGHTS weights sha256=<12> NOT PINNED — ...`
JAX_WEIGHTS_RE = re.compile(JAX_PREFIX + r" WEIGHTS weights(?:=(\S+))? sha256=([0-9a-f]{12}) (\(pinned\)|NOT PINNED)")
JAX_PHASE_RE = re.compile(JAX_PREFIX + r" PHASE (.*)$")                                  # report.py:101-111
JAX_PEAK_RE = re.compile(JAX_PREFIX + r" PEAK item=(\S+) inuse_gib=([\d.]+)")            # report.py:85-97
JAX_PEAK_PASS_RE = re.compile(JAX_PREFIX + r" PEAK-NOTE scope=pass (.*)$")               # report.py:98, peakmem.py:58-63
JAX_KERNELS_RE = re.compile(JAX_PREFIX + r" KERNELS (.*)$")                              # cli.py:203
JAX_PARTIAL_RE = re.compile(JAX_PREFIX + r" PARTIAL (.*?); those call sites ran the stock class")   # cli.py:229-231
JAX_DONE_RE = re.compile(JAX_PREFIX + r" DONE (.*)$")                                    # cli.py:232-234
JAX_JIT_RE = re.compile(r"^\[af3_jax-kit\] jit cache: (.*)$")                            # af3_jax/run.sh:65
JAX_EXIT_NOT_ACTIVE, JAX_EXIT_KERNELS = 3, 5                                             # af3_jax/run.sh:22
JAX_COUNTER = "XLA in-use peak"
KV_RE = re.compile(r"(\w+)=(\{[^}]*\}|\S+)")
STATUS_KEYS = ("status", "failure_class", "stage", "first_error_line", "allocated_peak_gib", "reserved_peak_gib")
META_INT = ("index", "n_gpu", "length", "samples", "recycles", "steps", "hooks", "rc", "block_timer_on", "call_index",
            "exit_code", "order_in_job", "buckets")
META_BOOL = ("node_free",)   # true, false, or null for no check
META_FLOAT = ("process_wall_s",)
SEARCH = {"h100": {"start": 3840}, "a100": {"start": 2560, "low": 1920, "high": 2816, "floor": 1536, "top": 3072}}
STEP, FINE = 256, 128
# Kit searches climb by `up` after a fit, step down by `down` after a failure, then bisect to FINE.
# Searches stop with an open bracket at `floor` or `top`. jax_s1 starts above the 5-sample fit, which also fits at 1 sample. torch_s1
# starts at the fit of the research gate's mgpu-s1-kit-h100 (prior_fit), or at 3840, and its failure (prior_fail)
# bounds it, as more passes and steps hold no less memory (stop rule 7). torch_s5 starts at the 1-sample fit, and the
# 1-sample failure bounds it.
KIT_SEARCH = {"jax_s5": {"start": 6016, "up": 1024, "down": 512, "floor": 4096, "top": 12288},
              "jax_s1": {"start": None, "up": 256, "down": 256, "floor": 4096, "top": 12288},
              "torch_s1": {"start": 3840, "up": 256, "down": 256, "floor": 2560, "top": 12288},
              "torch_s5": {"start": None, "up": 256, "down": 256, "floor": 2560, "top": 12288}}
EXIT_WEIGHTS = 4
EXIT_CACHE = 5


def kv(text):
    """key=value words of a kit line. A value in braces (peak_gb_ranks) keeps its spaces."""
    return {k: v for k, v in KV_RE.findall(text)}


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def typed(meta):
    """The call's settings from kit_job.sh, typed: whole numbers for META_INT, floats for META_FLOAT and true, false
    or None for META_BOOL."""
    return {k: (int(v) if k in META_INT and str(v).lstrip("-").isdigit() else num(v) if k in META_FLOAT else
                {"true": True, "false": False}.get(str(v).lower()) if k in META_BOOL else v)
            for k, v in meta.items()}


def done_status(done):
    """ok, partial or failed from the PyTorch kit's DONE line (af3_torch_opt/cli.py:542-547), or None without one."""
    if done is None:
        return None
    if done.get("ok") != "1":
        return "failed"
    return "ok" if done.get("partial", "none") == "none" else "partial"


def read(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def weights_check(text, manifest):
    """The weights token of the last ACTIVE line in text against the manifest's converted file (stop rule 6)."""
    want = json.loads(read(manifest) or "{}").get("converted", {}).get("sha256", "")[:12] or None
    token = pinned = sha = cache = None
    seen = False
    for line in text.splitlines():
        m = ACTIVE_RE.search(line)
        if m:
            seen = True
            cache = kv(m.group(1)).get("cache")   # report.py:68, the kit's cache root (stack.py:228-229)
            w = WEIGHTS_RE.search(m.group(1))
            token, sha, pinned = (w.group(0)[len("weights="):], w.group(2), w.group(3) == "pinned") if w else (None,) * 3
    unpinned = [m.group(0).strip() for m in map(UNPINNED_RE.search, text.splitlines()) if m]
    return {"active": seen, "token": token, "sha256_12": sha, "pinned": pinned, "unpinned_line": unpinned[-1] if unpinned else None,
            "manifest_sha256_12": want, "ok": bool(token and want and sha == want), "cache": cache}


def jax_weights_check(text, manifest):
    """The JAX kit's WEIGHTS line in text against the manifest's converted file (stop rule 9 of the kit gate), with the
    cache= word of its last ACTIVE line."""
    want = json.loads(read(manifest) or "{}").get("converted", {}).get("sha256", "")[:12] or None
    lines = text.splitlines()
    actives = [m.group(1) for m in map(JAX_ACTIVE_RE.search, lines) if m]
    weights = [m for m in map(JAX_WEIGHTS_RE.search, lines) if m]
    w = weights[-1] if weights else None
    return {"active": bool(actives), "token": w.group(0).split(" WEIGHTS ", 1)[1] if w else None,
            "sha256_12": w.group(2) if w else None, "pinned": w.group(3) == "(pinned)" if w else None,
            "unpinned_line": next((ln.strip() for ln in reversed(lines) if "NOT PINNED" in ln), None),
            "manifest_sha256_12": want, "ok": bool(w and want and w.group(2) == want),
            "cache": kv(actives[-1]).get("cache") if actives else None}


def cache_on_home(cache, data_root):
    """True when the kit's cache root lies under /home and outside the data root SF_DATA (.omp/AGENTS.md, Hardware)."""
    if not cache or not cache.startswith("/home/"):
        return False
    return not (data_root and (cache == data_root or cache.startswith(data_root.rstrip("/") + "/")))


def active(log, manifest, kit="torch"):
    text = read(log)
    not_active = JAX_NOT_ACTIVE_RE if kit == "jax" else NOT_ACTIVE_RE
    if any(not_active.search(line) for line in text.splitlines()):
        print("NOT ACTIVE: " + next(m.group(0) for m in map(not_active.search, text.splitlines()) if m))
        return 3
    w = jax_weights_check(text, manifest) if kit == "jax" else weights_check(text, manifest)
    print(json.dumps(w))
    if not w["active"]:
        print("FAIL: no ACTIVE line (the check's own words are above it)", file=sys.stderr)
        return 1
    if not w["ok"]:
        why = "no weights token on an ACTIVE line" if not w["token"] else \
            f"weights sha256={w['sha256_12']} is not the manifest's {w['manifest_sha256_12']}"
        print(f"STOP (stop rule 6): {why}", file=sys.stderr)
        return EXIT_WEIGHTS
    if cache_on_home(w["cache"], os.environ.get("SF_DATA", "")):
        print(f"STOP: the kit's cache root {w['cache']} lies under /home, outside SF_DATA", file=sys.stderr)
        return EXIT_CACHE
    return 0


def status_path(directory, item):
    return Path(directory) / f"{item}.status.json"


def mark(directory, items, fields):
    """Write fields into the status file of each item, typed as parse types them. only_status=S touches only items
    whose status is S, and only_running=1 is only_status=running."""
    only = fields.pop("only_status", "running" if fields.pop("only_running", "0") == "1" else None)
    fields = typed(fields)
    if "first_in_call" in fields:
        fields["first_in_call"] = str(fields["first_in_call"]).lower() in ("1", "true")
    for item in items:
        path = status_path(directory, item)
        rec = json.loads(read(path) or "{}")
        if only and rec.get("status", "running" if only == "running" else None) != only:
            continue
        rec.update({"schema": 1, "item": item, **fields})
        for k in STATUS_KEYS:
            rec.setdefault(k, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


def first_error(texts, kind="pytorch"):
    """(class, line): the first line of the texts that classify_line calls a memory failure, else the last error line.
    kind "official" takes XLA's rules (ceiling_probe.py:444-450): RESOURCE_EXHAUSTED is framework_oom."""
    last = None
    for text in texts:
        for line in text.splitlines():
            c = ceiling_probe.classify_line(line, kind)
            if c in ("framework_oom", "outside_allocator"):
                return c, line.strip()[:1000]
            if ceiling_probe.ERROR_LINE_RE.search(line) or REFUSED_RE.search(line):
                last = line.strip()[:1000]
    return "error", last


def rank_of(path, default=0):
    m = re.search(r"rank(\d+)", Path(path).name)
    return int(m.group(1)) if m else default


def evidence(log_text, logs):
    """The census of SCHEDULE rank 0, the comm stats and the trunk's block timer of every rank, from the call's log
    and the kept kit logs (forward.log is rank 0's, ranks/rank<r>.log the others', core launch.py:35-36)."""
    files = [("call", log_text)] + [(str(p), read(p)) for p in sorted(Path(logs).rglob("*.log"))] if logs else \
        [("call", log_text)]
    census, comm, blocks = {}, {}, {}
    for name, text in files:
        for line in text.splitlines():
            m = SCHEDULE_RE.search(line)
            if m and int(m.group(1)) == 0 and not census:
                census = {k: v for k, v in KV_RE.findall(m.group(3))}
            m = COMM_RE.search(line)
            if m:
                # One record per rank, the last: the counts are cumulative, and a rank's log holds the kit's own
                # `[rowpair r<rank>]` form and the hook's form of the same report (dist.py:437-441,558-562).
                rank = int(m.group(1) or m.group(2))
                comm[rank] = {"rank": rank, "calls": int(m.group(3)), "bytes_gib": float(m.group(4)),
                              "host_wait_s": float(m.group(5))}
            m = BLOCK_RE.search(line)
            if m:
                rank = int(m.group(1)) if m.group(1) else rank_of(name)
                blocks.setdefault(rank, {}).setdefault(name, []).append(
                    {"rank": rank, "block": int(m.group(2)), "of": int(m.group(3)), "s": float(m.group(4))})
    # The template stack, the MSA module (one block per stack, `1/1`) and the confidence head (`b/4`) print the same
    # line (af3_torch_opt/rowpair_xfold.py:665,808,875,998). Only the trunk's lines count, and the trunk holds the
    # most blocks (48).
    trunk = max((b["of"] for per_file in blocks.values() for lines in per_file.values() for b in lines), default=0)
    blocks = {r: {name: [b for b in lines if b["of"] == trunk] for name, lines in per_file.items()}
              for r, per_file in blocks.items()}
    # A rank's lines in the order it printed them, from the one file that holds most of them: the call's log may
    # repeat rank 0's lines of forward.log.
    by_rank = {r: max(per_file.values(), key=len) for r, per_file in blocks.items()}
    return census, [comm[r] for r in sorted(comm)], by_rank


def split_blocks(by_rank, n_items, passes):
    """The block timer of each item, or None when it cannot be split. Each item runs `passes` passes of `of` blocks
    on every rank, in input order (core pairstack.py:277-303), so a rank's lines split by count only when it holds
    exactly that many lines for every item."""
    out = [[] for _ in range(n_items)]
    for rank in sorted(by_rank):
        lines = by_rank[rank]
        chunk = passes * lines[0]["of"] if lines and isinstance(passes, int) and passes > 0 else 0
        if not chunk or len(lines) != chunk * n_items or len({b["of"] for b in lines}) != 1:
            return None
        for pos, b in enumerate(lines):
            out[pos // chunk].append(b)
    return out


def levers_of(active_words):
    """The lever list of an ACTIVE line's levers= word, joined by "+" in both kits (report.py:26), or [] without one."""
    word = kv(active_words).get("levers")
    return [w for w in word.split("+") if w] if word else []


# One NCCL connection line, as benchmarks/run/nccl_probe.py:464-465 reads it, with the transport kept
CONNECTION = re.compile(r"NCCL INFO Channel \d+(?:/\d+)? : \d+\[[0-9a-fA-Fx]+\] -> \d+\[[0-9a-fA-Fx]+\]"
                        r" (?:\[(?:send|receive)\] )?via (\w+)")


def transport(*texts):
    """The transports ("P2P", "SHM", "NET", joined by "+") that NCCL's connection lines name, or None."""
    names = {m.group(1) for t in texts for m in CONNECTION.finditer(t)}
    return "+".join(sorted(names)) or None


def parse(log, manifest, directory, meta):
    """One status file per item of one pred call. meta holds the call's settings from kit_job.sh, items the item
    names in input order (the first is the cold item of the process)."""
    if meta.get("kit") == "jax":
        return parse_jax(log, manifest, directory, meta)
    out_dir, shapes = meta.pop("out", None), json.loads(read(meta.pop("shapes", "")) or "{}")
    text = read(log)
    lines = text.splitlines()
    logs = meta.pop("logs", None)
    items = [i for i in meta.pop("items", "").split(",") if i]
    rc = int(meta.get("rc", "1"))
    fwd = json.loads(read(Path(logs) / "forward.json") or "{}") if logs else {}
    fwd_items = {it.get("name"): it for it in fwd.get("items") or []}
    fwd_log = read(Path(logs) / "forward.log") if logs else ""
    rank_logs = [read(p) for p in sorted(Path(logs).glob("ranks/*.log"))] if logs else []
    weights = weights_check(text, manifest)
    not_active = next((m.group(0) for m in map(NOT_ACTIVE_RE.search, lines) if m), None)
    partial = next((m.group(0) for m in map(PARTIAL_RE.search, lines) if m), None)
    done = next((kv(m.group(1)) for m in map(DONE_RE.search, lines) if m), None)
    item_lines = {}
    for m in map(ITEM_RE.search, lines):
        if m:
            f = kv(m.group(1))
            item_lines[f.get("name")] = f
    phases = {}
    for m in map(PHASE_RE.search, lines):
        if m:
            f = kv(m.group(1))
            phases[f.get("item")] = f
    failed = {m.group(1): m.group(3) for m in map(FAILED_RE.search, lines) if m}
    reserved = {m.group(1): float(m.group(3)) for m in map(FORWARD_RE.search, fwd_log.splitlines()) if m}
    launch_failed = next((m.group(1) for m in map(FORWARD_FAILED_RE.search, fwd_log.splitlines()) if m), None)
    run_error = fwd.get("error") or launch_failed
    refusal_line = None
    for candidate in [*failed.values(), run_error or "", fwd_log, *rank_logs]:
        hit = next((ln.strip() for ln in candidate.splitlines() if REFUSED_RE.search(ln)), None)
        if hit:
            refusal_line = hit
            break
    jit = next((m.group(1) for m in map(JIT_RE.search, lines) if m), None)
    levers = next((levers_of(m.group(1)) for m in map(ACTIVE_RE.search, reversed(lines)) if m), None)
    census, comm, block_ranks = evidence(text, logs)
    recycles = meta.get("recycles", "")
    per_item = split_blocks(block_ranks, len(items), int(recycles) + 1 if str(recycles).isdigit() else None)
    blocks = [b for r in sorted(block_ranks) for b in block_ranks[r]]
    # Above P=1 the hook prints each rank's comm stats, and the timer, when on, its blocks. A fit without them
    # keeps its class, and the record names what is missing.
    n_gpu = int(meta["n_gpu"]) if str(meta.get("n_gpu", "")).isdigit() else 1
    missing = []
    if n_gpu > 1 and len(comm) < n_gpu:
        missing.append(f"comm stats of {len(comm)} of {n_gpu} ranks")
    if str(meta.get("block_timer_on")) == "1" and not blocks:
        missing.append("block timer")
    for index, item in enumerate(items):
        it, ph, fj = item_lines.get(item, {}), phases.get(item, {}), fwd_items.get(item, {})
        ranks = it.get("peak_gb_ranks")
        rec = {
            "schema": 1, "item": item, "index": index, "first_in_call": index == 0,
            "kit": "torch", "jit_cache": jit, "weights": weights, "levers": levers, "refusal": None,
            "refusal_line": None, "partial_line": partial,
            "stage": None, "first_error_line": None,
            # The two peaks span different windows in the kit. Each stage's census resets the peak counters
            # (af3_torch_opt/forward_impl.py:135-140), and the allocated peak is the largest stage peak
            # (forward.py:749-753). The reserved peak is read once at the item's end (forward.py:749), so it covers
            # only the time after the last stage's reset. It is a lower bound of the item's reserved peak, and it
            # reads below the allocated peak when the cache shrinks between stages.
            "allocated_peak_gib": num(it.get("peak_gb")) if it else num(fj.get("peak_mem_gb")),
            "reserved_peak_gib": reserved.get(item, num(fj.get("peak_reserved_gb"))),
            "peak_gib_ranks": [v for _, v in sorted(ast.literal_eval(ranks).items(), key=lambda kv_: int(kv_[0]))]
            if ranks and ranks != "None" else None,
            "padded_length": int(it["bucket"]) if it.get("bucket", "None") != "None" else fj.get("bucket"),
            "forward_s": num(it.get("forward_s")),
            "phase": {k: num(ph.get(k)) for k in ("trunk_s", "sampler_s", "conf_s", "total_s")},
            # The comm counts add up over the process (core dist.py:394), so they are the call's. The block timer
            # is the item's own when it splits by count, else the call's.
            "census": census, "comm": comm, "comm_scope": "call", "items_in_call": len(items),
            "block_timer": per_item[index] if per_item else blocks, "block_timer_scope": "item" if per_item else "call",
            "done_status": done_status(done), **typed(meta),
        }
        rec["transport"] = transport(text, fwd_log, *rank_logs) if n_gpu > 1 else None
        rec["index"] = index
        if not_active:
            rec.update(status="refused", failure_class="refused", refusal="not_active", refusal_line=not_active)
        elif refusal_line:
            rec.update(status="refused", failure_class="refused", refusal="rowpair_refused", refusal_line=refusal_line)
        elif it.get("ok") == "1" and item not in failed and partial is None:
            rec.update(status="fit", failure_class=None)
        else:
            # An item's own error line classes it. The shared logs hold every item's lines, so only a call of one
            # item, or an item with no line of its own, reads them.
            own = failed.get(item) or fj.get("error")
            error = own or run_error
            if own and LAUNCHER_TEXT_RE.search(own):
                # A torn-down rank leaves the launcher's words on rank 0. The item's own lines on every rank class
                # it, and a memory failure on any rank is out of memory. An item with none never ran.
                rank_lines = [m.group(3) for log_text in (fwd_log, *rank_logs)
                              for m in map(ITEM_FAILED_RE.search, log_text.splitlines()) if m and m.group(1) == item]
                own = "\n".join(rank_lines) or own
            cls, line = first_error([own]) if own else ("error", None)
            if cls == "error" and (not own or len(items) == 1):
                cls, line = first_error([error or "", fwd_log, *rank_logs, text])
            if partial and it.get("ok") == "1":
                cls, line = "error", partial
            rec.update(status="fail", failure_class=cls, first_error_line=line or error,
                       stage="forward" if (error or fwd_log) else ("call" if done else "unknown"))
        if not weights["ok"] and rec["status"] == "fit":
            rec["weights_stop"] = True
        rec["evidence_missing"] = missing if rec["status"] == "fit" else []
        if out_dir:
            rec.update(model_outputs(out_dir, item, 1))   # each item is its own fold job of seed 1
        rec.update({k: v for k, v in (shapes.get(item) or {}).items() if k != "padded_length"})
        rec.setdefault("shape_source", None)
        status_path(directory, item).parent.mkdir(parents=True, exist_ok=True)
        status_path(directory, item).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"parse: {len(items)} items, rc {rc}, done {'yes' if done else 'no'}, weights ok {weights['ok']}")
    if missing and any(json.loads(read(status_path(directory, i)))["status"] == "fit" for i in items):
        print(f"WARN: the fit items lack the {' and the '.join(missing)}")
    if weights["ok"] or not_active:
        return 0
    return EXIT_WEIGHTS if weights["active"] else 1


def parse_jax(log, manifest, directory, meta):
    """One status file per item of one JAX kit call: item k is seed k + 1 of the call's one fold input. A refused run
    gives no time and no fit (decision rule 8 of the kit gate): NOT ACTIVE or DONE status=not_active, exit 5 or a
    refused KERNELS line, and DONE status=partial with exit 3. A PARTIAL line with exit 0 keeps the item's class and
    names its call sites. A failure takes the class of its first XLA memory line, else error."""
    text = read(log)
    lines = text.splitlines()
    meta.pop("logs", None)
    items = [i for i in meta.pop("items", "").split(",") if i]
    out_dir, shapes = meta.pop("out", None), json.loads(read(meta.pop("shapes", "")) or "{}")
    rc = int(meta.get("rc", "1"))
    weights = jax_weights_check(text, manifest)
    not_active = next((m.group(0) for m in map(JAX_NOT_ACTIVE_RE.search, lines) if m), None)
    actives = [m.group(1) for m in map(JAX_ACTIVE_RE.search, lines) if m]
    act = kv(words := next((a for a in reversed(actives) if kv(a).get("levers")), actives[-1] if actives else ""))
    done = next((kv(m.group(1)) for m in map(JAX_DONE_RE.search, reversed(lines)) if m), None)
    done_line = next((m.group(0) for m in map(JAX_DONE_RE.search, reversed(lines)) if m), None)
    status = done.get("status") if done else None
    kernels = next((m.group(0) for m in map(JAX_KERNELS_RE.search, reversed(lines)) if m), None)
    partial_sites = [m.group(1) for m in map(JAX_PARTIAL_RE.search, lines) if m]
    phases = {}
    for m in map(JAX_PHASE_RE.search, lines):
        if m:
            f = kv(m.group(1))
            phases[str(f.get("seed"))] = f
    peak_items = [float(m.group(2)) for m in map(JAX_PEAK_RE.search, lines) if m]
    peak_pass = {}
    for m in map(JAX_PEAK_PASS_RE.search, lines):
        if m:
            peak_pass.update(kv(m.group(1)))
    peak = peak_items[-1] if peak_items else num(peak_pass.get("inuse_gib", peak_pass.get("peak_alloc_gib")))
    jit = next((m.group(1) for m in map(JAX_JIT_RE.search, lines) if m), None)
    refusal = None
    if not_active or status == "not_active":
        refusal = ("not_active", not_active or done_line)
    elif rc == JAX_EXIT_KERNELS or (kernels and "REFUSED" in kernels):
        refusal = ("kernels", kernels or done_line)
    elif status == "partial":
        refusal = ("levers_short", done_line)
    elif rc == JAX_EXIT_NOT_ACTIVE:
        refusal = ("not_active", done_line or f"exit {rc}")
    seeds = list(range(1, len(items) + 1))
    for index, item in enumerate(items):
        ph = phases.get(str(index + 1), {})
        rec = {
            "schema": 1, "item": item, "index": index, "first_in_call": index == 0, "kit": "jax",
            "seed": index + 1, "seeds": seeds, "jit_cache": jit, "weights": weights,
            "levers": levers_of(words) if actives else None, "ablated": act.get("ablated"),
            "region": act.get("region"), "active_cache": act.get("cache"), "partial_sites": partial_sites,
            "partial_line": "; ".join(partial_sites) or None, "refusal": None, "refusal_line": None,
            "stage": None, "first_error_line": None, "allocated_peak_gib": None, "reserved_peak_gib": None,
            "xla_in_use_peak_gib": peak, "memory_counter": JAX_COUNTER, "memory_scope": "process",
            "forward_s": num(ph.get("total_s")), "phase": {k: num(ph.get(k)) for k in ("trunk_s", "sampler_s", "conf_s",
                                                                                       "total_s")},
            "done_status": status, "done_line": done_line, "items_in_call": len(items),
            "padded_length": shapes.get("padded_length"), "msa_rows": shapes.get("msa_rows"),
            "template_slots": shapes.get("template_slots"), "shape_source": shapes.get("shape_source"),
            **typed(meta),
        }
        if out_dir:
            rec.update(model_outputs(out_dir, f"n{meta.get('length')}", index + 1))
        rec["index"] = index
        if refusal:
            rec.update(status="refused", failure_class="refused", refusal=refusal[0], refusal_line=refusal[1])
        elif ph and status == "ok" and rc == 0:
            rec.update(status="fit", failure_class=None)
        else:
            cls, line = first_error([text], kind="official")
            rec.update(status="fail", failure_class=cls, first_error_line=line or done_line,
                       stage="forward" if actives else "call")
        if not weights["ok"] and rec["status"] == "fit":
            rec["weights_stop"] = True
        status_path(directory, item).parent.mkdir(parents=True, exist_ok=True)
        status_path(directory, item).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"parse: {len(items)} items of the JAX kit, rc {rc}, done {status or 'no'}, weights ok {weights['ok']}")
    if weights["ok"] or not_active:
        return 0
    return EXIT_WEIGHTS if weights["active"] else 1


def atom_rows(path):
    """(label_asym_id, label_seq_id, x, y, z) of each _atom_site row of an mmCIF file, as the fork writes it."""
    cols, rows, in_loop = [], [], False
    for line in read(path).splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.split()[0][len("_atom_site."):])
            in_loop = True
            continue
        if in_loop and cols:
            if not line.strip() or line.startswith(("#", "loop_", "_", "data_")):
                break
            words = shlex.split(line) if ('"' in line or "'" in line) else line.split()
            rows.append(words)
    want = [cols.index(c) if c in cols else None for c in ("label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y",
                                                           "Cartn_z")]
    if None in want:
        return []
    return [tuple(r[i] for i in want) for r in rows if len(r) == len(cols)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_outputs(out_dir, job, seed):
    """The written structures of one seed of one fold job: the count of samples with a model file, the tokens of each
    (distinct chain and residue of its atoms), whether every coordinate is finite, and the SHA-256 of each sample's
    model and confidence files by their path under out_dir. Both kits write the fork's layout,
    <job>/seed-<s>_sample-<k>/<job>_seed-<s>_sample-<k>_{model.cif,confidences.json,summary_confidences.json}
    (af3_torch/opt/af3_torch_opt/postprocess.py:5-7)."""
    out = Path(out_dir)
    if not out.is_dir():
        return {"output_samples": None, "output_tokens": None, "samples_finite": None, "output_sha256": None}
    dirs = sorted(d for d in out.glob(f"{job}/seed-{seed}_sample-*") if d.is_dir())
    models = [f for d in dirs for f in sorted(d.glob("*_model.cif"))]
    tokens, finite = [], bool(models)
    for model in models:
        atoms = atom_rows(model)
        tokens.append(len({(a[0], a[1]) for a in atoms}))
        finite = finite and bool(atoms) and all(math.isfinite(float(v)) for a in atoms for v in a[2:])
    digests = {str(f.relative_to(out)): sha256(f) for d in dirs for f in sorted(d.iterdir())
               if f.name.endswith(("_model.cif", "_confidences.json"))}
    return {"output_samples": len(models), "output_tokens": tokens[0] if len(set(tokens)) == 1 else None,
            "output_tokens_each": tokens, "samples_finite": finite, "output_sha256": digests}


def shapes_npz(work, out):
    """{item: shapes} from each item's seed-1/batch.npz in the PyTorch kit's work folder: the alignment rows, the
    template slots and the padded length (af3_torch/opt/af3_torch_opt/featurise.py:155-166)."""
    import numpy as np
    shapes = {}
    for npz in sorted(Path(work).glob("*/seed-1/batch.npz")):
        with np.load(npz, allow_pickle=False) as z:
            shapes[npz.parent.parent.name] = {
                "msa_rows": int(z["msa"].shape[0]), "template_slots": int(z["template_aatype"].shape[0]),
                "padded_length": int(z["token_index"].shape[0]), "shape_source": "batch.npz"}
    Path(out).write_text(json.dumps(shapes, indent=1) + "\n")
    print(f"shapes: {len(shapes)} items from {work}")
    return 0 if shapes else 1


def shapes_fold(input_path, bucket, out):
    """The shapes of one fold input featurised with the fork's featuriser on the CPU at one bucket, as the JAX kit's
    stock script featurises it with --norun_data_pipeline (featurise.py:150-153 calls the same function)."""
    from alphafold3.common import folding_input
    from alphafold3.constants import chemical_components
    from alphafold3.data import featurisation
    fold = next(iter(folding_input.load_fold_inputs_from_path(Path(input_path))))
    example = featurisation.featurise_input(fold_input=fold, buckets=[int(bucket)],
                                            ccd=chemical_components.Ccd(user_ccd=fold.user_ccd), verbose=False)[0]
    shapes = {"msa_rows": int(example["msa"].shape[0]), "template_slots": int(example["template_aatype"].shape[0]),
              "padded_length": int(example["token_index"].shape[0]), "shape_source": "cpu_featuriser"}
    Path(out).write_text(json.dumps(shapes, indent=1) + "\n")
    print(f"shapes: {shapes}")
    return 0


def hooks(directory, status_dir=None, items=None):
    """0 when the model process's profile holds every block operation of every block in every pass of each
    item (kit_op_profile.py). With status_dir and items, it checks the fit items only, and an item with no profile
    entry is incomplete. Else it prints why, then `incomplete: <items>`, and returns 1."""
    sys.path.insert(0, str(HERE.parent / "run" / "kit_hook"))
    from kit_op_profile import BLOCK_OPS
    profs = [json.loads(read(p) or "{}") for p in sorted(Path(directory).glob("opprof_*.json"))]
    profs = [p for p in profs if str(p.get("argv0", "")).endswith("forward.py")]
    if items is None:
        names = list(dict.fromkeys(it.get("name") for prof in profs for it in prof.get("items") or []))
    else:
        names = [i for i in items if json.loads(read(status_path(status_dir, i)) or "{}").get("status") == "fit"]
    if not names and (profs or items is not None):
        return 0
    bad = []
    if not profs:
        print(f"hook absent: no profile of forward.py in {directory}")
        bad = list(names)
    for prof in profs:
        attached = str(prof.get("attached"))
        if not attached.startswith("trunk_blocks="):
            print(f"hook not attached: attached={attached} in the profile of pid {prof.get('pid')}")
            bad = list(names)
    for name in names if not bad else []:
        entries = [it for prof in profs for it in prof.get("items") or [] if it.get("name") == name]
        if not entries:
            print(f"hook incomplete: item {name}: no profile entry in {directory}")
            bad.append(name)
        for prof in profs:
            n = int(str(prof["attached"]).split("=", 1)[1])
            for item in (it for it in prof.get("items") or [] if it.get("name") == name):
                calls = {}
                for r in item.get("ops") or []:
                    if r.get("block") is not None:
                        calls[(r["block"], r["op"])] = calls.get((r["block"], r["op"]), 0) + int(r["calls"])
                short = [(b, op, calls.get((b, op), 0)) for b in range(n) for op in BLOCK_OPS.values()
                         if calls.get((b, op), 0) != item.get("passes")]
                if short and name not in bad:
                    b, op, c = short[0]
                    print(f"hook incomplete: item {name}: {op} of block {b} has {c} calls for "
                          f"{item.get('passes')} passes ({len(short)} such)")
                    bad.append(name)
    if bad or not profs:
        print("incomplete: " + ",".join(bad))
        return 1
    return 0


def final(directory, items):
    """0 when every item's status is final: fit, refused, or a failure other than a time limit. A label with a
    running item or a time limit runs again."""
    for item in items:
        rec = json.loads(read(status_path(directory, item)) or "{}")
        if rec.get("status") not in ("fit", "fail", "refused") or rec.get("failure_class") == "time_limit":
            return 1
    return 0 if items else 1


def next_length(card, history):
    """Stop rule 5. history: (length, fit) pairs, fit True or False. A length whose run failed by no memory class
    stops the search (the caller passes None for it)."""
    rule = SEARCH[card]
    seen = dict(history)
    if any(v is None for v in seen.values()):
        return "stop"
    if card == "h100":
        if rule["start"] not in seen:
            return rule["start"]
        nxt = 4096 if seen[rule["start"]] else 3584
        return "stop" if nxt in seen else nxt
    if rule["floor"] in seen or rule["top"] in seen:
        return "stop"
    if seen.get(rule["low"]) is False:
        return rule["floor"]
    if seen.get(rule["high"]) is True:
        return rule["top"]
    if not seen:
        return rule["start"]
    fits = [n for n, ok in seen.items() if ok]
    fails = [n for n, ok in seen.items() if not ok]
    if fits and fails:
        lo, hi = max(fits), min(fails)
        if hi - lo <= FINE:
            return "stop"
        return lo + ((hi - lo) // 2) // FINE * FINE
    if fits:
        return min(max(fits) + STEP, rule["high"])
    return max(min(fails) - STEP, rule["low"])


def read_entries(path):
    """(entries, start) of a kit search's history: (length, fit True, False or None, prior) per result line, and the
    length of its `start N` line or None."""
    entries, start = [], None
    for line in read(path).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "start" and parts[1].isdigit():
            start = int(parts[1])
        elif len(parts) >= 2 and parts[0].isdigit():
            entries.append((int(parts[0]), {"fit": True, "fail": False}.get(parts[1]), parts[2:3] == ["prior"]))
    return entries, start


def prepare_search(name, path, opts):
    """Write the known results and the start of a new search into its empty history (no line of a result yet)."""
    entries, start = read_entries(path)
    if entries or start is not None:
        return
    rule, lines = KIT_SEARCH[name], []
    start = int(opts["prior_fit"]) if opts.get("prior_fit") else rule["start"]
    if opts.get("prior_fail"):
        lines.append(f"{int(opts['prior_fail'])} fail prior")
    if opts.get("from"):
        other = [(n, ok) for n, ok, prior in read_entries(opts["from"])[0] if ok is not None]
        fits, fails = [n for n, ok in other if ok], [n for n, ok in other if not ok]
        if not other:
            raise SystemExit(f"FAIL: {opts['from']} holds no result to start {name} from")
        if name == "jax_s1":   # the 5-sample fit fits at 1 sample. Without one, start at its smallest failure
            lines += [f"{max(fits)} fit prior"] if fits else []
            start = None if fits else min(fails)
        else:                   # torch_s5: from the 1-sample fit, below the 1-sample failure
            above = [f for f in fails if not fits or f > max(fits)]
            lines += [f"{min(above)} fail prior"] if above else []
            start = max(fits) if fits else min(fails)
    if start is not None:
        lines.append(f"start {start}")
    Path(path).write_text("".join(f"{line}\n" for line in lines))


def next_kit_length(name, entries, start):
    """The next length of a kit gate search, or "stop". A failure of no memory class stops it."""
    rule = KIT_SEARCH[name]
    if any(ok is None for _, ok, prior in entries if not prior):
        return "stop"
    seen = {n: ok for n, ok, _ in entries}
    fits = [n for n, ok in seen.items() if ok]
    fails = [n for n, ok in seen.items() if ok is False]
    if not any(not prior for *_, prior in entries) and start is not None and start not in seen:
        return start
    if fits:
        lo = max(fits)
        above = [f for f in fails if f > lo]
        if above:
            hi = min(above)
            return "stop" if hi - lo <= FINE else lo + ((hi - lo) // 2) // FINE * FINE
        nxt = min(lo + rule["up"], rule["top"])
        return "stop" if nxt in seen else nxt
    if fails:
        nxt = max(min(fails) - rule["down"], rule["floor"])
        return "stop" if nxt in seen else nxt
    return "stop"


def read_history(path):
    out = []
    for line in read(path).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            out.append((int(parts[0]), {"fit": True, "fail": False}.get(parts[1])))
    return out


def main(argv):
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd == "input" and len(args) in (3, 4):
        sys.path.insert(0, str(HERE.parent / "programs" / "af3_torch_kit"))
        import kit_install
        seeds = [int(x) for x in args[3].split(",")] if len(args) == 4 else [1]
        payload = kit_install.fold_input(int(args[0]), args[1])
        payload["modelSeeds"] = seeds
        Path(args[2]).write_text(json.dumps(payload, indent=1) + "\n")
        return 0
    if cmd == "active" and len(args) in (2, 3) and args[2:] in ([], ["kit=jax"], ["kit=torch"]):
        return active(args[0], args[1], *(a.split("=", 1)[1] for a in args[2:]))
    if cmd == "mark" and len(args) >= 3:
        return mark(args[0], [i for i in args[1].split(",") if i], dict(a.split("=", 1) for a in args[2:]))
    if cmd == "parse" and len(args) >= 3 and all("=" in a for a in args[3:]):
        return parse(args[0], args[1], args[2], dict(a.split("=", 1) for a in args[3:]))
    if cmd == "hooks" and len(args) in (1, 3):
        return hooks(args[0], *(args[1], [i for i in args[2].split(",") if i]) if len(args) == 3 else ())
    if cmd == "final" and len(args) == 2:
        return final(args[0], [i for i in args[1].split(",") if i])
    if cmd == "shapes-npz" and len(args) == 2:
        return shapes_npz(*args)
    if cmd == "shapes-fold" and len(args) == 3:
        return shapes_fold(*args)
    if cmd == "next-length" and len(args) >= 2 and (not args[1] or Path(args[1]).is_dir()):
        raise SystemExit(f"FAIL: next-length {args[0]} needs a history file, and its path is {args[1]!r}")
    if cmd == "next-length" and len(args) == 2 and args[0] in SEARCH:
        print(next_length(args[0], read_history(args[1])))
        return 0
    if cmd == "next-length" and len(args) >= 2 and args[0] in KIT_SEARCH and all("=" in a for a in args[2:]):
        prepare_search(args[0], args[1], dict(a.split("=", 1) for a in args[2:]))
        print(next_kit_length(args[0], *read_entries(args[1])))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
