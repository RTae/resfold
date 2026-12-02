"""Replay the expandable-segment caching allocator and explain a trace's reserved peak.

Requests use 512-byte rounding, best-fit blocks and page mappings in address order.
Pending frees follow the recorded stream order; retries release whole free pages.
Cross-replays pair side streams by role and held blocks by rank.
An own-layout replay exits 1 if addresses, mappings or the reserved peak differ from the trace.

See README.md for trace inputs and the paired replay command.
"""

import argparse
import pickle
import sys
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20
TOTAL = 85019590656   # bytes of the H100 80GB card, the stage marks' total_bytes
VA = TOTAL // 8 * 9   # the address space of one expandable segment
LP, SP = 20 * MIB, 2 * MIB   # the page of a large and of a small segment
OUTSIDE = int(0.9188 * GIB)   # memory outside PyTorch's counters, the stage marks' outside_bytes at 16384 tokens
RECORD = "memory_history.pickle"   # the record in a run folder (benchmarks/run/streamfold_run.py:83)
GROW, SHRINK = ("segment_map", "segment_alloc"), ("segment_unmap", "segment_free")


class Seg:
    """One segment's address space as a list of blocks [address, bytes, state]: A allocated, P free requested, F free
    and mapped, U unmapped."""

    def __init__(self, base, kind, stream, owner, sid):
        self.base, self.kind, self.stream, self.owner, self.sid = base, kind, stream, owner, sid
        self.page = LP if kind == "L" else SP
        self.blocks = [[base, VA, "U"]]

    def find(self, addr):
        lo, hi = 0, len(self.blocks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.blocks[mid][0] <= addr:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def carve(self, addr, size, state):
        """Make [addr, addr+size) one block of state; returns its index (no merge)."""
        i = self.find(addr)
        a, n, s = self.blocks[i]
        assert a <= addr and addr + size <= a + n, (hex(addr), size, hex(a), n, s)
        parts = []
        if addr > a:
            parts.append([a, addr - a, s])
        parts.append([addr, size, state])
        if addr + size < a + n:
            parts.append([addr + size, a + n - addr - size, s])
        self.blocks[i:i + 1] = parts
        return i + (1 if addr > a else 0)

    def merge(self, i):
        """Merge block i with free (F) or unmapped (U) neighbours of the same state; returns the new index."""
        s = self.blocks[i][2]
        if s not in ("F", "U"):
            return i
        if i + 1 < len(self.blocks) and self.blocks[i + 1][2] == s:
            self.blocks[i][1] += self.blocks[i + 1][1]
            del self.blocks[i + 1]
        if i > 0 and self.blocks[i - 1][2] == s:
            self.blocks[i - 1][1] += self.blocks[i][1]
            del self.blocks[i]
            i -= 1
        return i


def load(path):
    """The events of device 0 and the dump's segments of the record at ``path``, or of the record in that folder."""
    path = Path(path)
    if path.is_dir():
        path = path / RECORD
    with open(path, "rb") as handle:
        snapshot = pickle.load(handle)
    events = [dict(i=i, a=e["action"], addr=e.get("addr"), size=e.get("size"), stream=e.get("stream"),
                   t=e.get("time_us"), pool=e.get("pool_id")) for i, e in enumerate(snapshot["device_traces"][0])]
    segments = [dict(addr=s["address"], total=s["total_size"], stream=s["stream"], type=s.get("segment_type"),
                     pool=s.get("segment_pool_id"),
                     blocks=[dict(addr=b["address"], size=b["size"], state=b["state"]) for b in s["blocks"]])
                for s in snapshot["segments"]]
    return dict(events=events, segments=segments)


def layout(d):
    """Segments at the trace start: mapped pages and occupied blocks."""
    ev, segs = d["events"], d["segments"]
    # mapped ranges per stream at the dump, then undo the trace's maps and unmaps
    mapped = []
    for s in segs:
        mapped.append([s["addr"], s["total"], s["stream"], s["pool"], s["type"]])
    ranges = {}
    for a, n, st, pool, typ in mapped:
        ranges.setdefault(st, []).append((a, a + n, pool, typ))
    # page sets per stream keyed by 2 MiB granules (exact for both page sizes)
    G = SP
    pages = {}
    for st, rs in ranges.items():
        for a, z, pool, typ in rs:
            for g in range(a // G, z // G):
                pages[(st, g)] = (pool, typ)
    for e in reversed(ev):
        if e["a"] == "segment_map":
            for g in range(e["addr"] // G, (e["addr"] + e["size"]) // G):
                pages.pop((e["stream"], g), None)
        elif e["a"] == "segment_unmap":
            for g in range(e["addr"] // G, (e["addr"] + e["size"]) // G):
                pages[(e["stream"], g)] = (e["pool"], None)
    held = {}
    seen = set()
    for e in ev:
        if e["a"] == "alloc":
            seen.add(e["addr"])
        elif e["a"] == "free_requested" and e["addr"] not in seen and e["addr"] not in held:
            held[e["addr"]] = (e["size"], e["stream"], "A")
        elif e["a"] == "free_completed" and e["addr"] not in seen and e["addr"] not in held:
            held[e["addr"]] = (e["size"], e["stream"], "P")
        if e["a"] == "free_completed":
            seen.discard(e["addr"])
    touched = set(x["addr"] for x in ev if x["a"] in ("alloc", "free_requested", "free_completed"))
    for s in segs:
        for b in s["blocks"]:
            if b["state"] != "inactive" and b["addr"] not in touched:
                held[b["addr"]] = (b["size"], s["stream"], "A")
    return pages, held


def build(pages, held, bases):
    segs = []
    for (base, kind, st, owner) in bases:
        segs.append(Seg(base, kind, st, owner, len(segs)))

    def seg_of(st, addr):
        for s in segs:
            if s.stream == st and s.base <= addr < s.base + VA:
                return s
        raise KeyError((st, hex(addr)))
    G = SP
    for (st, g) in sorted(pages):
        s = seg_of(st, g * G)
        i = s.carve(g * G, G, "F")
        s.merge(i)
    for a, (n, st, state) in sorted(held.items()):
        s = seg_of(st, a)
        n = max(512, -(-n // 512) * 512)
        i = s.find(a)
        blk = s.blocks[i]
        # a held block sits inside a free mapped block
        assert blk[2] == "F", (hex(a), blk)
        s.carve(a, n, state)
    return segs


def bases_of(d):
    """The segment bases of a run: stream 0 large and small, the side streams, the graph pool."""
    pages, held = layout(d)
    addrs = {}
    for (st, g) in pages:
        addrs.setdefault(st, []).append(g * SP)
    for a, (n, st, _) in held.items():
        addrs.setdefault(st, []).append(a)
    out = []
    for st, xs in addrs.items():
        xs.sort()
        cur = None
        for x in xs:
            if cur is None or x >= cur + VA:
                cur = x
                pool = next((pages[(st, x // SP)][0] for _ in [0] if (st, x // SP) in pages), (0, 0))
                out.append([cur, None, st, "graph" if tuple(pool) == (1, 0) else "global"])
    # kind: the first cluster of a stream is large, the one above it small
    by = {}
    for o in out:
        by.setdefault(o[2], []).append(o)
    for st, os in by.items():
        os.sort()
        for k, o in enumerate(os):
            o[1] = "L" if k == 0 else "S"
    return [tuple(o) for o in sorted(out)]


def held_frees(d):
    """The blocks from before the trace that the trace frees, in the order of their first free."""
    seen, out = set(), []
    for e in d["events"]:
        if e["a"] == "alloc":
            seen.add(e["addr"])
        elif e["a"] in ("free_requested", "free_completed") and e["addr"] not in seen and e["addr"] not in [x for x, _ in out]:
            out.append((e["addr"], e["size"]))
        if e["a"] == "free_completed":
            seen.discard(e["addr"])
    return out


class Allocator:
    """The allocator over one replay: its segments, the reserved bytes and their peak, the retries, a log of each map,
    unmap, failed map, new segment and retry as (kind, bytes, segment, offset), and the requests that map new pages."""

    def __init__(self, segs, bases):
        self.segs = segs
        self.reserved = sum(sum(b[1] for b in s.blocks if b[2] != "U") for s in segs)
        self.peak = self.reserved
        self.log, self.retries, self.requests = [], 0, []
        self.new_base = max(b for b, *_ in bases) + (1 << 40)

    def phys_ok(self, nbytes):
        return self.reserved + nbytes + OUTSIDE <= TOTAL

    def map_block(self, s, i, n):
        a, sz, st = s.blocks[i]
        assert st == "U"
        pages_n = -(-n // s.page)
        nbytes = min(pages_n * s.page, sz)
        if not self.phys_ok(nbytes):
            self.log.append(("map_fail", nbytes, s.sid, a - s.base))
            return None
        j = s.carve(a, nbytes, "F")
        j = s.merge(j)
        self.reserved += nbytes
        self.peak = max(self.peak, self.reserved)
        self.log.append(("map", nbytes, s.sid, a - s.base))
        return j

    def unmap_free(self, s, i):
        a, n, st = s.blocks[i]
        lo = -(-(a - s.base) // s.page) * s.page + s.base
        hi = ((a + n - s.base) // s.page) * s.page + s.base
        if hi <= lo:
            return
        j = s.carve(lo, hi - lo, "U")
        s.merge(j)
        self.reserved -= hi - lo
        self.log.append(("unmap", hi - lo, s.sid, lo - s.base))

    def release_all(self):
        for s in self.segs:
            for i, b in enumerate(s.blocks):
                if b[2] == "P":
                    b[2] = "F"
            k = 0
            while k < len(s.blocks):
                k = s.merge(k) + 1
        for s in self.segs:
            frees = [b[0] for b in s.blocks if b[2] == "F"]
            for a in frees:
                self.unmap_free(s, s.find(a))
        self.segs = [s for s in self.segs if not (len(s.blocks) == 1 and s.blocks[0][2] == "U" and s.owner == "graph")]

    @staticmethod
    def exp_size(s, i):
        n = s.blocks[i][1]
        if i + 1 < len(s.blocks) and s.blocks[i + 1][2] == "U":
            n += s.blocks[i + 1][1]
        return n

    def get_free_block(self, stream, kind, size):
        c = []
        for s in self.segs:
            if s.stream == stream and s.kind == kind and s.owner == "global":
                for i, b in enumerate(s.blocks):
                    if b[2] == "F" and b[1] >= size:
                        c.append((b[1], b[0], s, i))
        if not c:
            return None
        c.sort(key=lambda x: (x[0], x[1]))
        k = 0
        while k + 1 < len(c) and self.exp_size(c[k + 1][2], c[k + 1][3]) < self.exp_size(c[k][2], c[k][3]):
            k += 1
        return c[k][2], c[k][3]

    def find_expandable(self, stream, kind, size):
        for s in sorted((s for s in self.segs if s.stream == stream and s.kind == kind and s.owner == "global"),
                        key=lambda s: s.base):
            for i, b in enumerate(s.blocks):
                if b[2] != "U":
                    continue
                j = i - 1 if i > 0 and s.blocks[i - 1][2] == "F" else i
                tot, k = 0, j
                while tot < size and k < len(s.blocks) and s.blocks[k][2] in ("F", "U"):
                    tot += s.blocks[k][1]
                    k += 1
                if tot >= size:
                    return s, j
        s = Seg(self.new_base, kind, stream, "global", len(self.segs) + 100)
        self.new_base += 1 << 40
        self.segs.append(s)
        self.log.append(("new_segment", 0, s.sid, 0))
        return s, 0

    def alloc_block(self, stream, kind, size):
        s, i = self.find_expandable(stream, kind, size)
        a0 = s.blocks[i][0]
        if s.blocks[i][2] == "U":
            if self.map_block(s, i, min(s.blocks[i][1], size)) is None:
                return None
        i = s.find(a0)
        while s.blocks[i][1] < size:
            rem = size - s.blocks[i][1]
            nx = i + 1
            if self.map_block(s, nx, min(rem, s.blocks[nx][1])) is None:
                return None
            i = s.find(a0)
        return s, i

    def alloc(self, stream, orig):
        start, retries = len(self.log), self.retries
        size = max(512, -(-orig // 512) * 512)
        kind = "S" if size <= MIB else "L"
        got = self.get_free_block(stream, kind, size)
        if got is None:
            got = self.alloc_block(stream, kind, size)
            if got is None:
                self.release_all()
                self.retries += 1
                self.log.append(("retry", 0, -1, 0))
                got = self.alloc_block(stream, kind, size)
                if got is None:
                    raise MemoryError(f"OOM for {orig}")
        s, i = got
        a, n, _ = s.blocks[i]
        if n - size >= 512:
            s.blocks[i:i + 1] = [[a, size, "A"], [a + size, n - size, "F"]]
        else:
            s.blocks[i][2] = "A"
        mapped = sum(x[1] for x in self.log[start:] if x[0] == "map")
        if mapped:   # bookkeeping only: the request, its new pages, its retry and its new segment
            self.requests.append(dict(size=orig, mapped=mapped, retry=self.retries > retries,
                                      new_segment=any(x[0] == "new_segment" for x in self.log[start:])))
        return s, a

    def locate(self, addr):
        for s in self.segs:
            if s.base <= addr < s.base + VA:
                i = s.find(addr)
                if s.blocks[i][0] == addr:
                    return s, i
        raise KeyError(hex(addr))


def groups(xs):
    """Runs of one kind of segment event, each run's sizes sorted: the unmaps of one release form one set."""
    out, cur = [], []
    for k, n in xs:
        if cur and cur[-1][0] != k:
            out.append((cur[0][0], sorted(n for _, n in cur)))
            cur = []
        cur.append((k, n))
    if cur:
        out.append((cur[0][0], sorted(n for _, n in cur)))
    return out


def replay(run, lay=None):
    """Replay the requests of ``run`` from the start layout of ``lay`` (default: its own) and return the readings. On
    its own start layout, the replay checks each allocation's segment and offset and its maps and unmaps against the
    record."""
    swapped = lay is not None
    lay = lay if swapped else run
    bases = bases_of(lay)
    pages, held = layout(lay)
    allocator = Allocator(build(pages, held, bases), bases)
    start = allocator.reserved
    stream_map = {}
    if swapped:
        # map the layout run's side streams onto the request run's by role (owner and order)
        rb = bases_of(run)
        for (b1, k1, s1, o1), (b2, k2, s2, o2) in zip(sorted(bases, key=lambda x: (x[3], x[0])),
                                                      sorted(rb, key=lambda x: (x[3], x[0]))):
            stream_map[s2] = s1
    # requests of the run, with simulated addresses standing in for the trace's
    ev = run["events"]
    reqs = [e for e in ev if e["a"] in ("alloc", "free_requested", "free_completed")]
    # trace-side identity of each alloc: segment base (known or new) and offset
    tbases = [b for b, *_ in bases_of(run)]
    tnew = []

    def trace_loc(addr):
        for b in tbases + tnew:
            if b <= addr < b + VA:
                return (b, addr - b)
        tnew.append(addr)
        return (addr, 0)

    held_map = {}
    if swapped:
        hr, hl = held_frees(run), held_frees(lay)
        assert [n for _, n in hr] == [n for _, n in hl], "held blocks freed in the trace differ"
        held_map = {x: y for (x, _), (y, _) in zip(hr, hl)}
    addr_map = {}    # trace address of a live block -> simulated (segment, address)
    nalloc, mism, first_mis = 0, 0, None
    sim_new = {}
    for e in reqs:
        st = stream_map.get(e["stream"], e["stream"])
        if e["a"] == "alloc":
            s, a = allocator.alloc(st, e["size"])
            addr_map[e["addr"]] = (s, a)
            tb, toff = trace_loc(e["addr"])
            tkey = ("known", tbases.index(tb)) if tb in tbases else ("new", tnew.index(tb))
            skey = ("known", [b for b, *_ in bases].index(s.base)) if s.base in [b for b, *_ in bases] else ("new", s.sid)
            if skey[0] == "new":
                skey = ("new", sim_new.setdefault(s.sid, len(sim_new)))
            ok = (tkey == skey and toff == a - s.base) if not swapped else True
            if not ok:
                mism += 1
                if first_mis is None:
                    first_mis = (e["i"], nalloc, e["size"], tkey, toff / GIB, skey, (a - s.base) / GIB)
            nalloc += 1
        else:
            if e["addr"] in addr_map:
                s, a = addr_map[e["addr"]]
            else:   # held from before the trace: with a swap, the layout run's block of the same rank
                try:
                    s, i = allocator.locate(held_map.get(e["addr"], e["addr"]))
                except KeyError:   # completed already by a release (synchronize_and_free_events)
                    continue
                a = s.blocks[i][0]
            i = s.find(a)
            if s.blocks[i][0] != a:
                continue
            if e["a"] == "free_requested":
                if s.blocks[i][2] == "A":
                    s.blocks[i][2] = "P"
            else:
                if s.blocks[i][2] in ("A", "P"):
                    s.blocks[i][2] = "F"
                    s.merge(i)
                if e["addr"] in addr_map:
                    del addr_map[e["addr"]]
    out = dict(start=start, peak=allocator.peak, end=allocator.reserved, retries=allocator.retries,
               allocations=nalloc, mismatches=mism, first_mismatch=first_mis, log=allocator.log,
               requests=allocator.requests)
    if not swapped:
        # the simulated maps and unmaps against the trace's segment events (sizes in order; the unmaps of one
        # release compared as a set, since the allocator walks its pools in size order)
        tr = [(e["a"].split("_")[1], e["size"]) for e in ev if e["a"] in ("segment_map", "segment_unmap")]
        sm = [(k, n) for k, n, *_ in allocator.log if k in ("map", "unmap")]
        out.update(record_segment_events=len(tr), replay_segment_events=len(sm),
                   segments_identical=groups(tr) == groups(sm))
    return out


def record_reserved(d):
    """The record's reserved bytes from its segment events alone: at the start, at the peak, at the end, the seconds
    from the record's first event to the event that first reaches the peak, and from there to the next event that
    lowers the reserved bytes, or to the record's last event when none does."""
    ev = d["events"]
    net = 0
    for e in ev:
        if e["a"] in GROW:
            net += e["size"]
        elif e["a"] in SHRINK:
            net -= e["size"]
    end = sum(s["total"] for s in d["segments"])
    reserved = peak = end - net
    t0 = ev[0]["t"]
    at, lowered = t0, None
    for e in ev:
        if e["a"] in GROW:
            reserved += e["size"]
        elif e["a"] in SHRINK:
            reserved -= e["size"]
        else:
            continue
        if reserved > peak:
            peak, at, lowered = reserved, e["t"], None
        elif reserved < peak and lowered is None:
            lowered = e["t"]
    until = lowered if lowered is not None else ev[-1]["t"]
    return dict(start=end - net, peak=peak, end=end, peak_s=(at - t0) / 1e6, length_s=(until - at) / 1e6,
                lowered=lowered is not None)


def gib(n):
    return f"{n / GIB:.4f} GiB"


def report(k, path, d):
    """Print the readings of one record and return its replay on its own start layout and whether that replay
    matches the record."""
    rec = record_reserved(d)
    own = replay(d)
    print(f"record {k}: {path}")
    until = "until the reserved bytes fall" if rec["lowered"] else "until the record ends"
    print(f"  record: reserved {gib(rec['start'])} at the start, peak {gib(rec['peak'])} at {rec['peak_s']:.3f} s "
          f"for {rec['length_s']:.3f} s {until}, {gib(rec['end'])} at the end")
    same = "identical" if own["segments_identical"] else "DIFFERENT"
    print(f"  replay on its own start layout: {own['allocations']} allocations, {own['mismatches']} at another "
          f"segment or offset (first {own['first_mismatch']}); {own['record_segment_events']} maps and unmaps in "
          f"the record, {own['replay_segment_events']} in the replay, {same}")
    print(f"  replay: retries {own['retries']}, reserved {gib(own['start'])} at the start, peak {gib(own['peak'])}, "
          f"{gib(own['end'])} at the end")
    if own["requests"]:
        big = max(own["requests"], key=lambda r: r["size"])
        print(f"  replay: the largest request that maps new pages, {gib(big['size'])}, maps {gib(big['mapped'])}, "
              f"retry {'yes' if big['retry'] else 'no'}, new segment {'yes' if big['new_segment'] else 'no'}")
    ok = own["mismatches"] == 0 and own["segments_identical"] and own["peak"] == rec["peak"]
    if not ok:
        print(f"  FAIL: the replay does not reproduce record {k}")
    return own, ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help=f"a run folder that holds {RECORD}, or the record itself")
    parser.add_argument("other", nargs="?", help="a second record, for the swap of the two start layouts")
    args = parser.parse_args(argv)
    paths = [p for p in (args.run, args.other) if p]
    records = [load(p) for p in paths]
    owns, failed = [], False
    for k, (path, d) in enumerate(zip(paths, records), 1):
        own, ok = report(k, path, d)
        owns.append(own)
        failed |= not ok
    if len(records) == 2:
        first, second = records
        swaps = [replay(first, second)["peak"], replay(second, first)["peak"]]
        print("start layouts swapped: the reserved peak of each record's requests on each start layout")
        print(f"  requests of record 1: {gib(owns[0]['peak'])} on its own, {gib(swaps[0])} on record 2's")
        print(f"  requests of record 2: {gib(owns[1]['peak'])} on its own, {gib(swaps[1])} on record 1's")
        gap = max(abs(owns[0]["peak"] - swaps[0]), abs(owns[1]["peak"] - swaps[1]))
        print(f"  the same requests read up to {gib(gap)} apart on the two start layouts")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
