"""Time AF3-torch kit trunk operations through instance hooks.

Instance hooks survive the kit's class-forward patches and exclude the confidence Pairformer.
CUDA events record on the current stream; one synchronization at item end resolves their times.
Completed items are written atomically so a later time limit does not discard them.
"""

import atexit
import json
import os
import sys
import time

SCHEMA = 1
BLOCK_OPS = {
    "triangle_multiplication_outgoing": "trimul_out",
    "triangle_multiplication_incoming": "trimul_in",
    "pair_attention1": "triatt_start",
    "pair_attention2": "triatt_end",
    "pair_transition": "pair_transition",
    "single_attention_": "single_attention",
    "single_transition": "single_transition",
}
MODULE_OPS = ("msa_module", "template_module", "trunk")


class _CpuEvent:
    def __init__(self):
        self.t = None

    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000.0


def find_evoformer(model):
    evo = getattr(model, "evoformer", None)
    if evo is not None and hasattr(evo, "trunk_pairformer"):
        return evo
    for m in getattr(model, "modules", lambda: [])():
        if hasattr(m, "trunk_pairformer") and hasattr(m, "msa_stack"):
            return m
    return None


class Profiler:
    def __init__(self, torch, out_dir, clock=None):
        self.torch = torch
        self.out_dir = out_dir
        cuda = clock != "cpu" and torch.cuda.is_available()
        self.clock = "cuda_event" if cuda else "cpu"
        self.items = []
        self.attached = None
        self.handles = []
        self.loaded_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._reset_item()
        atexit.register(self.write)

    def _event(self):
        e = self.torch.cuda.Event(enable_timing=True) if self.clock == "cuda_event" else _CpuEvent()
        e.record()
        return e

    def _reset_item(self):
        self.spans = []           # (pass, block, op, start, end)
        self.open = {}            # (block, op) -> [start events]
        self.passes = {k: 0 for k in MODULE_OPS}
        self.pt_end = {}          # block -> event at the end of its pair transition
        self.current = None

    def attach(self, model):
        if self.attached is not None:
            return
        evo = find_evoformer(model)
        if evo is None:
            self.attached = "no_evoformer"
            return
        blocks = list(evo.trunk_pairformer)
        for i, block in enumerate(blocks):
            for attr, op in BLOCK_OPS.items():
                sub = getattr(block, attr, None)
                if sub is not None:
                    self._hook_op(sub, i, op)
        self._hook_span(blocks[0], blocks[-1], "trunk")
        msa = list(getattr(evo, "msa_stack", []))
        if msa:
            self._hook_span(msa[0], msa[-1], "msa_module")
        if getattr(evo, "template_embedding", None) is not None:
            self._hook_span(evo.template_embedding, evo.template_embedding, "template_module")
        self.attached = f"trunk_blocks={len(blocks)}"

    def _hook_op(self, module, block, op):
        def pre(mod, args):
            if self.current is not None and op != "single_attention":
                self.open.setdefault((block, op), []).append(self._event())

        def post(mod, args, out):
            if self.current is None:
                return
            end = self._event()
            if op == "single_attention":
                start = self.pt_end.get(block)
            else:
                stack = self.open.get((block, op)) or [None]
                start = stack.pop()
            if op == "pair_transition":
                self.pt_end[block] = end
            if start is not None:
                self.spans.append((self.passes["trunk"], block, op, start, end))

        self.handles.append(module.register_forward_pre_hook(pre))
        self.handles.append(module.register_forward_hook(post))

    def _hook_span(self, first, last, op):
        def pre(mod, args):
            if self.current is not None:
                self.passes[op] += 1
                self.open.setdefault((None, op), []).append(self._event())

        def post(mod, args, out):
            if self.current is None:
                return
            stack = self.open.get((None, op)) or [None]
            start = stack.pop()
            if start is not None:
                self.spans.append((self.passes[op], None, op, start, self._event()))

        self.handles.append(first.register_forward_pre_hook(pre))
        self.handles.append(last.register_forward_hook(post))

    def begin_item(self, name, seed):
        self._reset_item()
        self.current = {"index": len(self.items), "name": name, "seed": seed}

    def end_item(self):
        if self.current is None:
            return
        if self.clock == "cuda_event":
            self.torch.cuda.synchronize()
        rows = {}
        for pas, block, op, start, end in self.spans:
            row = rows.setdefault((pas, block, op), {"pass": pas, "block": block, "op": op, "calls": 0, "ms": 0.0})
            row["calls"] += 1
            row["ms"] += float(start.elapsed_time(end))
        item = dict(self.current, passes=self.passes["trunk"],
                    ops=[dict(r, ms=round(r["ms"], 4)) for r in rows.values()])
        self.items.append(item)
        self._reset_item()
        self.write()

    def write(self):
        if not self.out_dir:
            return
        rec = {"schema": SCHEMA, "pid": os.getpid(), "argv0": sys.argv[0] if sys.argv else "",
               "loaded_utc": self.loaded_utc, "clock": self.clock, "attached": self.attached, "items": self.items}
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"opprof_{os.getpid()}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)


def wrap_forward_samples(orig, out_dir):
    """The kit's _forward_samples(A, model, batch, seed, torch, ..., item=None, ...) with one profiled item per call."""
    state = {}

    def _forward_samples(A, model, batch, seed, torch, *args, **kwargs):
        prof = state.get("p")
        if prof is None:
            prof = state["p"] = Profiler(torch, out_dir)
        prof.attach(model)
        item = kwargs.get("item") or {}
        prof.begin_item(item.get("name"), item.get("seed", seed))
        try:
            return orig(A, model, batch, seed, torch, *args, **kwargs)
        finally:
            prof.end_item()

    _forward_samples.__wrapped__ = orig
    return _forward_samples
