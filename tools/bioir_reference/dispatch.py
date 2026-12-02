"""Count BioIR's fused kernels in each forward, and refuse a forward that ran off the GPU.

Stop rule 5 of Tier 2 on the H100 (note/6-archive/benchmark-v2-gate/03-tier-2.md): every
parameter and every output tensor lies on the GPU, and each forward calls BioIR's CuTeDSL triangle attention on CUDA
tensors at least once. On an H100 in BF16, BioIR picks CuTeDSL for triangle and pair attention
(benchmarks-models/bioir/bionemo_ir/_torch/attention_backend/utils.py:33-75). The guard counts the calls of both kernels.

It also records the route of each fused output gate of triangle multiplication: CuTe, cuEquivariance or plain
PyTorch (benchmarks-models/bioir/bionemo_ir/_torch/custom_ops/dual_gemm_x0_x1/ops.py:112-171). Each triangle multiplication keeps the
operation that it chose when it was built (benchmarks-models/bioir/bionemo_ir/_torch/layers/triangle_nodes.py:378-384), so the guard
wraps the selector before the model is built.

BioIR's confidence head prints and replaces every error of its TM-score block, as native Boltz-2 does
(benchmarks-models/bioir/bionemo_ir/_torch/modules/boltz/confidence.py:145-155). The guard raises such a memory failure again after
the forward (tools/tier2_reference/measurement.py, Swallowed).
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

ROUTES = {"_invoke_cute_dual_gemm_x0_x1": "cute", "_invoke_cuequiv_dual_gemm_x0_x1": "cuequiv",
          "_invoke_vanilla_dual_gemm_x0_x1": "vanilla"}
TRIANGLE_ON_GPU = "triangle_attention.cuda"
_ABSENT = object()


def tensors(value: Any, path: str = "output") -> Iterator[tuple[str, Any]]:
    """Every tensor of a nested output, with its path."""
    import torch

    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensors(item, f"{path}[{index}]")


class Dispatch:
    """The patches and counters of one BioIR process. Use it as a context manager around model construction and
    the measured forwards."""

    def __init__(self, on_gpu: Callable[[Any], bool] | None = None) -> None:
        self.counts: Counter = Counter()
        self.selected: Counter = Counter()
        self.forwards: list[dict[str, int]] = []
        self.model: dict[str, Any] = {}
        self.replaced: list[dict[str, Any]] = []
        # The runner puts benchmarks/ on the path, which the shared measurement module needs
        from tools.tier2_reference.measurement import Swallowed

        self.swallowed = Swallowed()
        self._on_gpu = on_gpu or (lambda tensor: tensor.is_cuda)
        self._restore: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> Dispatch:
        from bionemo_ir._torch.attention_backend.pairwise_attention.cutedsl import (
            PairwiseAttentionCuTeLeftMask,
        )
        from bionemo_ir._torch.attention_backend.triangle_attention.cutedsl import (
            TriangleAttentionCuTeLeftMask,
        )
        from bionemo_ir._torch.layers import triangle_nodes
        from bionemo_ir._torch.modules.boltz import confidence

        try:
            self._patch(TriangleAttentionCuTeLeftMask, "forward", self._counted("triangle_attention"))
            self._patch(PairwiseAttentionCuTeLeftMask, "forward", self._counted("pairwise_attention"))
            self._patch(triangle_nodes, "get_dual_gemm_x0_x1_op", self._selector)
            self._patch(confidence, "print", lambda original: self.swallowed.print)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc_info: Any) -> None:
        while self._restore:
            owner, name, original = self._restore.pop()
            if original is _ABSENT:
                delattr(owner, name)
            else:
                setattr(owner, name, original)

    def _patch(self, owner: Any, name: str, make: Callable[[Any], Any]) -> None:
        original = owner.__dict__.get(name, _ABSENT) if isinstance(owner, type) else getattr(owner, name, _ABSENT)
        replacement = make(None if original is _ABSENT else original)
        self._restore.append((owner, name, original))
        setattr(owner, name, replacement)

    def _counted(self, name: str) -> Callable[[Any], Any]:
        def make(original: Any) -> Any:
            if original is None:
                raise RuntimeError(f"BioIR's {name} backend defines no forward of its own")

            def invoke(module: Any, *args: Any, **kwargs: Any) -> Any:
                q = args[0] if args else kwargs.get("q")
                self.counts[f"{name}.{'cuda' if q is not None and self._on_gpu(q) else 'off_gpu'}"] += 1
                return original(module, *args, **kwargs)
            return invoke
        return make

    def _selector(self, original: Any) -> Callable[..., Any]:
        def select(*args: Any, **kwargs: Any) -> Any:
            operation = original(*args, **kwargs)
            name = getattr(operation, "__name__", type(operation).__name__)
            route = ROUTES.get(name, name)
            self.selected[route] += 1

            def counted(*values: Any, **keywords: Any) -> Any:
                self.counts[f"dual_gemm_x0_x1.{route}"] += 1
                return operation(*values, **keywords)
            counted.__name__ = name
            return counted
        return select

    def model_ready(self, model: Any) -> None:
        """Refuse a model with any parameter or buffer off the GPU, and record its dtypes and kernel choices."""
        named = list(itertools.chain(model.named_parameters(), model.named_buffers()))
        off = [name for name, tensor in named if not self._on_gpu(tensor)]
        if off:
            raise RuntimeError(f"BioIR left {len(off)} of {len(named)} parameters and buffers off the GPU, "
                               f"first {off[0]}")
        self.model = dict(
            parameters_and_buffers=len(named),
            parameter_dtypes=dict(Counter(str(parameter.dtype) for parameter in model.parameters())),
            attention_backends=dict(Counter(str(module.attn_backend) for module in model.modules()
                                            if hasattr(module, "attn_backend"))),
            dual_gemm_x0_x1_selected=dict(self.selected))

    def forward(self, call: Callable[[], Any]) -> Any:
        """Run one forward, then refuse it without CuTeDSL triangle attention on CUDA or with an output off the
        GPU. A memory failure that the native code replaced raises first, so its record shows the memory failure."""
        before = Counter(self.counts)
        output = call()
        self.forwards.append({key: count - before[key] for key, count in self.counts.items()
                              if count != before[key]})
        self.replaced.extend(self.swallowed.check())
        if self.forwards[-1].get(TRIANGLE_ON_GPU, 0) < 1:
            raise RuntimeError("BioIR's forward ran no CuTeDSL triangle attention on CUDA tensors "
                               "(stop rule 5 of Tier 2 on the H100)")
        off = [path for path, tensor in tensors(output) if not self._on_gpu(tensor)]
        if off:
            raise RuntimeError(f"BioIR's forward left {len(off)} output tensors off the GPU, first {off[0]}")
        return output

    def record(self) -> dict[str, Any]:
        return dict(model=self.model, forwards=self.forwards, totals=dict(self.counts),
                    replaced_errors=self.replaced, routes=dict(ROUTES),
                    count_semantics="calls per forward of each CuTeDSL attention backend by the device of its query, "
                                    "and of each fused output gate of triangle multiplication by its route")


def cuda_peaks() -> tuple[int, int]:
    """PyTorch's allocated and reserved peaks in bytes since their last reset, on the current card."""
    import torch

    return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()


class GraphDispatch(Dispatch):
    """Dispatch for BioIR Boltz-2 with BioIR's default CUDA graph of the diffusion module.

    BioIR wraps the diffusion module in a tracker. Per input shape, the tracker warms up, captures a graph and then
    replays it. It runs the module eager above 1024 tokens and after a failed capture or replay
    (benchmarks-models/bioir/bionemo_ir/_torch/graph_optimization/cuda_graph/runtime.py:243-330,370-463,494-512). The guard counts the
    tracker's calls by route. It fails a forward that ran the module eager or replayed no graph (stop rule 7 of the
    gate's part "OpenFold3 preview2 and the BioIR CUDA graph"). A replayed graph runs no Python, so the attention
    counts of the diffusion module stop at its capture. Only triangle attention, which runs in the trunk, stays
    required in each forward.

    Each warmup call resets PyTorch's peak counters inside the measured forward (runtime.py:346-349), and the first
    forward makes three of them (benchmarks-models/bioir/bionemo_ir/_torch/graph_optimization/config.py:346-347). So the forward's own
    peak would leave out the trunk. The guard reads both peaks before each warmup call and keeps their maximum for
    each forward. The forward's true peak is the larger of that value and the forward's own peak. BioIR's reset
    stays, as its capture check reads the peak after it (runtime.py:362-363,398-399).
    """

    COUNTED = ("forward", "_warmup_call", "_capture_call", "_replay_call", "_replay", "_revert_to_eager")
    ROUTED = ("graph.warmup_call", "graph.capture_call", "graph.replay_call")
    GIB = 2**30

    def __init__(self, on_gpu: Callable[[Any], bool] | None = None,
                 peaks: Callable[[], tuple[int, int]] | None = None) -> None:
        super().__init__(on_gpu)
        self.graph_forwards: list[dict[str, Any]] = []
        self._trackers: list[tuple[str, Any]] = []
        self._tracker_cls: Any = None
        self._peaks = peaks or cuda_peaks
        self._before_reset = dict(allocated=0, reserved=0, resets=0)

    def __enter__(self) -> GraphDispatch:
        super().__enter__()
        try:
            from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphOptimizationTracker

            self._tracker_cls = CUDAGraphOptimizationTracker
            for name in self.COUNTED:
                self._patch(CUDAGraphOptimizationTracker, name, self._graph_counted(name))
        except BaseException:
            self.__exit__()
            raise
        return self

    def _graph_counted(self, name: str) -> Callable[[Any], Any]:
        def make(original: Any) -> Any:
            if original is None:
                raise RuntimeError(f"BioIR's graph tracker defines no {name} of its own")

            def invoke(tracker: Any, *args: Any, **kwargs: Any) -> Any:
                if name == "_warmup_call":   # read the peaks that BioIR's warmup call is about to reset
                    allocated, reserved = self._peaks()
                    before = self._before_reset
                    before.update(allocated=max(before["allocated"], allocated),
                                  reserved=max(before["reserved"], reserved), resets=before["resets"] + 1)
                result = original(tracker, *args, **kwargs)
                self.counts["graph.replay_failed" if name == "_replay" and result is False
                            else f"graph.{name.lstrip('_')}"] += 1
                return result
            return invoke
        return make

    def model_ready(self, model: Any) -> None:
        """Also refuse a model whose diffusion module no graph tracker wraps, and record each tracker's routine."""
        super().model_ready(model)
        self._trackers = [(name, module) for name, module in model.named_modules()
                          if isinstance(module, self._tracker_cls)]
        if not self._trackers:
            raise RuntimeError("BioIR's default CUDA graph wrapped no module of the model")
        self.model["graph_trackers"] = {name: repr(getattr(module, "graph_optimization_config", None))[:4000]
                                        for name, module in self._trackers}

    def graph_states(self) -> dict[str, Any]:
        """The state of each graph key of each tracker, and the count of keys that fell back to eager for good."""
        return {name: dict(keys=[dict(key=str(key)[:160], state=state.preparation_state.name,
                                      previous_calls=state.num_prev_calls_by_input_key)
                                 for key, state in list(module.graph_state_by_key.items())],
                           eager_keys=sum(bool(flag) for flag in module.fallback_to_eager_by_key.values()))
                for name, module in self._trackers}

    def forward(self, call: Callable[[], Any]) -> Any:
        self._before_reset = dict(allocated=0, reserved=0, resets=0)
        output = super().forward(call)
        counts = self.forwards[-1]
        calls = counts.get("graph.forward", 0)
        eager = calls - sum(counts.get(key, 0) for key in self.ROUTED)
        states = self.graph_states()
        before = self._before_reset
        self.graph_forwards.append(dict(calls=calls, eager_calls=eager, replays=counts.get("graph.replay", 0),
                                        peak_resets=before["resets"],
                                        allocated_peak_before_reset_gib=before["allocated"] / self.GIB,
                                        reserved_peak_before_reset_gib=before["reserved"] / self.GIB, states=states))
        if (calls < 1 or eager or counts.get("graph.replay", 0) < 1 or counts.get("graph.revert_to_eager")
                or counts.get("graph.replay_failed") or any(state["eager_keys"] for state in states.values())):
            raise RuntimeError("BioIR's diffusion module ran eager or replayed no CUDA graph in this forward "
                               f"({calls} calls, {eager} eager; stop rule 7 of the OpenFold3 part)")
        return output

    def record(self) -> dict[str, Any]:
        return {**super().record(), "graph": dict(
            per_forward=self.graph_forwards,
            semantics="graph.forward counts the tracker's calls; warmup, capture and replay calls route them; the "
                      "rest ran eager. graph.replay counts graph replays, one inside each capture",
            peak_semantics="each warmup call resets PyTorch's peak counters inside the forward. *_before_reset_gib is "
                           "the largest peak read before such a reset in the forward, peak_resets their count. The "
                           "forward's true peak is the larger of it and the forward's own peak. A replay allocates "
                           "nothing: its tensors sit in the graph's pool, which the reserved peak counts and the "
                           "allocated peak does not")}
