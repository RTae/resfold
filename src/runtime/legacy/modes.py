"""Choose how a run spends memory: store intermediate results, or recompute them, and where a tensor waits.

A model offers a ladder of rungs, fastest first. Each rung names a mode, says whether one large tensor
waits in host memory while the model does not read it (the offload), and carries the model's own settings.
A peak model predicts each rung's device need from the token count. The first rung whose need fits the
free memory runs. This module holds the parts that no model owns. The ladder, the peak models and the
settings come from the model package, for AF3 from ``src.models.af3.modes``.

    PeakModel            the device need of one rung, ``a + b*N + c*N**2`` GiB for N tokens
    Rung                 one step of the ladder
    RungCheck            one rung's predicted needs against the free device and host memory
    ModeDecision         the rung that runs, every rung's check and the reason, as a run records them
    choose_rung          the first rung whose needs fit, a pure function
    device_memory_gib    the device's total, free, reserved, allocated and non-PyTorch memory, and the headroom
    device_headroom_gib  the device memory a run can still take
    host_available_gib   the host memory a run can still take: MemAvailable and every cgroup limit
    ModeError            the mode flags contradict each other, or ``--mode auto`` cannot decide

``ModeError`` lives in ``runtime.residency``, beside the residency of a model's offload list. This module imports it, so
it stays importable from here.

The need of a rung is the larger of its fitted peak reserved and peak allocated memory, minus the memory
that the run holds before the forward (the weights and the batch). Reserved memory, not allocated memory,
runs out, and the allocated fit is a floor where the reserved fit extrapolates low. The device headroom is
the free memory plus the allocator's cached free blocks, read after the weights and the batch are on the
device. A rung fits when its need plus a margin is at most the headroom. The margin can differ per rung.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from src.runtime.constants import GIB, HOST_MARGIN_FRACTION, HOST_MARGIN_MIN_GIB, KIB
from src.runtime.legacy.residency import ModeError

__all__ = [
    "GIB", "MODES", "ModeDecision", "ModeError", "PeakModel", "Rung", "RungCheck", "check_mode", "choose_rung",
    "device_headroom_gib", "device_memory_gib", "host_available_gib", "host_margin_gib",
]

# A cgroup v1 memory limit at or above this value means no limit (the kernel writes 2**63 rounded down to a page).
_NO_LIMIT = 2**60


@dataclass(frozen=True)
class PeakModel:
    """The device need of one rung in GiB: ``a + b*N + c*N**2`` for ``N`` tokens."""

    a: float
    b: float
    c: float

    def need_gib(self, num_tokens: int) -> float:
        return self.a + self.b * num_tokens + self.c * num_tokens * num_tokens


@dataclass(frozen=True)
class Rung:
    """One step of a ladder. ``settings`` holds the model's keywords for this rung."""

    name: str
    mode: str
    offload: bool = False
    settings: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RungCheck:
    """One rung's predicted needs against the free memory.

    ``device_need_gib`` is None when no peak model covers the rung. ``margin_gib`` is the device margin
    that the check added to the need, and ``need_term`` names the part of the peak model that set the need.
    For an offload rung, ``host_need_gib`` is the ordinary host memory that the offloaded tensor takes,
    and ``fits_host`` is None when the host memory is unknown.
    """

    rung: str
    device_need_gib: float | None
    fits_device: bool | None
    host_need_gib: float | None = None
    fits_host: bool | None = None
    margin_gib: float | None = None
    need_term: str | None = None

    @property
    def fits(self) -> bool:
        """True only when the device need is known to fit and, for an offload rung, the host need too."""
        return self.fits_device is True and (self.host_need_gib is None or self.fits_host is True)

    def fits_unless_host_unknown(self) -> bool:
        """:attr:`fits`, except that an unknown host memory does not rule an offload rung out."""
        return self.fits_device is True and self.fits_host is not False


def host_margin_gib(host_need_gib: float) -> float:
    """The host memory kept free beside an offloaded tensor: 4 GiB or 10% of the tensor's host need.

    A Slurm cgroup that runs out kills the process without a Python error, so no handler can catch it.
    The margin covers the rest of the process.
    """
    return max(HOST_MARGIN_MIN_GIB, HOST_MARGIN_FRACTION * host_need_gib)


def _host_fits(need_gib: float, host_gib: float) -> bool:
    return need_gib + host_margin_gib(need_gib) <= host_gib


def choose_rung(ladder: Sequence[Rung], need_gib: Mapping[str, float | None], *, headroom_gib: float | None,
                margin_gib: float | Mapping[str, float], host_bytes: int = 0,
                host_gib: float | None = None) -> tuple[int | None, tuple[RungCheck, ...]]:
    """The index of the first rung of ``ladder`` whose needs fit, or None, and every rung's check.

    ``need_gib`` maps a rung's name to its predicted device need. A rung fits when that need plus its
    margin is at most ``headroom_gib``. ``margin_gib`` is one margin for every rung, or a margin per rung's
    name. An offload rung also needs ``host_bytes`` of ordinary host memory plus :func:`host_margin_gib`
    within ``host_gib``. Unknown host memory (``host_gib=None``) fits no offload rung. The function reads no
    device and no file.
    """
    checks = []
    for rung in ladder:
        need = need_gib.get(rung.name)
        margin = margin_gib.get(rung.name) if isinstance(margin_gib, Mapping) else margin_gib
        fits_device = None if need is None or headroom_gib is None or margin is None else need + margin <= headroom_gib
        host_need = fits_host = None
        if rung.offload:
            host_need = host_bytes / GIB
            fits_host = None if host_gib is None else _host_fits(host_need, host_gib)
        checks.append(RungCheck(rung.name, need, fits_device, host_need_gib=host_need, fits_host=fits_host,
                                margin_gib=None if need is None else margin))
    chosen = next((i for i, check in enumerate(checks) if check.fits), None)
    return chosen, tuple(checks)


@dataclass(frozen=True)
class ModeDecision:
    """The rung that runs and why.

    ``requested`` is ``"auto"`` or the mode the caller named. ``fits`` is None when no peak model covers
    the run. ``bit_identical_to_store`` says whether the model gives the same bits in every mode at this
    token count and with these settings, so that the choice of mode cannot change the output.
    ``calibration`` names the peak models' data, ``table_gpu`` and ``table_samples`` the GPU and the
    sample count of the table used. ``device_nontorch_gib`` is the device memory outside PyTorch when the
    headroom was read: the CUDA context, library handles and other processes. ``allocator`` is the run's
    CUDA memory allocator (``runtime.allocator``), which the table must share.
    """

    mode: str
    rung: str
    requested: str
    offload: bool
    settings: Mapping[str, object]
    fits: bool | None
    num_tokens: int
    num_samples: int
    device_headroom_gib: float | None
    host_available_gib: float | None
    margin_gib: float
    checks: tuple[RungCheck, ...]
    calibration: str | None
    table_samples: int | None
    bit_identical_to_store: bool
    reason: str
    warnings: tuple[str, ...] = ()
    table_gpu: str | None = None
    device_nontorch_gib: float | None = None
    allocator: str | None = None

    def prediction(self) -> dict:
        """Every rung's predicted need and margin, the headroom, the host numbers and the calibration."""
        def host_margin(check):
            return None if check.host_need_gib is None else host_margin_gib(check.host_need_gib)

        return {
            "calibration": self.calibration, "table_gpu": self.table_gpu, "table_samples": self.table_samples,
            "allocator": self.allocator, "num_tokens": self.num_tokens, "num_samples": self.num_samples, "rung": self.rung,
            "fits": self.fits, "device_headroom_gib": self.device_headroom_gib, "margin_gib": self.margin_gib,
            "device_nontorch_gib": self.device_nontorch_gib, "host_available_gib": self.host_available_gib,
            "rungs": {c.rung: {"device_need_gib": c.device_need_gib, "need_term": c.need_term,
                               "margin_gib": c.margin_gib, "fits_device": c.fits_device,
                               "host_need_gib": c.host_need_gib,
                               "host_margin_gib": host_margin(c),
                               "fits_host": c.fits_host} for c in self.checks},
            "warnings": list(self.warnings),
        }

    def record(self) -> dict:
        """The keys that a run's output and status files carry."""
        return {"mode": self.mode, "mode_requested": self.requested, "mode_reason": self.reason,
                "mode_prediction": self.prediction(), "bit_identical_to_store": self.bit_identical_to_store}

    def summary(self) -> str:
        """Lines to print: the decision, then one line per rung."""

        def gib(value):
            return "?" if value is None else f"{value:.2f}"

        lines = [f"mode {self.mode} (rung {self.rung}, requested {self.requested}): {self.reason}",
                 f"  tokens {self.num_tokens}  samples {self.num_samples}  device headroom "
                 f"{gib(self.device_headroom_gib)} GiB  base margin {self.margin_gib:.2f} GiB  host available "
                 f"{gib(self.host_available_gib)} GiB  allocator {self.allocator}  calibration "
                 f"{self.calibration} ({self.table_gpu}, {self.table_samples} samples)"]
        for c in self.checks:
            host = "" if c.host_need_gib is None else f"  host {gib(c.host_need_gib)} GiB fits {c.fits_host}"
            lines.append(f"  {c.rung:18s} device need {gib(c.device_need_gib)} GiB ({c.need_term}) margin "
                         f"{gib(c.margin_gib)} GiB fits {c.fits_device}{host}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def device_memory_gib(device=None) -> dict[str, float]:
    """The device's memory in GiB: total, free, PyTorch's reserved and allocated, the rest, and the headroom.

    ``torch.cuda.mem_get_info`` gives the free memory of the whole device. ``nontorch_gib`` is
    ``total - free - reserved``: the CUDA context, library handles and workspaces outside PyTorch's cache,
    and any other process. ``headroom_gib`` is :func:`device_headroom_gib`.
    """
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    allocated = torch.cuda.memory_allocated(device)
    return {"total_gib": total / GIB, "free_gib": free / GIB, "reserved_gib": reserved / GIB,
            "allocated_gib": allocated / GIB, "nontorch_gib": (total - free - reserved) / GIB,
            "headroom_gib": (free + reserved - allocated) / GIB}


def device_headroom_gib(device=None) -> float:
    """The device memory that a run can still take, in GiB: free memory plus the allocator's cached blocks.

    ``torch.cuda.mem_get_info`` gives the free memory of the whole device, so another process's memory and
    the CUDA context are already outside it. The allocator's reserved but unallocated blocks are free to
    this process. Read it after the weights and the batch are on the device.
    """
    return device_memory_gib(device)["headroom_gib"]


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _stat_value(path: Path, key: str) -> int:
    try:
        for line in path.read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_paths(proc_cgroup: Path) -> tuple[str | None, str | None]:
    """The v1 memory path and the v2 path of this process, from ``/proc/self/cgroup``."""
    v1 = v2 = None
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return None, None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            v2 = path
        elif "memory" in controllers.split(","):
            v1 = path
    return v1, v2


def _ancestors(path: str):
    """``/a/b/c`` gives ``a/b/c``, ``a/b``, ``a`` and ``""``, the cgroup and each parent up to the root."""
    parts = [p for p in path.split("/") if p]
    for i in range(len(parts), -1, -1):
        yield "/".join(parts[:i])


def _cgroup_room(root: Path, path: str, limit_file: str, usage_file: str, inactive_key: str) -> list[int]:
    """``limit - (usage - inactive file cache)`` in bytes for the cgroup at ``path`` and every parent.

    The kernel reclaims inactive file cache before it kills a process, so that cache counts as free, as
    ``docker stats`` counts it. A limit whose usage cannot be read still caps the room at the limit itself.
    """
    rooms = []
    for rel in _ancestors(path):
        folder = root / rel if rel else root
        limit = _read_int(folder / limit_file)
        if limit is None or limit >= _NO_LIMIT:
            continue
        usage = _read_int(folder / usage_file)
        if usage is None:
            rooms.append(limit)
            continue
        inactive = _stat_value(folder / "memory.stat", inactive_key)
        rooms.append(limit - max(usage - inactive, 0))
    return rooms


def host_available_gib(meminfo: str | Path = "/proc/meminfo", proc_cgroup: str | Path = "/proc/self/cgroup",
                       cgroup_root: str | Path = "/sys/fs/cgroup") -> float | None:
    """The host memory that this process can still take, in GiB, or None when it cannot be read.

    It is the smallest of ``MemAvailable`` in ``/proc/meminfo`` and the room left under every memory limit
    of this process's cgroup and its parents: ``memory.max`` for cgroup v2, ``memory.limit_in_bytes`` for
    the v1 memory controller. A Slurm job's ``--mem`` is such a limit. Without ``/proc/meminfo``, for
    example on macOS, the result is None.
    """
    available = None
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                fields = line.split()
                available = int(fields[1]) * (KIB if len(fields) < 3 or fields[2] == "kB" else 1)
                break
    except (OSError, ValueError, IndexError):
        return None
    if available is None:
        return None
    root = Path(cgroup_root)
    v1, v2 = _cgroup_paths(Path(proc_cgroup))
    rooms = []
    if v1 is not None:
        rooms += _cgroup_room(root / "memory", v1, "memory.limit_in_bytes", "memory.usage_in_bytes",
                              "total_inactive_file")
    if v2 is not None:
        rooms += _cgroup_room(root, v2, "memory.max", "memory.current", "inactive_file")
    return max(min([available, *rooms]), 0) / GIB


# The modes of a port's diffusion: "store" keeps the token transformer's pair logits for every block, and "recompute"
# builds them again in each block.
MODES = ("store", "recompute")


def check_mode(mode: str) -> None:
    """Raises ``ValueError`` when ``mode`` is not one of :data:`MODES`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
