"""AF3's two execution modes, the ladder of rungs over them, and ``--mode auto``.

Store mode keeps the token transformer's pair logits of the whole sampling run on the device, and every
denoiser call reads them (``cache_pair_logits=True``, ``diffusion.diffusion_static``). Recompute mode keeps the
normalized pair conditioning instead, 128 values per token pair instead of 384, and projects one
super-block's logits in each denoiser call (``cache_pair_logits=False``, ``diffusion.diffusion_transformer``).
Recompute mode also runs triangle multiplication in bands of 256 rows (``FastPolicy.trimul_band_rows``,
``runtime/policy.py:36``). Both modes project the pair logits on the same fixed-tile Triton product
(``diffusion.TOKEN_BIAS_PROJECTIONS``), so the logits have the same bits in both. Either mode can move the
trunk pair to ordinary host memory while the sampler runs (``pair:diffusion``, the sampler's ``offload_pair``, and
``runtime/memory.py:29``). The pair is BF16 under the official precision
(``config.py:72``), so it takes ``N*N*128*2`` bytes there.

The ladder, fastest first: store, store with ``pair:diffusion``, recompute, recompute with ``pair:diffusion``.
Recompute costs about a quarter of the whole run at 5376 tokens and 200 steps. The order of store with
``pair:diffusion`` and recompute is inferred: no paired timing of the two exists yet.

``--mode auto`` runs the first rung whose predicted device need plus a margin fits the device headroom
(``runtime.modes``). The margin is 2 GiB. It grows by 5% of the need when the length is above the largest
length that the table calibrated for the rung, or when the table was measured on another GPU. An offload
rung also needs the pair's host memory plus a host margin. Unknown host memory rules out the offload rungs,
unless ``--offload pair:diffusion`` asks for the offload: then the device alone decides. When no rung fits, auto runs
the last rung that the host memory allows and warns. A mode named explicitly always runs, and the decision
then only warns.

The device needs come from ``memory_model.json`` beside this file, which ``benchmarks/run/fit_memory_model.py``
writes from measured peaks. It holds one table per GPU, diffusion sample count and CUDA memory allocator
(``runtime/allocator.py``: expandable segments or PyTorch's default allocator). A rung's need is the
larger of its reserved fit and its allocated fit, because reserved memory never falls below allocated
memory. An offload rung's need is the larger of its base rung's need less the BF16 pair and the trunk
phase's need: the trunk runs before the offload, with the pair on the device. A request takes only a table
of its own allocator: the table of the running GPU, else the H100 table with a warning, and the smallest
calibrated sample count at or above its own. Without one, auto refuses and says how to select an allocator
that has a table or to name a mode. The tables hold one protocol besides the allocator (``protocol`` in the
file: the Triton kernels, the official precision, bands of 128 rows, the denoiser in a CUDA graph and the
cache release of the diffusion phase), so auto refuses every other setting.

``--offload`` names the tensors in host memory as one list (``src/runtime/offload_list.py``, AF3's items in
``offload_rules.py``), with ``--chain``, ``--sampler-bands``, ``--template-output`` and ``--prefetch`` beside it.
:func:`mode_request` checks it and keeps it in ``ModeRequest.offload``, and ``residency.residency_from_offload`` turns
it into the run's residency. Only ``pair:diffusion`` has a memory table, so auto refuses every other item and setting.
A pair in pinned host memory runs the atom encoder's pair conditioning and the pair logits of the denoiser in bands. In
recompute mode each denoiser call projects the logits one band of query rows at a time, and in store mode the sampler
builds their cache one band of token rows at a time (``diffusion.py``, ``sample_diffusion``'s ``offload_whole`` and
``host_pair``, and ``model.Model``'s ``offload_whole_template`` and ``offload_whole_trunk``). In store mode the pair in
host memory in the trunk also needs ``--trimul-band``: one band of triangle multiplication copies the whole grid to the
GPU (:func:`mode_request`).

``--diffusion-cache bf16`` keeps the token transformer's diffusion cache in BF16, in either mode (``diffusion.py``,
``sample_diffusion``'s ``cache_dtype``). The default, ``float32``, passes nothing. No table covers BF16, so auto refuses
it, as does ``--kernels reference``, which has no flash attention backend.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from src.kernels.constants import TRITON_DIVISIBILITY
from src.models.af3.offload_rules import RULES as OFFLOAD_RULES
from src.runtime.allocator import allocator_name, selecting
from src.runtime.legacy import offload_list
from src.runtime.legacy.modes import (
    GIB,
    ModeDecision,
    ModeError,
    PeakModel,
    Rung,
    choose_rung,
    device_memory_gib,
    host_available_gib,
    host_margin_gib,
)
from src.runtime.legacy.offload_list import Offload, OffloadError
from src.runtime.packed_logits import PACKED_LOGIT_FORMATS

__all__ = [
    "DEVICE_MARGIN_GIB", "DIFFUSION_CACHES", "DIFFUSION_CACHE_CHOICES", "EXTRAPOLATION_MARGIN", "FALLBACK_GPU",
    "LADDER", "MEMORY_MODEL", "MODES", "ModeError",
    "ModeRequest", "PAIR_CHANNELS", "PROTOCOL",
    "RECOMPUTE_TRIMUL_BAND", "add_mode_arguments", "auto_table", "calibrated_samples", "load_memory_model",
    "mode_request", "protocol_mismatches", "resolve_mode", "resolve_on_device", "run_settings", "rung_need_gib",
    "select_table",
]

MODES = ("store", "recompute")
RECOMPUTE_TRIMUL_BAND = 256        # the rows of one band of triangle multiplication in recompute mode
# --diffusion-cache: dense dtypes (diffusion.CACHE_DTYPES), float32 the default; packed formats join in CHOICES.
DIFFUSION_CACHES = {"float32": torch.float32, "bf16": torch.bfloat16}
DIFFUSION_CACHE_CHOICES = (*DIFFUSION_CACHES, *PACKED_LOGIT_FORMATS)
PAIR_CHANNELS = 128                # AF3's pair channels (config.py, OfficialAF3Config.pair_channel)
MEMORY_MODEL = Path(__file__).with_name("memory_model.json")
MEMORY_MODEL_FORMAT = 3            # 3: each table names its allocator
DEVICE_MARGIN_GIB = 2.0            # the device memory that auto keeps free above a rung's predicted need
EXTRAPOLATION_MARGIN = 0.05        # of the need, above the largest calibrated length or on another GPU
FALLBACK_GPU = "H100 PCIe"         # the table for a GPU without its own
# The settings under which the tables were measured, as memory_model.json's "protocol" records them.
PROTOCOL = {"kernels": "triton", "precision": "official", "band_rows": 128, "cuda_graph": True,
            "release_cache": True}

LADDER = (
    Rung("store", "store", False, {"cache_pair_logits": True, "trimul_band_rows": None}),
    Rung("store+offload-diffusion", "store", True, {"cache_pair_logits": True, "trimul_band_rows": None}),
    Rung("recompute", "recompute", False, {"cache_pair_logits": False, "trimul_band_rows": RECOMPUTE_TRIMUL_BAND}),
    Rung("recompute+offload-diffusion", "recompute", True,
         {"cache_pair_logits": False, "trimul_band_rows": RECOMPUTE_TRIMUL_BAND}),
)
_RUNGS = {rung.name: rung for rung in LADDER}


@functools.lru_cache(maxsize=4)
def _load(path: str) -> dict:
    model = json.loads(Path(path).read_text())
    if model.get("format_version") != MEMORY_MODEL_FORMAT or not isinstance(model.get("tables"), list):
        raise ValueError(f"{path} is not a memory model of format {MEMORY_MODEL_FORMAT}")
    return model


def load_memory_model(path: str | Path | None = None) -> dict:
    """The memory model file, ``memory_model.json`` beside this module by default.

    Raises ``OSError`` when the file cannot be read and ``ValueError`` when it is not a memory model.
    """
    return _load(str(Path(path) if path is not None else MEMORY_MODEL))


def _gpu_key(name: str | None) -> str:
    """``"NVIDIA H100 PCIe"`` and ``"H100 PCIe"`` give the same key, as do ``"NVIDIA GeForce RTX 4090"`` and
    ``"RTX 4090"``."""
    return re.sub(r"^(nvidia\s+)?(geforce\s+)?", "", " ".join(str(name or "").split()).casefold())


def _complete(table: Mapping) -> bool:
    return all(name in table.get("rungs", {}) for name in _RUNGS)


def _tables(memory_model: Mapping, allocator: str) -> list[dict]:
    """The complete tables of ``allocator``."""
    return [t for t in memory_model.get("tables", []) if _complete(t) and t.get("allocator") == allocator]


def select_table(memory_model: Mapping, num_samples: int, gpu: str | None = None, *,
                 allocator: str) -> tuple[dict | None, bool]:
    """The table for ``num_samples`` samples on ``gpu`` under ``allocator``, and whether it was measured on
    that GPU.

    Only the tables of ``allocator`` count. The running GPU's own tables come first, then those of the
    fallback GPU (``fallback_gpu``, the H100). Within one GPU the smallest calibrated sample count at or above
    ``num_samples`` wins: a table of more samples than the run draws overestimates its need, so it is the
    safe choice. ``gpu=None`` takes the fallback GPU's tables as the device's own. ``(None, False)`` when no
    table covers the request.
    """
    fallback = memory_model.get("fallback_gpu") or FALLBACK_GPU
    tables = _tables(memory_model, allocator)
    searches = [(True, fallback)] if gpu is None else [(True, gpu), (False, fallback)]
    for own, name in searches:
        candidates = sorted((t for t in tables if _gpu_key(t["gpu"]) == _gpu_key(name)
                             and int(t["samples"]) >= num_samples), key=lambda t: int(t["samples"]))
        if candidates:
            return candidates[0], own or _gpu_key(name) == _gpu_key(gpu)
    return None, False


def calibrated_samples(memory_model: Mapping, num_samples: int, gpu: str | None = None, *,
                       allocator: str) -> int | None:
    """The sample count of the table that :func:`select_table` picks, or None."""
    table, _ = select_table(memory_model, num_samples, gpu, allocator=allocator)
    return None if table is None else int(table["samples"])


def protocol_mismatches(run: Mapping | None, memory_model: Mapping) -> list[str]:
    """Each setting of ``run`` that differs from the tables' protocol, as ``"name value (the tables: value)"``.

    ``run`` holds the keys of :data:`PROTOCOL`. None means a run that meets the protocol.
    """
    if run is None:
        return []
    protocol = memory_model.get("protocol") or PROTOCOL
    return [f"{key} {run[key]!r} (the tables: {value!r})" for key, value in protocol.items()
            if key in run and run[key] != value]


def _quadratic(entry: Mapping) -> PeakModel:
    return PeakModel(float(entry["a"]), float(entry["b"]), float(entry["c"]))


def rung_need_gib(table: Mapping, name: str, num_tokens: int) -> tuple[float, str]:
    """The predicted device need of rung ``name`` in GiB, and the term that sets it.

    A fitted rung takes the larger of its reserved fit and its allocated fit. An offload rung (an entry
    with a ``base``) takes the largest of its base rung's fits less the BF16 pair and its trunk-phase fit.
    """
    rungs = table["rungs"]
    entry = rungs[name]
    n = num_tokens
    if "base" in entry:
        base = rungs[entry["base"]]
        pair = float(entry["pair_bytes_per_token_pair"]) * n * n / GIB
        terms = {f"{kind} less the pair": _quadratic(base[kind]).need_gib(n) - pair
                 for kind in ("reserved", "allocated") if base.get(kind)}
        if entry.get("trunk"):
            terms["trunk phase"] = _quadratic(entry["trunk"]).need_gib(n)
    else:
        terms = {kind: _quadratic(entry[kind]).need_gib(n) for kind in ("reserved", "allocated") if entry.get(kind)}
    term = max(terms, key=terms.get)
    return terms[term], term


def _model_or_error(memory_model: dict | None) -> dict:
    if memory_model is not None:
        return memory_model
    try:
        return load_memory_model()
    except (OSError, ValueError) as exc:
        raise ModeError(f"--mode auto cannot read the memory model {MEMORY_MODEL}: {exc}; "
                        "pass --mode store or --mode recompute") from None


def _listing(model: Mapping) -> str:
    return ", ".join(f"{t.get('gpu')} {t.get('samples')} samples {t.get('allocator')}"
                     for t in model.get("tables", [])) or "none"


def auto_table(num_samples: int, *, allocator: str, gpu: str | None = None, protocol: Mapping | None = None,
               memory_model: dict | None = None) -> tuple[dict, bool]:
    """The table that auto uses and whether it was measured on ``gpu``, or :class:`ModeError`.

    ``allocator`` is the run's CUDA memory allocator (``runtime.allocator.allocator_in_effect``).
    ``protocol`` holds the run's other settings (the keys of :data:`PROTOCOL`). Auto refuses a run whose
    settings differ from the tables' protocol, an allocator without a table, and a request that no table
    of its allocator covers.
    """
    model = _model_or_error(memory_model)
    mismatches = protocol_mismatches(protocol, model)
    if mismatches:
        raise ModeError("--mode auto has memory tables for one protocol only, and this run differs: "
                        f"{'; '.join(mismatches)}; pass --mode store or --mode recompute")
    if not _tables(model, allocator):
        others = sorted({t.get("allocator") for t in model.get("tables", []) if _complete(t)} - {allocator},
                        key=str)
        switch = "".join(f"set {selecting(other)} for {allocator_name(other)}, which the tables cover, or "
                         for other in others if other is not None)
        raise ModeError(f"--mode auto has no memory table for {allocator_name(allocator)} (allocator "
                        f"{allocator}; tables: {_listing(model)}; calibration {model.get('calibration_id')}); "
                        f"{switch}pass --mode store or --mode recompute")
    table, own = select_table(model, num_samples, gpu, allocator=allocator)
    if table is None:
        raise ModeError(f"--mode auto has no memory table for {num_samples} diffusion samples with "
                        f"{allocator_name(allocator)} on {gpu or model.get('fallback_gpu') or FALLBACK_GPU} or "
                        f"on the fallback {model.get('fallback_gpu') or FALLBACK_GPU} (tables: {_listing(model)}; "
                        f"calibration {model.get('calibration_id')}); pass --mode store or --mode recompute")
    return table, own


def _band_rows(mode: str, trimul_band: int | None) -> int | None:
    """Triangle-multiplication rows per band: a given ``trimul_band`` wins, and 0 means one band."""
    if trimul_band is None:
        return RECOMPUTE_TRIMUL_BAND if mode == "recompute" else None
    return None if trimul_band == 0 else trimul_band


def _above_calibration(table: Mapping, name: str, num_tokens: int) -> int | None:
    """The rung's largest calibrated length when ``num_tokens`` lies above it, else None."""
    largest = table["rungs"][name].get("largest_calibrated_n")
    return int(largest) if largest is not None and num_tokens > int(largest) else None


def resolve_mode(num_tokens: int, headroom_gib: float | None, host_gib: float | None, *, num_samples: int,
                 allocator: str, requested: str = "auto", force_offload: bool = False,
                 trimul_band: int | None = None, trimul_contraction: str | None = "triton", protocol: Mapping | None = None,
                 pair_itemsize: int = 2, margin_gib: float = DEVICE_MARGIN_GIB, gpu: str | None = None,
                 device_nontorch_gib: float | None = None, memory_model: dict | None = None) -> ModeDecision:
    """The rung that a run of ``num_tokens`` tokens and ``num_samples`` samples takes.

    ``num_tokens`` is the padded bucket, ``batch['seq_mask'].shape[0]``: peaks depend on the padded shapes.
    ``headroom_gib`` is :func:`~src.runtime.modes.device_headroom_gib` after the weights and the batch
    are on the device, and ``host_gib`` :func:`~src.runtime.modes.host_available_gib`.
    ``allocator`` is the run's CUDA memory allocator (``runtime.allocator.allocator_in_effect``), and only a
    table of that allocator counts.
    ``requested`` is ``"auto"``, ``"store"`` or ``"recompute"``. ``force_offload`` (``pair:diffusion``)
    restricts auto to the offload rungs and gives an explicit mode ``pair:diffusion``. Without it, auto
    offloads only when the free host memory holds the pair and its margin.
    ``trimul_band`` overrides the rung's triangle-multiplication band, and 0 means one band. ``trimul_contraction`` is the fused contraction,
    ``"triton"`` or ``"cublas"``, or None for a path without the fused triangle multiplication (the
    reference kernels), where no band applies. ``protocol`` holds the run's settings, the keys of
    :data:`PROTOCOL`. ``pair_itemsize`` is the pair's bytes per value. ``gpu`` names the device and picks
    its table. ``device_nontorch_gib`` is recorded as it is given.

    Raises :class:`ModeError` when auto has no table for the run. An explicit mode runs without a prediction
    when no table covers it or the memory model cannot be read.
    """
    if requested not in ("auto", *MODES):
        raise ModeError(f"unknown mode {requested!r}; use auto, store or recompute")
    auto = requested == "auto"
    warnings = []
    table, own_gpu, no_table = None, True, None
    if auto:
        table, own_gpu = auto_table(num_samples, allocator=allocator, gpu=gpu, protocol=protocol,
                                    memory_model=memory_model)
    else:
        try:
            model = memory_model if memory_model is not None else load_memory_model()
        except (OSError, ValueError) as exc:
            model, no_table = None, f"the memory model {MEMORY_MODEL} cannot be read: {exc}"
            warnings.append(f"{no_table}; this run has no memory prediction")
        if model is not None:
            mismatches = protocol_mismatches(protocol, model)
            if mismatches:
                no_table = f"its settings differ from the tables' protocol: {'; '.join(mismatches)}"
            else:
                table, own_gpu = select_table(model, num_samples, gpu, allocator=allocator)
                if table is None:
                    no_table = (f"no table for {num_samples} samples with {allocator_name(allocator)} on "
                                f"{gpu or 'this GPU'} or on the fallback GPU")

    needs, terms, margins, above = {}, {}, {}, {}
    if table is not None:
        for rung in LADDER:
            needs[rung.name], terms[rung.name] = rung_need_gib(table, rung.name, num_tokens)
            largest = _above_calibration(table, rung.name, num_tokens)
            if largest is not None:
                above[rung.name] = largest
            extra = largest is not None or not own_gpu
            margins[rung.name] = margin_gib + (EXTRAPOLATION_MARGIN * needs[rung.name] if extra else 0.0)
    host_bytes = num_tokens * num_tokens * PAIR_CHANNELS * pair_itemsize
    _, checks = choose_rung(LADDER, needs, headroom_gib=headroom_gib, margin_gib=margins or margin_gib,
                            host_bytes=host_bytes, host_gib=host_gib)
    checks = tuple(replace(c, need_term=terms.get(c.rung)) for c in checks)
    if auto:
        # Without the host memory an offload rung runs only when pair:diffusion asks for it.
        allowed = [i for i, rung in enumerate(LADDER)
                   if (rung.offload or not force_offload)
                   and (force_offload or not rung.offload or host_gib is not None)]
        index = next((i for i in allowed if checks[i].fits_unless_host_unknown()), None)
        if index is not None:
            rung, fits = LADDER[index], True
            faster = [LADDER[i].name for i in allowed if i < index]
            reason = (f"{rung.name} is the fastest rung predicted to fit"
                      + (f"; {', '.join(faster)} did not" if faster else ""))
        else:
            # Past the host memory a Slurm cgroup kills the process, so prefer a rung that the host allows.
            host_ok = [i for i in allowed if checks[i].fits_host is not False]
            index = (host_ok or allowed)[-1]
            rung, fits = LADDER[index], False
            reason = f"no rung is predicted to fit, so the last rung the host allows runs: {rung.name}"
            warnings.append(f"no rung is predicted to fit {num_tokens} tokens; {rung.name} may run out of memory")
        check = checks[index]
        skipped = [r.name for i, r in enumerate(LADDER) if r.offload and i not in allowed and (i < index or not fits)]
        if host_gib is None and not force_offload and skipped:
            warnings.append(f"the host memory is unknown, so auto left out {', '.join(skipped)}")
        if rung.offload and check.fits_host is None:
            warnings.append("the host memory is unknown; the diffusion offload may exceed it")
        considered = [LADDER[i].name for i in allowed if i <= index]
    else:
        name = requested + ("+offload-diffusion" if force_offload else "")
        index, rung = next(i for i, r in enumerate(LADDER) if r.name == name), _RUNGS[name]
        check = checks[index]
        if check.device_need_gib is None:
            fits = None
            reason = f"{name} was requested, and no memory table covers this run ({no_table})"
        else:
            fits = check.fits_unless_host_unknown()
            reason = f"{name} was requested; it is predicted {'to fit' if check.fits_device else 'not to fit'} the device"
            if rung.offload:
                reason += (", and the host memory is unknown" if check.fits_host is None else
                           f", and its host copy {'fits' if check.fits_host else 'does not fit'} the host")
        if check.fits_device is False:
            warnings.append(f"{name} needs {check.device_need_gib:.2f} GiB plus the {check.margin_gib:.2f} GiB margin, "
                            f"and the device headroom is {headroom_gib:.2f} GiB")
        if rung.offload and host_gib is None:
            warnings.append("the host memory is unknown; the diffusion offload may exceed it")
        elif rung.offload and check.fits_host is False:
            warnings.append(f"the offloaded pair needs {check.host_need_gib:.2f} GiB of host memory plus a "
                            f"{host_margin_gib(check.host_need_gib):.2f} GiB margin, and {host_gib:.2f} GiB is "
                            "available")
        considered = [name] if check.device_need_gib is not None else []
    # Say why a considered rung's margin holds 5% of its need.
    lengths = [f"{name} {above[name]}" for name in considered if name in above]
    whys = ([f"where N={num_tokens} is above the largest calibrated length ({', '.join(lengths)})"] if lengths else [])
    if considered and table is not None and not own_gpu:
        whys.append(f"because the table was measured on {table['gpu']}, not on {gpu}")
    if whys:
        reason += "; the margin adds 5% of the need " + " and ".join(whys)
    if table is not None and not own_gpu:
        warnings.append(f"the memory table was measured on {table['gpu']}, not on {gpu}, so each margin adds "
                        "5% of the need")
    entry = table["rungs"][rung.name] if table is not None else {}
    if rung.offload and table is not None and not entry.get("trunk"):
        shortfalls = [r["rel_residual"] for r in entry.get("check_rows", []) if r.get("rel_residual") is not None]
        worst = f"; its check rows run up to {-min(shortfalls):.1%} low" if shortfalls and min(shortfalls) < 0 else ""
        warnings.append(f"the table has no trunk-phase term for {rung.name}, so its need is {entry.get('base')} "
                        f"less the pair only, which runs low where the trunk sets the reserved peak{worst}")

    settings = dict(rung.settings)
    settings["trimul_band_rows"] = None if trimul_contraction is None else _band_rows(rung.mode, trimul_band)
    if trimul_contraction is not None and settings["trimul_band_rows"] != rung.settings["trimul_band_rows"] and needs:
        def band(rows):
            return f"bands of {rows} rows" if rows else "one band"

        warnings.append(f"the memory table assumes {band(rung.settings['trimul_band_rows'])} of triangle "
                        f"multiplication in {rung.mode} mode, and this run uses {band(settings['trimul_band_rows'])}")
    # Bands give the bits of one band only on the Triton contraction, with bands and N multiples of 16
    # (runtime/policy.py:23-26, the FastPolicy docstring). The logits cache and the offload change no value, but the
    # offload's template output product in bands keeps its bits only where the band tests pass: the H100, 128 rows.
    band_rows = settings["trimul_band_rows"]
    bit_identical = band_rows is None or (trimul_contraction == "triton"
                                          and band_rows % TRITON_DIVISIBILITY == 0
                                          and num_tokens % TRITON_DIVISIBILITY == 0)
    return ModeDecision(
        mode=rung.mode, rung=rung.name, requested=requested, offload=rung.offload, settings=settings, fits=fits,
        num_tokens=num_tokens, num_samples=num_samples, device_headroom_gib=headroom_gib,
        host_available_gib=host_gib, margin_gib=margin_gib, checks=checks,
        calibration=table.get("calibration_id") if table is not None else None,
        table_samples=int(table["samples"]) if table is not None else None,
        bit_identical_to_store=bit_identical, reason=reason, warnings=tuple(warnings),
        table_gpu=table["gpu"] if table is not None else None, device_nontorch_gib=device_nontorch_gib,
        allocator=allocator)


def run_settings(decision: ModeDecision) -> tuple[int | None, dict]:
    """``FastPolicy.trimul_band_rows`` and the sampling keywords (``Model.sample_diffusion``) of a decision, read from
    the residency of its mode (``residency.mode_residency``): the band of its copy plan, and whether it keeps the pair
    logits."""
    from src.models.af3.residency import mode_residency  # residency.py imports this module

    residency = mode_residency(decision)
    sampling = {"cache_pair_logits": ("logits", "diffusion") not in residency.rebuilt, "offload_pair": decision.offload}
    return residency.copy.trimul_band_rows, sampling


@dataclass(frozen=True)
class ModeRequest:
    """What the mode flags of a script ask for, before the memory is known. ``offload`` is the offload list of
    ``--offload`` and its settings (:func:`mode_request`)."""

    requested: str
    trimul_band: int | None
    force_offload: bool
    diffusion_cache: str = "float32"
    offload: Offload = Offload()

    def cache_settings(self) -> dict:
        """The sampling keywords of ``--diffusion-cache`` and ``logits:diffusion`` (``Model.sample_diffusion``): none
        for the float32 cache on the device, so that path makes the plain call, ``cache_dtype`` for BF16,
        ``packed_cache`` for packed low-bit formats, and ``host_logits`` for the logits in host memory."""
        if self.diffusion_cache == "float32":
            settings = {}
        elif self.diffusion_cache in DIFFUSION_CACHES:
            settings = {"cache_dtype": DIFFUSION_CACHES[self.diffusion_cache]}
        else:
            settings = {"packed_cache": self.diffusion_cache}
        if self.offload.has("logits:diffusion"):
            settings["host_logits"] = True
        return settings


def add_mode_arguments(parser: argparse.ArgumentParser, *, default: str) -> None:
    """``--mode`` and the flags that shape it: ``--trimul-band`` and ``--diffusion-cache``, and beside them the offload
    list, ``--offload`` and its settings (``offload_list.add_arguments``). :func:`mode_request` checks them."""
    parser.add_argument("--mode", choices=("auto", *MODES), default=None,
                        help="store: keep the token transformer's pair logits for every denoiser call, the fastest. "
                        "recompute: rebuild them in each call and band triangle multiplication at "
                        f"{RECOMPUTE_TRIMUL_BAND} rows, the least memory. auto: the fastest of store, store with "
                        "the diffusion offload, recompute and recompute with the diffusion offload that the memory "
                        f"model predicts to fit (default: {default})")
    parser.add_argument("--trimul-band", type=int, default=None,
                        help="rows per band of triangle multiplication, 0 for one band (default: the mode's own, "
                        f"{RECOMPUTE_TRIMUL_BAND} in recompute mode and one band in store mode)")
    parser.add_argument("--diffusion-cache", choices=DIFFUSION_CACHE_CHOICES, default="float32",
                        help="the format of the token transformer's diffusion cache: float32 (default) or bf16 dense "
                        "cache in store or recompute mode, or packed low-bit int4 / u2max-3d in store mode")
    offload_list.add_arguments(parser, OFFLOAD_RULES)
    parser.set_defaults(mode_default=default)


def mode_request(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> ModeRequest:
    """The :class:`ModeRequest` of parsed arguments. ``parser.error`` reports a contradiction.

    ``ModeRequest.offload`` is the checked list of ``--offload`` and its settings (``offload_list.from_args``). Only
    ``pair:diffusion`` forces the rungs with the diffusion offload."""

    def fail(message):
        if parser is not None:
            parser.error(message)
        raise ModeError(message)

    if args.trimul_band is not None and args.trimul_band < 0:
        fail("--trimul-band must be 0 (one band) or a positive number of rows")
    requested = args.mode or args.mode_default
    try:
        offload = offload_list.from_args(args, OFFLOAD_RULES, mode=requested)
    except OffloadError as exc:
        fail(str(exc))
    # Store mode runs triangle multiplication in one band (_band_rows). With the pair grid in host memory, one band
    # copies the whole grid to the GPU, so the pair in the trunk asks for bands. A default band here would need the
    # list in _band_rows.
    if requested == "store" and "trunk" in offload.phases("pair") and args.trimul_band is None:
        fail(f"--offload {offload.text} with --mode store keeps the pair grid in host memory for the trunk, where one "
             "band of triangle multiplication copies the whole grid to the GPU; pass --trimul-band "
             f"{RECOMPUTE_TRIMUL_BAND}, the band of recompute mode")
    # Non-default diffusion caches have no memory table, and need the flash attention backend and fixed-tile product.
    cache = getattr(args, "diffusion_cache", "float32")
    if cache not in DIFFUSION_CACHE_CHOICES:
        fail(f"unknown --diffusion-cache {cache!r}; choose from {', '.join(DIFFUSION_CACHE_CHOICES)}")
    if cache != "float32" and requested not in MODES:
        fail(f"--diffusion-cache {cache} has no memory table, so --mode {requested} refuses it; pass --mode recompute "
             "or --mode store")
    if cache != "float32" and getattr(args, "kernels", "triton") == "reference":
        fail(f"--diffusion-cache {cache} runs on the flash attention backend, which --kernels reference does not "
             "have; pass --kernels triton or torch")
    if cache in PACKED_LOGIT_FORMATS:
        if requested != "store":
            fail(f"--diffusion-cache {cache} stores packed pair logits and refuses --mode {requested}; pass --mode "
                 "store")
        if offload.has("logits:diffusion"):
            fail(f"--diffusion-cache {cache} cannot be combined with --offload logits:diffusion")
    if offload.has("logits:diffusion") and getattr(args, "kernels", "triton") == "reference":
        fail("--offload item logits:diffusion runs on the flash attention backend, which --kernels reference does "
             "not have; pass --kernels triton or torch")
    return ModeRequest(requested, args.trimul_band, offload.has("pair:diffusion"), cache, offload)


def resolve_on_device(request: ModeRequest, num_tokens: int, num_samples: int, *, allocator: str,
                      protocol: Mapping | None = None, trimul_contraction: str | None = "triton",
                      pair_itemsize: int = 2, device=None, memory_model: dict | None = None) -> ModeDecision:
    """:func:`resolve_mode` with the device headroom, the device's non-PyTorch memory and the host memory
    read now. ``allocator`` is the run's allocator, which the script records too.

    Call it after the weights and the batch are on the device and before anything else is allocated.
    """
    memory = device_memory_gib(device)
    return resolve_mode(num_tokens, memory["headroom_gib"], host_available_gib(), num_samples=num_samples,
                        allocator=allocator, requested=request.requested,
                        force_offload=request.force_offload, trimul_band=request.trimul_band, trimul_contraction=trimul_contraction,
                        protocol=protocol, pair_itemsize=pair_itemsize, gpu=torch.cuda.get_device_name(device),
                        device_nontorch_gib=memory["nontorch_gib"], memory_model=memory_model)
