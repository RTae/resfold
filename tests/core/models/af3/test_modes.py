"""CPU tests of the mode ladder, AF3 resolver, memory readers and flags."""

import json
import types
from pathlib import Path

import pytest
import torch

from src.models.af3.modes import (
    LADDER,
    PROTOCOL,
    add_mode_arguments,
    load_memory_model,
    mode_request,
    resolve_mode,
    run_settings,
    select_table,
)
from src.runtime.allocator import PYTORCH_DEFAULT as DEFAULT
from src.runtime.legacy.modes import (
    GIB,
    device_memory_gib,
)
from tests.helpers.af3_stand_ins import LINEAR, linear_model

H100_GIB, H100_CONTEXT_GIB = 79.18, 1.14
H100 = "NVIDIA H100 PCIe"
HOST_LARGE = 500.0


def resident_gib(n):
    return 1.068 + 6.5e-5 * n


def h100_headroom(n):
    return H100_GIB - H100_CONTEXT_GIB - resident_gib(n)


# ------------------------------------------------------------------ runtime.modes


def fake_device(monkeypatch, free, total, reserved, allocated):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (free * GIB, total * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args: reserved * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args: allocated * GIB)


def test_device_memory_names_the_memory_outside_pytorch(monkeypatch):
    fake_device(monkeypatch, free=70, total=80, reserved=3, allocated=1)
    assert device_memory_gib() == {"total_gib": 80.0, "free_gib": 70.0, "reserved_gib": 3.0, "allocated_gib": 1.0,
                                   "nontorch_gib": 7.0, "headroom_gib": 72.0}


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def meminfo(tmp_path, available_gib):
    return write(tmp_path / "meminfo", f"MemTotal:       1056000000 kB\nMemFree:          1000000 kB\n"
                                       f"MemAvailable:   {int(available_gib * 1024 * 1024)} kB\n")


# ------------------------------------------------------------------ models.af3.modes


def test_explicit_modes_are_never_blocked():
    model = linear_model({1: LINEAR})
    for requested in ("store", "recompute"):
        decision = resolve_mode(8192, 1.0, None, num_samples=1, allocator=DEFAULT, requested=requested, memory_model=model)
        assert decision.mode == requested and decision.rung == requested and decision.fits is False
        assert decision.requested == requested and decision.warnings
        assert "not to fit the device" in decision.reason
    # no table for the sample count: an explicit mode still runs, without a prediction
    decision = resolve_mode(1024, 80.0, None, num_samples=5, allocator=DEFAULT, requested="recompute", memory_model=model)
    assert decision.fits is None and decision.calibration is None and decision.mode == "recompute"
    assert "no memory table covers this run" in decision.reason
    # settings outside the tables' protocol: no prediction either
    decision = resolve_mode(1024, 80.0, None, num_samples=1, allocator=DEFAULT, requested="store", memory_model=model,
                            protocol={**PROTOCOL, "kernels": "reference"}, trimul_contraction=None)
    assert decision.fits is None and decision.table_samples is None and "kernels 'reference'" in decision.reason


def test_bit_identity_needs_the_triton_contraction_and_multiples_of_16():
    model = linear_model({1: LINEAR})

    def identical(n, requested="recompute", **kwargs):
        return resolve_mode(n, 80.0, None, num_samples=1, allocator=DEFAULT, requested=requested, memory_model=model,
                            **kwargs).bit_identical_to_store

    assert identical(5504) and not identical(5505)
    assert identical(5505, requested="store")                 # one band: nothing to reorder
    assert not identical(1024, trimul_contraction="cublas")    # cuBLAS bands change the sums
    assert identical(1024, trimul_contraction="cublas", trimul_band=0)
    assert identical(1024, trimul_band=128) and not identical(1024, requested="store", trimul_band=200)
    # the reference kernels have no fused triangle multiplication, so no band applies
    decision = resolve_mode(5505, 80.0, None, num_samples=1, allocator=DEFAULT, requested="recompute", trimul_contraction=None,
                            memory_model=model)
    assert decision.bit_identical_to_store and run_settings(decision)[0] is None


def test_run_settings_give_the_band_and_the_sampling_keywords():
    model = linear_model({1: LINEAR})

    def settings(**kwargs):
        return run_settings(resolve_mode(1024, 80.0, HOST_LARGE, num_samples=1, allocator=DEFAULT, memory_model=model, **kwargs))

    assert settings(requested="store") == (None, {"cache_pair_logits": True, "offload_pair": False})
    assert settings(requested="recompute") == (256, {"cache_pair_logits": False, "offload_pair": False})
    assert settings(requested="recompute", trimul_band=0)[0] is None
    assert settings(requested="recompute", trimul_band=128)[0] == 128
    assert settings(requested="store", trimul_band=256)[0] == 256
    band, sampling = settings(requested="recompute", force_offload=True)
    assert band == 256 and sampling == {"cache_pair_logits": False, "offload_pair": True}


def test_the_record_holds_the_mode_and_every_rungs_prediction():
    decision = resolve_mode(5504, h100_headroom(5504), HOST_LARGE, num_samples=1, allocator=DEFAULT, gpu=H100, device_nontorch_gib=1.2)
    record = decision.record()
    assert set(record) == {"mode", "mode_requested", "mode_reason", "mode_prediction", "bit_identical_to_store"}
    prediction = record["mode_prediction"]
    assert set(prediction["rungs"]) == {r.name for r in LADDER}
    assert all(v["device_need_gib"] > 0 and v["margin_gib"] >= 2.0 and v["need_term"]
               for v in prediction["rungs"].values())
    table, _ = select_table(load_memory_model(), 1, H100, allocator=DEFAULT)
    assert prediction["calibration"] == table["calibration_id"] and prediction["table_gpu"] == "H100 PCIe"
    assert prediction["margin_gib"] == 2.0 and prediction["host_available_gib"] == HOST_LARGE
    assert prediction["device_headroom_gib"] == pytest.approx(h100_headroom(5504))
    assert prediction["device_nontorch_gib"] == 1.2
    assert prediction["allocator"] == decision.allocator == DEFAULT
    json.dumps(record)                                     # the scripts write it as JSON
    assert decision.summary().startswith(f"mode {decision.mode} ") and "allocator default" in decision.summary()


# ------------------------------------------------------------------ the flags


def parse(default, argv):
    import argparse

    parser = argparse.ArgumentParser()
    add_mode_arguments(parser, default=default)
    args = parser.parse_args(argv)
    return mode_request(args, parser)


def _sampled(monkeypatch, request, decision):
    """The keywords that ``diffusion.sample_diffusion`` gets from a run of ``request`` and ``decision`` along the drivers'
    path (official_model.py's forward() as **mode_sampling, fold_target.py's sampling): ``residency.run_keywords``
    and the residency's own keywords that ``Model.sample_diffusion`` adds. Also returns the band and the cache name."""
    from src.models.af3 import diffusion
    from src.models.af3.model import Model
    from src.models.af3.residency import residency_from_offload, run_keywords, with_decision

    seen = {}
    monkeypatch.setattr(diffusion, "sample_diffusion", lambda *args, **kwargs: seen.update(kwargs))
    residency = with_decision(residency_from_offload(request.offload), decision)
    band, mode_sampling, name = run_keywords(decision, request, residency)
    model = types.SimpleNamespace(config=types.SimpleNamespace(diffusion_steps=200, num_samples=5), fast_policy=None,
                                  diffusion_scope=None, residency=residency, atom_layout="padded")
    Model.sample_diffusion(model, {}, {}, num_steps=1, num_samples=1, **mode_sampling)
    return seen, band, name


@pytest.mark.parametrize("cache", ["bf16"])
def test_the_diffusion_cache_reaches_the_sampler(monkeypatch, cache):
    """``run_keywords`` takes the cache of ``--diffusion-cache`` into the sampling keywords and names it for the
    records."""
    request = parse("auto", ["--mode", "recompute", "--diffusion-cache", cache])
    decision = resolve_mode(1024, 80.0, HOST_LARGE, num_samples=1, allocator=DEFAULT,
                            memory_model=linear_model({1: LINEAR}), requested="recompute")
    seen, band, name = _sampled(monkeypatch, request, decision)
    assert band == 256 and name == cache and request.cache_settings() == {"cache_dtype": torch.bfloat16}
    assert ("cache_dtype" in seen) == (cache == "bf16") and seen.get("cache_dtype", torch.bfloat16) == torch.bfloat16


@pytest.mark.parametrize("flag", [pytest.param(True, id="host-logits"), pytest.param(False, id="without")])
def test_the_host_logits_reach_the_sampler(monkeypatch, flag):
    """``logits:diffusion`` reaches the sampler through the residency's keywords and the cache's
    (``ModeRequest.cache_settings``). Without the item the sampler gets no ``host_logits``."""
    every = "pair:trunk+diffusion+confidence"
    argv = ["--mode", "store", "--offload", f"{every},logits:diffusion" if flag else every, "--trimul-band", "256",
            "--diffusion-cache", "bf16"]
    request = parse("auto", argv)
    decision = resolve_mode(1024, 80.0, HOST_LARGE, num_samples=1, allocator=DEFAULT,
                            memory_model=linear_model({1: LINEAR}), requested="store")
    seen, _, name = _sampled(monkeypatch, request, decision)
    assert name == "bf16" and request.offload.has("logits:diffusion") == flag
    want = {"cache_dtype": torch.bfloat16}
    assert request.cache_settings() == (dict(want, host_logits=True) if flag else want)
    assert ("host_logits" in seen) == flag and seen.get("host_logits", flag) == flag
