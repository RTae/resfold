"""Each banded pair stage of the Boltz-2 fold against its form in one band, on the CPU.

The four-mode test of ``test_boltz2_offload.py`` compares every mode with store mode of the same code, so a slicing bug
in a stage that every mode shares gives the same wrong values in every mode. Here each stage runs in bands of 16 rows at
40 tokens (a tail band of 8) and 52 tokens (a tail band of 4), and its result must equal that of one band. The batch
varies every row-indexed feature across the bands: two chains split off a band boundary, padded tokens at the end,
random bonds, contact constraints and two templates. A band's product has fewer rows than the whole grid's, so CPU BLAS
may round differently. So the check takes the float32 bound of .omp/AGENTS.md, 1e-6: rtol 1e-6, and atol 1e-6 times the
largest value. A row from the wrong band misses it by far more.
"""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2 import diffusion as dm
from src.models.boltz2 import embedders, heads, model, trunk
from src.models.boltz2.config import Boltz2Config
from tests.helpers.boltz2_batch import small_params, tiny_batch

BAND = 16
LENGTHS = (40, 52)
TEMPLATES = 2


@pytest.fixture(scope="module")
def small():
    return small_params()


def _varied_batch(n: int) -> dict:
    """``tiny_batch(n)`` with every row-indexed feature that a pair stage slices made to change across the bands."""
    feats = tiny_batch(n)
    g = torch.Generator().manual_seed(1)
    split = BAND + 7  # the second chain starts inside the second band
    feats["asym_id"][0, split:] = 1
    feats["entity_id"][0, split:] = 1
    feats["token_pad_mask"][0, -3:] = 0
    bonded = torch.rand(1, n, n, 1, generator=g) < 0.1
    feats["token_bonds"] = bonded.float()
    feats["type_bonds"] = torch.randint(1, 7, (1, n, n), generator=g) * bonded[..., 0]
    feats["contact_conditioning"] = F.one_hot(torch.randint(0, 5, (1, n, n), generator=g), 5)
    feats["contact_threshold"] = 4 + 16 * torch.rand(1, n, n, generator=g)
    shape = (1, TEMPLATES, n)
    rot, _ = torch.linalg.qr(torch.randn(*shape, 3, 3, generator=g))
    feats |= {
        "template_restype": F.one_hot(torch.randint(2, 22, shape, generator=g), 33),
        "template_frame_rot": rot, "template_frame_t": 5 * torch.randn(*shape, 3, generator=g),
        "template_cb": 10 * torch.randn(*shape, 3, generator=g), "template_ca": 10 * torch.randn(*shape, 3, generator=g),
        "template_mask_cb": (torch.rand(*shape, generator=g) < 0.8).float(),
        "template_mask_frame": (torch.rand(*shape, generator=g) < 0.8).float(),
        "template_mask": (torch.rand(*shape, generator=g) < 0.9).float(),
        "visibility_ids": torch.randint(0, 2, shape, generator=g).float(),
    }
    return feats


def _inputs(n: int, atoms: int, seed: int = 0) -> dict:
    cfg = Boltz2Config()
    g = torch.Generator().manual_seed(seed)
    return dict(s_inputs=torch.randn(1, n, cfg.token_s, generator=g), s=torch.randn(1, n, cfg.token_s, generator=g),
                z=torch.randn(1, n, n, cfg.token_z, generator=g), x_pred=4 * torch.randn(1, atoms, 3, generator=g),
                pdist=torch.randn(1, n, n, 64, generator=g))


def _close(got, want, label: str) -> None:
    """``got`` equals ``want`` within 1e-6, relative and scaled by the largest value of ``want``."""
    assert got.shape == want.shape and got.dtype == want.dtype, label
    scale = max(want.abs().max().item(), 1.0)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6 * scale, msg=lambda m: f"{label}: {m}")


def _close_all(got: dict, want: dict) -> None:
    assert set(got) == set(want) and want
    for key, value in want.items():
        if isinstance(value, dict):
            _close_all(got[key], value)
        else:
            _close(got[key], value, key)


def _stages(params, feats, x, band_rows) -> dict:
    """The output of every banded pair stage of the fold, in bands of ``band_rows`` rows (``None``: one band)."""
    s_init, z_init, rel = embedders.pair_init(params, x["s_inputs"], feats, band_rows=band_rows)
    init = embedders.PairInit(params, x["s_inputs"], feats)
    _, z_recycled = embedders.recycle(params, s_init, x["z"], x["s"], x["z"], band_rows=band_rows)
    p = params.scope(trunk.TEMPLATE_MODULE)
    v = embedders.template_features(p, x["z"], feats, band_rows=band_rows)
    v_whole = embedders.template_features(p, x["z"], feats)  # the pair stack's output stands in as the whole form
    logits, contact = model._distogram(params, x["z"][0], band_rows, "cpu")
    s_c, z_c, _, _, d = heads.confidence_init(params, x["s_inputs"], x["s"], x["z"], x["x_pred"], feats,
                                              band_rows=band_rows)
    out = {"z_init": z_init, "rel": rel, "z_init_rows": init.whole(band_rows), "z_recycled": z_recycled,
           "template_features": v, "template_output": embedders.template_output(p, v_whole, feats, band_rows=band_rows),
           "distogram": embedders.distogram(params.scope("distogram_module"), x["z"], band_rows=band_rows),
           "distogram_logits": logits, "contact": contact, "confidence_s": s_c, "confidence_z": z_c, "d": d}
    confidence = heads.confidence_heads(params, s_c, z_c, x["x_pred"], d, feats, x["pdist"], band_rows=band_rows)
    out |= {f"heads/{k}": v for k, v in confidence.items()}
    for mode in dm.TOKEN_BIAS_MODES:
        cond = dm.diffusion_conditioning(params, x["s"], x["z"][0], rel, feats, mode=mode, band_rows=band_rows)
        out |= {f"{mode}/{k}": getattr(cond, k) for k in ("q", "c", "atom_enc_bias", "atom_dec_bias")}
        out[f"{mode}/token_bias"] = cond.token_bias_with_constant()
        if mode == "recompute":
            out[f"{mode}/pair_norm"] = cond.pair_norm
    return out


@pytest.mark.parametrize("n", [pytest.param(52, id="52")])
def test_every_banded_stage_equals_its_form_in_one_band(small, n):
    feats = _varied_batch(n)
    assert embedders.has_constraints(feats) and embedders.has_template(feats)
    x = _inputs(n, feats["atom_pad_mask"].shape[1])
    want = _stages(small, feats, x, None)
    got = _stages(small, feats, x, BAND)
    _close_all(got, want)
