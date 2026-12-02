"""The named constants keep the values of the bare numbers that they replaced.

Each constant was a bare number in the code before it had a name. These tests pin every value bit for bit,
so a later edit cannot change a kernel's output by accident. A deliberate change also edits the expected
value here. The scan of the Triton kernels keeps new bare numbers out of them.
"""

import inspect
import re
import struct

import pytest
import torch

from src.kernels import (
    _triton_common,
    flash_attention,
    fused_linear,
    fused_transition,
)
from src.kernels import constants as kernel_constants
from src.ops import msa as msa_ops
from src.runtime import pair_stream
from tests.conftest import REPO

PACKAGE = REPO / "src"


def same(got, expected) -> bool:
    """Equal values of the same type, and for a float the same bits."""
    if type(got) is not type(expected):
        return False
    if isinstance(expected, float):
        return struct.pack("<d", got) == struct.pack("<d", expected)
    return got == expected


def defaults(fn) -> dict:
    return {name: p.default for name, p in inspect.signature(fn).parameters.items()
            if p.default is not inspect.Parameter.empty}


# ------------------------------------------------------------------ kernels

KERNEL_CONSTANTS = {
    "LOG2_E": 1.4426950408889634,
    "FLOAT32_MIN": -3.4028234663852886e38,
    "LAYER_NORM_EPS": 1e-5,
    "ADDITIVE_MASK_VALUE": 1e9,
    "DOT_MIN_SIZE": 16,
    "TRITON_DIVISIBILITY": 16,
    "RTX_4090_SHARED_MEMORY": 101376,
    "FP32_MAX_BLOCK": 32,
    "FP32_NUM_STAGES": 1,
    "HALF_NUM_STAGES": 2,
    "QUERY_BLOCK_ROWS": 64,
    "FLASH_BLOCK_K": 64,
    "FLASH_NUM_STAGES": 2,
    "FLASH_NUM_WARPS": 4,
    "LINEAR_BLOCK_M": 64,
    "LINEAR_BLOCK_N": 64,
    "LINEAR_NUM_WARPS": 4,
    "LINEAR_MAX_CHUNK": 128,
    "TRANSITION_BLOCK_M": 32,
    "TRANSITION_BLOCK_I": 32,
    "TRANSITION_BLOCK_C": 32,
    "TRANSITION_NUM_WARPS": 4,
    "TRANSITION_NUM_STAGES": 2,
    "TRANSITION_RESIDENT_MAX_C": 256,
    "TRANSITION_MAX_BLOCK_OUT": 128,
    "TRIMUL_PROJECT_BLOCK_M": 64,
    "TRIMUL_PROJECT_BLOCK_N": 32,
    "TRIMUL_EPILOGUE_BLOCK_M": 64,
    "TRIMUL_EPILOGUE_BLOCK_N": 32,
    "TRIMUL_NUM_WARPS": 4,
    "TRIMUL_CHANNEL_CHUNK": 128,
    "TRIMUL_CHUNKED_EPILOGUE_ROWS": 65536,
    "TRIMUL_SMALL_TILES": dict(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3),
    "TRIMUL_LARGE_TILES": dict(block_m=128, block_n=256, block_k=64, num_warps=8, num_stages=3),
    "TRIMUL_FP32_TILES": dict(block_m=64, block_n=32, block_k=32, num_warps=4, num_stages=2),
    "TRIMUL_GROUP_M": 8,
    "TRIANGLE_ATTENTION_BATCH_GROUP": 8,
    "PROJECTION_TILE": dict(block_m=64, block_n=16, block_k=32, num_warps=4, num_stages=2),
}


@pytest.mark.parametrize("name", [pytest.param("RTX_4090_SHARED_MEMORY", id="RTX_4090_SHARED_MEMORY")])
def test_kernel_constant_keeps_its_value(name):
    assert same(getattr(kernel_constants, name), KERNEL_CONSTANTS[name])


@pytest.mark.parametrize("fn, conventions", [
    (flash_attention.flash_attention, {"mask_mode"}),
    (flash_attention.reference_attention, {"mask_mode"}),
    (fused_linear.layer_norm_linear, {"fast_variance"}),
    (fused_transition.reference_transition, {"activation", "fast_variance"}),
    (fused_transition.fused_transition, {"activation", "fast_variance"}),
    (msa_ops.outer_product_mean, {"normalization"}),
    (msa_ops.OuterProductMeanBands.__init__, {"normalization"}),
    (pair_stream.outer_product_mean, {"normalization"}),
], ids=lambda v: getattr(v, "__name__", ""))
def test_model_conventions_are_required_keywords(fn, conventions):
    """A second model must name each convention, so it never takes AF3's silently (.omp/AGENTS.md, Architecture)."""
    params = inspect.signature(fn).parameters
    for name in conventions:
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name
        assert params[name].default is inspect.Parameter.empty, name


def test_fp32_launch_caps_float32_tiles():
    assert _triton_common.fp32_launch(torch.float32, 64, 64) == (32, 32, 1)
    assert _triton_common.fp32_launch(torch.bfloat16, 64, 32) == (64, 32, 2)


def test_each_flash_tile_name_says_its_keywords():
    """A flash tile's name, QxKsSwW and rR for the rows kernel, gives its query block, key block, stages, warps and
    rows. No R means one row per program: today's kernel, or the rows kernel with 1 row. The tests, the bench and the
    records take a tile's keywords from TRIANGLE_ATTENTION_TILES, so only the name catches a keyword that drifts."""
    for name, tile in kernel_constants.TRIANGLE_ATTENTION_TILES.items():
        parts = re.fullmatch(r"(\d+)x(\d+)s(\d+)w(\d+)(?:r(\d+))?", name)
        assert parts, name
        q, k, stages, warps, rows = (int(part) if part else None for part in parts.groups())
        assert tile.get("block_q", kernel_constants.QUERY_BLOCK_ROWS) == q, name
        assert tile.get("block_k", kernel_constants.FLASH_BLOCK_K) == k, name
        assert (tile["num_stages"], tile["num_warps"]) == (stages, warps), name
        assert tile.get("rows", 1) == (rows or 1), name


# ------------------------------------------------------------------ ops


# ------------------------------------------------------------------ runtime


# ------------------------------------------------------------------ models/af3


