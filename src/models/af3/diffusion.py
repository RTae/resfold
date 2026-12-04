"""Diffusion head and sampler of official AlphaFold 3.

Ports, at revision c0f97ed (Apache 2.0):

- ``alphafold3/model/network/diffusion_head.py``: the random rigid augmentation (42-85), the noise
  schedule (88-92), the conditioning (142-209), the denoiser ``DiffusionHead.__call__`` (211-303) and
  the sampler ``sample`` (306-381).
- ``alphafold3/model/network/noise_level_embeddings.py``: the Fourier noise embedding, with its fixed
  weights and biases (39-150).
- ``alphafold3/model/network/diffusion_transformer.py:189-263``: ``Transformer``, the 24-block token
  transformer in 6 super-blocks of 4. Each super-block projects its own pair logits.

The parameters sit under ``diffuser/~/diffusion_head`` (:data:`HEAD_SCOPE`). Functions that take a
``ParamScope`` take that scope. The atom encoder and decoder come from :mod:`.atom_attention`.

Randomness. The official sampler draws its initial positions, augmentation rotations and
translations, and step noise from a JAX key. JAX and PyTorch random streams differ, so
:func:`sample` takes the standard normal draws as :class:`SamplerDraws`, or draws them from a
``torch.Generator``. Given the draws that the JAX sampler used, the port reproduces its samples.

Invariant parts. Official AF3's source builds the pair conditioning in every denoiser call, and its
compiled sampler builds it once per loop trip of four steps, 50 times in 200 steps. It depends only
on the trunk pair output and the relative encoding.
:func:`sample_diffusion` builds it once per sampling run when ``cache_pair_cond`` is set (the
default). With ``cache_static`` (also the default) it also builds once everything else that does not
depend on the noisy positions or the noise level (:class:`DiffusionStatic`): the atom encoder's
conditioning and atom-pair activations, the pair logits of both atom transformers, and the pair
logits of the 24-block token transformer. The numbers are the same: each cached tensor is the one
every call would rebuild.

The token transformer's pair logits. With a flash attention backend (``attention_backend``), the pair
logits run on the fixed-tile projection of ``kernels/projection.py`` by default (:data:`TOKEN_BIAS_PROJECTIONS`),
in store mode, in recompute mode and with either offload. Its values differ from cuBLAS's in the last bits,
and a band of its rows keeps the bits of the whole product. So store mode, recompute mode and the whole-run
offload give the same bits, the offload when the token count is a multiple of 16 (:func:`sample_diffusion`).
Without an attention backend, the reference path, the product stays ``primitives.linear``.

The whole-run offload. With ``offload_whole``, the static build of :func:`sample_diffusion` gathers the atom
encoder's pair conditioning one band of token rows at a time. In recompute mode a denoiser call then holds no
projected pair logits of pair size: each block projects its own logits for one band of query rows at a time, on
the fixed-tile projection, and the flash kernel runs that band. In store mode the static build makes the cache of
pair logits one band of token rows at a time, and the denoiser calls read the cache as before. None of these
changes a value. The whole-run offload also moves the trunk pair to page-locked host memory (``host_pair``): in
recompute mode once the pair conditioning is built, and in store mode before the banded cache build, which reads
its bands there. The heads read it there in bands (:mod:`.heads`).

The BF16 cache. ``cache_dtype=torch.bfloat16`` (:data:`CACHE_DTYPES`) keeps the token transformer's cache in BF16:
the normalized pair conditioning in recompute mode, the pair logits in store mode. Both modes round at the same
points. The normalized conditioning rounds to BF16 band by band, the fixed-tile projection converts it back to
float32 as it loads it and rounds each logit to BF16, and the flash kernel adds the BF16 logit to its float32 scores.
So the two modes read the same logits. Recompute mode builds its BF16 cache in one banded pass, so no whole float32
conditioning exists beside it (:func:`diffusion_static`). Everything else keeps its precision.

The logits in host memory. With ``host_logits``, store mode's banded cache build stores the logits in page-locked host
memory (:class:`~src.runtime.host_grid.HostStack`), one ``[N, N]`` slice per head and the 24 blocks one after
another. Each denoiser call then copies each block's ``[16, N, N]`` logits into one of two GPU buffers, one block
ahead of its attention (:func:`~src.runtime.host_grid.read_slices`). The bytes are those of the cache on the GPU, and
the flash kernel reads a buffer with the shape, strides and dtype of a block of that cache. So the samples equal those
of store mode with the whole-run offload, bit for bit.

Inference only, float32 reference path, no autograd graph.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from src.kernels.constants import PACKED_BIAS_TILE
from src.kernels.flash_attention import QUERY_BLOCK_ROWS
from src.kernels.packed_bias_attention import PackedBlockBias
from src.kernels.primitives import full_float32_matmul, layer_norm, linear
from src.models.af3.atom_attention import (
    AtomCrossAttStatic,
    atom_cross_att_decoder,
    atom_cross_att_encoder,
    atom_encoder_static,
)
from src.models.af3.blocks import self_attention, transition_block
from src.models.af3.features import AtomCrossAtt, create_relative_encoding
from src.models.af3.weights import OfficialParams, ParamScope
from src.ops import attention as attention_ops
from src.ops.bands import rowwise, rowwise_slices
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.cuda_graph import graphed_denoiser
from src.runtime.host_grid import HostGrid, HostStack, SliceWriter, read_bands, read_slices, slice_buffers
from src.runtime.memory import offload_pair_to_host, pair_bands, pair_to_host_grid, pair_tokens
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    DYNAMIC_3D_FORMATS,
    PACKED_LOGIT_FORMATS,
    PackedLogitCache,
    PackedLogitSession,
    PackedLogitWriter,
)

__all__ = [
    "CACHE_DTYPES", "HEAD_SCOPE", "PACKED_CACHE_FORMATS", "SIGMA_DATA", "TOKEN_BIAS_PROJECTIONS", "DiffusionStatic",
    "SamplerDraws", "conditioning",
    "diffusion_head", "diffusion_static", "diffusion_transformer", "noise_embeddings", "noise_levels",
    "noise_schedule", "pair_conditioning", "random_augmentation", "random_rotation", "sample", "sample_diffusion",
    "single_conditioning", "super_block_weights",
]

HEAD_SCOPE = "diffuser/~/diffusion_head"
NUM_BLOCKS, SUPER_BLOCK_SIZE = 24, 4  # the token transformer, diffusion_head.py:109-111
SIGMA_DATA = 16.0  # diffusion_head.py:39
# The epsilon that clips the norms of the Gram-Schmidt rotation from below (diffusion_head.py:46 and 48).
ROTATION_NORM_EPS = 1e-10
# The epsilon of the masked mean that centres the positions before an augmentation (diffusion_head.py:70-72).
CENTER_MASK_EPS = 1e-6
# The matrix product of the token transformer's pair logits. "triton" is the fixed-tile projection of
# kernels/projection.py on the attention backend, whose bands of query rows keep the bits of the whole product.
# It is the default with a flash attention backend, and the whole-run offload needs it (sample_diffusion's
# offload_whole). "cublas" is primitives.linear, the reference product: the default without an attention
# backend, and a reference option for the tests.
TOKEN_BIAS_PROJECTIONS = ("cublas", "triton")
# The dtypes of the token transformer's cache (sample_diffusion's cache_dtype). Float32 is the default. BF16 needs
# the "triton" product: primitives.linear casts the weights to a BF16 input and would multiply in BF16.
CACHE_DTYPES = (torch.float32, torch.bfloat16)
PACKED_CACHE_FORMATS = PACKED_LOGIT_FORMATS

# noise_level_embeddings.py:39-138. Fixed Fourier weights and biases, drawn once by DeepMind from
# jax.random.PRNGKey(42) and frozen as constants.
_WEIGHT = (
    0.45873642, 0.06516238, -0.07278306, -0.26992258, 0.64292115, -0.40763968, 3.60116863, 0.54461384,
    -0.32644904, 2.10888267, 1.30805349, 1.1983856, -1.37745857, 1.99475312, -1.64120293, 1.07823789,
    -0.02288206, 0.88305283, 0.48099944, 0.17655374, 0.30281949, 0.80646873, 0.62605333, -0.23965347,
    -1.02609432, 0.75006109, -0.19913037, 0.07466396, 0.66431236, -0.6099053, -0.69709194, -0.44453633,
    -1.77656078, 0.02299878, 0.04095552, 0.35485864, -0.47602659, -0.98820388, -0.24106771, -1.07254291,
    -0.99741757, 0.22697604, 1.41390419, 1.54984057, -0.12237291, 0.20156337, 0.61767143, 0.23959029,
    0.92454034, 1.84082258, 0.89030224, 0.39598912, -1.5222491, 0.29669049, 1.52356744, -0.33968377,
    0.24155144, -0.52308381, -0.23622665, 0.92825454, -0.63864607, -0.62169307, 0.78623551, -0.80352145,
    -0.45496067, 1.30877995, -0.06686528, 1.00248849, -0.63593471, 0.16372502, -1.46133232, 1.10562658,
    -0.01693927, 0.28684548, -0.7284323, 0.66133535, -1.92225552, 0.70241231, -0.96868867, -0.47309339,
    -1.66894221, 0.46018723, -0.56806105, 0.32694784, -0.46529883, 1.02299964, 0.84688205, 1.19581807,
    -1.82454145, 0.05999713, -0.59530073, 1.44862521, -0.34933713, -0.46564487, -0.55005538, -1.61170268,
    0.17502306, 0.38670063, -1.12133658, -0.29343036, -0.52527446, -1.26285112, 1.07982683, 0.51215219,
    1.48963666, 1.09847653, -0.01563358, 0.32574457, 1.94779706, -1.29198587, 1.06249654, -0.8696599,
    0.22975266, -0.27182648, -0.21130897, -0.41773933, -0.02329035, 1.31049252, 0.05579265, -1.23127055,
    -0.99691105, 0.27058721, -0.72509319, -0.14421797, -1.48605061, 1.35041201, 1.29619241, -1.0102253,
    -0.79787987, -0.16166858, 0.87210685, 1.69248152, 1.42469788, -0.72325104, -1.24823737, 0.07051118,
    0.71332991, -0.07360429, -0.91955227, -2.68856549, -0.44033936, 0.35482934, -0.57933813, 0.97468042,
    -0.31050494, -0.88454425, -2.08785224, 0.47322822, -0.02400172, 0.2664482, -0.19147627, -2.1053896,
    -1.2796247, -1.35999286, 2.09867334, 0.65099514, 0.21604492, -0.45951018, 0.15994427, -0.31420693,
    -0.65202618, -0.61077976, -1.06100249, -1.47254968, 1.1816529, -0.7865622, 1.28182006, 1.80323684,
    1.09196901, 0.26118696, -0.30168581, 0.39749333, 0.26812574, -1.51995814, -0.46909946, 0.03874255,
    -1.36774313, 2.30143976, 2.0695982, -0.41647521, 1.85624206, 0.490197, -0.06726539, 0.00457313,
    0.23915423, -1.84971249, -0.20482327, -0.3409788, -0.57933033, -1.10541213, -0.30269983, -0.16430426,
    -0.82371718, 0.10345812, 1.78753936, 0.04786763, 1.86778629, -0.65214992, 0.81544143, -0.28214937,
    0.31187257, 0.57661986, 1.21938801, -1.56046617, 0.38046429, -0.18235965, 0.81794524, -0.40474343,
    0.46538028, -1.15558851, 0.59625793, -1.0780127, 0.07310858, 0.61526084, 0.55518496, -0.49787554,
    0.92703879, -1.27780271, -0.83373469, -0.43015575, 0.41877759, -1.03987372, -1.46055734, 0.61282396,
    0.15590595, -0.34269521, 0.56509072, -1.1790421, 0.11374855, -1.83310866, 0.38734794, -0.58623004,
    0.77931106, 1.53930688, -0.70299625, -0.11389336, -1.14818096, -0.44400632, 1.2188741, 0.64066756,
    -0.70249403, -0.27244881, 0.38586098, -1.07925785, 0.12448707, -1.28286278, 0.37827531, 0.68812364,
    1.65695465, 0.12440517, -0.0368983, 1.10224664, -0.28323629, -0.47939169, 0.70120829, -0.67204583
)
_BIAS = (
    0.00465965, 0.21738243, 0.22277749, 0.68463874, 0.84596848, 0.17337036, 0.39573753, 0.78153563,
    0.86311185, 0.21782327, 0.24377882, 0.42310703, 0.19887352, 0.10486019, 0.48707581, 0.2220546,
    0.97263455, 0.29714966, 0.11244559, 0.53020525, 0.36796236, 0.37294638, 0.80261672, 0.04669094,
    0.86319661, 0.75907171, 0.7729702, 0.01114798, 0.55850804, 0.91799915, 0.2303232, 0.12154722,
    0.26701927, 0.42934716, 0.47951782, 0.96782577, 0.86785042, 0.61985648, 0.05743814, 0.41800117,
    0.68881893, 0.60575199, 0.21058667, 0.64412105, 0.63958526, 0.8939079, 0.69755554, 0.89345169,
    0.53330755, 0.56985939, 0.30724049, 0.00984561, 0.91407037, 0.92118979, 0.9415307, 0.8109746,
    0.70537627, 0.32810748, 0.47227263, 0.11821401, 0.44983089, 0.30767226, 0.31756389, 0.62969446,
    0.69892538, 0.16949117, 0.06207097, 0.46717727, 0.95348179, 0.62363589, 0.49018729, 0.0692004,
    0.39333904, 0.41299903, 0.52514863, 0.61197245, 0.56871891, 0.65053988, 0.22203422, 0.46748531,
    0.86931503, 0.87050021, 0.40208721, 0.32084906, 0.5508461, 0.94584596, 0.76279902, 0.36250532,
    0.74272907, 0.66682065, 0.96452832, 0.64768302, 0.88070846, 0.56995463, 0.06395614, 0.6949935,
    0.44494808, 0.39775658, 0.20280898, 0.33363521, 0.05999005, 0.44414878, 0.6522702, 0.01199079,
    0.71995056, 0.19045687, 0.48342144, 0.25127733, 0.66515994, 0.22465158, 0.22313106, 0.0630281,
    0.55783665, 0.93625581, 0.5880084, 0.7252537, 0.52879298, 0.77195418, 0.15548682, 0.0102874, 0.39325142,
    0.45401239, 0.71494079, 0.33011997, 0.05050695, 0.2638166, 0.63064706, 0.47604024, 0.08593416,
    0.00383425, 0.06352687, 0.05510247, 0.03552997, 0.35810637, 0.56094289, 0.6092217, 0.88599777,
    0.45419788, 0.40486634, 0.71297824, 0.34976673, 0.97825217, 0.12915993, 0.09566259, 0.64318919,
    0.16717327, 0.82308614, 0.32672071, 0.81688786, 0.84857118, 0.99922776, 0.07551706, 0.18766022,
    0.13051236, 0.3913635, 0.08768725, 0.92048228, 0.87185788, 0.39158428, 0.79224777, 0.17492688,
    0.68902445, 0.81980729, 0.70458186, 0.59489477, 0.93324888, 0.49986637, 0.40705478, 0.89202917,
    0.20673239, 0.39339757, 0.20996964, 0.02923799, 0.53992438, 0.40119815, 0.10366607, 0.080446,
    0.95551598, 0.20518017, 0.6882621, 0.90159297, 0.69008791, 0.86880815, 0.16246438, 0.89628279,
    0.11481643, 0.61353648, 0.41545081, 0.92478311, 0.78212476, 0.48292696, 0.79621077, 0.11947489,
    0.01747024, 0.22928023, 0.87387264, 0.86349785, 0.89526737, 0.58904779, 0.13896775, 0.68194926,
    0.55824125, 0.44428205, 0.55422378, 0.28189969, 0.27923775, 0.09979951, 0.66994715, 0.45943546,
    0.71207762, 0.17300689, 0.83434916, 0.02573085, 0.45858085, 0.55934799, 0.30676675, 0.52219367,
    0.34544575, 0.19280875, 0.2693795, 0.07147646, 0.06295013, 0.76382887, 0.38737607, 0.58825982,
    0.17423475, 0.05509448, 0.97228825, 0.94380617, 0.91664016, 0.18800116, 0.41771865, 0.59420645,
    0.77371931, 0.64687788, 0.2728467, 0.22310913, 0.15663862, 0.45573199, 0.50386798, 0.66712272,
    0.71649647, 0.28475654, 0.83415413, 0.75261366, 0.61517799, 0.93544555, 0.7614187, 0.85474241,
    0.74766934, 0.33459592, 0.78477907, 0.07250881, 0.10174239, 0.9533273, 0.80793905
)


def _ln(p: ParamScope, sub: str, x):
    """``hm.LayerNorm(use_fast_variance=False, create_offset=False)``, used throughout the head."""
    return layer_norm(x, p.get(sub, "scale"), None, fast_variance=False)


def _linear(p: ParamScope, sub: str, x, *, highest: bool = False):
    """``hm.Linear``. ``highest`` marks the official ``precision='highest'`` projections."""
    return linear(x, p.get(sub, "weights"), highest=highest)


def _level(noise_level, like: torch.Tensor) -> torch.Tensor:
    """A noise level as a float32 scalar tensor, as the official code traces it."""
    return torch.as_tensor(noise_level, dtype=torch.float32, device=like.device)


def _head_scope(p) -> ParamScope:
    return ParamScope(p, HEAD_SCOPE) if isinstance(p, OfficialParams) else p


# ------------------------------------------------------------------ noise


def _integer_pow(x, exponent: int):
    """``lax.integer_pow``: binary exponentiation, so ``x ** 7`` rounds as in JAX."""
    acc = None
    while exponent > 0:
        if exponent & 1:
            acc = x if acc is None else acc * x
        exponent >>= 1
        if exponent > 0:
            x = x * x
    return acc


@torch.no_grad()
def noise_schedule(t, smin: float = 0.0004, smax: float = 160.0, p: int = 7):
    """``noise_schedule`` (``diffusion_head.py:88-92``), in float32."""
    base = smax ** (1 / p) + t * (smin ** (1 / p) - smax ** (1 / p))
    return SIGMA_DATA * (_integer_pow(base, p) if isinstance(p, int) else base**p)


@torch.no_grad()
def noise_levels(num_steps: int, device=None) -> torch.Tensor:
    """The ``num_steps + 1`` noise levels of the sampler (``diffusion_head.py:361``).

    ``jnp.linspace(0, 1, n + 1)`` is ``iota(n) / n`` with the end point 1 appended
    (``jax/_src/numpy/array_creation.py:604-611``, JAX 0.10.2). Compiled, XLA turns the division by
    the constant ``n`` into a product with ``float32(1 / n)``. That product can differ from ``i / n``
    by one unit in the last place: ``2.4e-6`` relative in the level for ``n = 200``. This port
    computes the product. Its levels equal bit for bit those of the schedule compiled on its own by
    XLA on CPU, which the reference tool records (``noise_levels_for`` of
    ``tools/parity/af3/diffusion.py``). Inside the whole compiled sampler, or on another
    backend, XLA may round these operations differently, and the port claims no bit equality there.
    """
    reciprocal = torch.tensor(1.0, dtype=torch.float32, device=device) / num_steps
    t = torch.arange(num_steps + 1, dtype=torch.float32, device=device) * reciprocal
    t[-1] = 1.0
    return noise_schedule(t)


_FOURIER: dict = {}


def _fourier_constants(device):
    """The Fourier weights and biases on ``device``, made once. A host copy inside every call would
    also stop the call from being captured in a CUDA graph."""
    if device not in _FOURIER:
        _FOURIER[device] = (torch.tensor(_WEIGHT, dtype=torch.float32, device=device),
                            torch.tensor(_BIAS, dtype=torch.float32, device=device))
    return _FOURIER[device]


@torch.no_grad()
def noise_embeddings(sigma_scaled_noise_level) -> torch.Tensor:
    """``noise_embeddings`` (``noise_level_embeddings.py:144-150``): ``cos(2 pi (log(s) / 4 w + b))``."""
    x = torch.as_tensor(sigma_scaled_noise_level, dtype=torch.float32)
    weight, bias = _fourier_constants(x.device)
    transformed = (1 / 4) * torch.log(x)
    embeddings = transformed[..., None] * weight + bias
    return torch.cos(2 * torch.pi * embeddings)


# ------------------------------------------------------------------ rigid augmentation


@torch.no_grad()
def random_rotation(draws: torch.Tensor) -> torch.Tensor:
    """``random_rotation`` (``diffusion_head.py:42-50``) with its two normal draws given.

    ``draws`` is ``(2, 3)``, the ``jax.random.normal(key, (2, 3))`` of the official code. Gram-Schmidt
    turns them into the rows ``e0, e1, e0 x e1`` of a proper rotation.
    """
    v0, v1 = draws[0], draws[1]
    e0 = v0 / torch.clamp(torch.linalg.vector_norm(v0), min=ROTATION_NORM_EPS)
    with full_float32_matmul():  # diffusion_head.py:47, Precision.HIGHEST
        v1 = v1 - e0 * torch.dot(v1, e0)
    e1 = v1 / torch.clamp(torch.linalg.vector_norm(v1), min=ROTATION_NORM_EPS)
    e2 = torch.linalg.cross(e0, e1)
    return torch.stack([e0, e1, e2])


@torch.no_grad()
def random_augmentation(positions, mask, rotation_draws, translation):
    """``random_augmentation`` (``diffusion_head.py:53-85``) with its draws given.

    ``positions`` is ``(..., num_tokens, atoms, 3)`` and ``mask`` ``(..., num_tokens, atoms)``. The
    positions are centred on the masked mean over tokens and atoms (``CENTER_MASK_EPS``), rotated by
    ``positions @ R``, translated by ``translation`` (3 normal draws) and masked.
    """
    mask = mask.to(positions.dtype)[..., None]
    center = (mask * positions).sum(dim=(-3, -2), keepdim=True) / torch.clamp(
        mask.sum(dim=(-3, -2), keepdim=True), min=CENTER_MASK_EPS)
    rot = random_rotation(rotation_draws.to(positions.dtype))
    with full_float32_matmul():  # diffusion_head.py:81, Precision.HIGHEST
        augmented = torch.einsum("...i,ij->...j", positions - center, rot)
    augmented = augmented + translation.to(positions.dtype)
    return augmented * mask


# ------------------------------------------------------------------ conditioning


@torch.no_grad()
def pair_conditioning(p: ParamScope, batch: Mapping, pair_embedding, *, use_conditioning: bool = True,
                      band_rows: int | None = None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """The pair half of ``_conditioning`` (``diffusion_head.py:151-174``), ``(N, N, 128)``.

    LayerNorm without offset over the trunk pair output (128) and the relative encoding (139), a
    267 to 128 projection, and two residual pair transitions without single conditioning.

    Every step acts on each token pair on its own. ``band_rows`` therefore computes the result in bands
    of rows with the same operations, so only one band of the 267-channel features and of the
    transitions' 512-channel hidden tensor exists at a time. Official AF3 holds both for the whole
    grid: at ``N = 4096`` in float32 the features and their LayerNorm take 34 GiB.

    ``pair_embedding`` may be a :class:`~src.runtime.host_grid.HostGrid`, the trunk pair in host memory
    (``TrunkOps.offload_whole_trunk``). Each band of rows is then copied in, ``prefetch_depth`` bands ahead, and
    computed as the band of the same rows here, and the result is on the batch's device.
    """
    p = _head_scope(p)
    if isinstance(pair_embedding, HostGrid):
        return _pair_conditioning_from_host(p, batch, pair_embedding, use_conditioning, band_rows, prefetch_depth)
    if band_rows is None:
        return _pair_conditioning_rows(p, batch, pair_embedding, use_conditioning, None)
    return rowwise_slices(lambda rows: _pair_conditioning_rows(p, batch, pair_embedding[rows], use_conditioning, rows),
                          pair_embedding.shape[0], band_rows)


def _pair_conditioning_from_host(p: ParamScope, batch: Mapping, grid: HostGrid, use_conditioning: bool,
                                 band_rows: int | None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """:func:`pair_conditioning` of a trunk pair in host memory: the bands of rows of the banded path, each read
    from the grid, or the whole grid as one band without ``band_rows``."""
    n = grid.n
    out = None
    for start, stop, band in read_bands(grid, "rows", n if band_rows is None else band_rows,
                                        batch["token_index"].device, prefetch_depth=prefetch_depth):
        part = _pair_conditioning_rows(p, batch, band, use_conditioning,
                                       None if band_rows is None else slice(start, stop))
        del band
        if stop - start == n:  # one band: rowwise_slices returns it as it is
            return part
        if out is None:
            out = part.new_empty((n, *part.shape[1:]))
        out[start:stop] = part
        del part
    return out


def _pair_conditioning_rows(p: ParamScope, batch: Mapping, pair_embedding, use_conditioning: bool, rows):
    # A 16-bit recycled pair (TrunkOps.keep_16bit_pair) gets the float32 cast of model.py:298 here.
    pair_embedding = pair_embedding.to(torch.float32) * float(use_conditioning)
    # The official arguments of the relative encoding and of the two transitions (diffusion_head.py:153-174).
    rel_features = create_relative_encoding(batch, max_relative_idx=32, max_relative_chain=2, rows=rows)
    features_2d = torch.cat([pair_embedding, rel_features.to(pair_embedding.dtype)], dim=-1)
    pair_cond = _linear(p, "pair_cond_initial_projection", _ln(p, "pair_cond_initial_norm", features_2d),
                        highest=True)  # diffusion_head.py:161
    for idx in range(2):
        pair_cond = pair_cond + transition_block(p, pair_cond, 2, name=f"pair_transition_{idx}")
    return pair_cond


@torch.no_grad()
def single_conditioning(p: ParamScope, single_embedding, target_feat, noise_level, *,
                        use_conditioning: bool = True):
    """The single half of ``_conditioning`` (``diffusion_head.py:150, 176-207``), ``(N, 384)``.

    LayerNorm without offset over the trunk single output (384) and the target features (447), an
    831 to 384 projection, plus the projected Fourier embedding of ``noise_level / SIGMA_DATA``, and
    two residual single transitions.
    """
    p = _head_scope(p)
    single_embedding = single_embedding * float(use_conditioning)
    features_1d = torch.cat([single_embedding, target_feat.to(single_embedding.dtype)], dim=-1)
    single_cond = _linear(p, "single_cond_initial_projection", _ln(p, "single_cond_initial_norm", features_1d),
                          highest=True)  # diffusion_head.py:185
    noise_embedding = noise_embeddings(_level(noise_level, single_cond) / SIGMA_DATA)
    single_cond = single_cond + _linear(p, "noise_embedding_initial_projection",
                                        _ln(p, "noise_embedding_initial_norm", noise_embedding), highest=True)
    for idx in range(2):  # diffusion_head.py:204-207
        single_cond = single_cond + transition_block(p, single_cond, 2, name=f"single_transition_{idx}")
    return single_cond


@torch.no_grad()
def conditioning(p: ParamScope, batch: Mapping, embeddings: Mapping, noise_level, *,
                 use_conditioning: bool = True, pair_cond=None):
    """``_conditioning`` (``diffusion_head.py:142-209``). Returns ``(single_cond, pair_cond)``.

    ``embeddings`` holds the trunk outputs ``single`` and ``pair`` and the 447-channel
    ``target_feat``. A precomputed ``pair_cond`` from :func:`pair_conditioning` is used as given.
    """
    if pair_cond is None:
        pair_cond = pair_conditioning(p, batch, embeddings["pair"], use_conditioning=use_conditioning)
    single_cond = single_conditioning(p, embeddings["single"], embeddings["target_feat"], noise_level,
                                      use_conditioning=use_conditioning)
    return single_cond, pair_cond


# ------------------------------------------------------------------ transformer and denoiser


@torch.no_grad()
def transformer_pair_act(p: ParamScope, pair_cond, *, band_rows: int | None = None, out=None):
    """``pair_input_layer_norm`` of :func:`diffusion_transformer` (``diffusion_transformer.py:244``).

    ``p`` is the transformer's scope. ``band_rows`` normalizes the rows in bands, so only one band of
    the LayerNorm's temporaries exists at a time. ``out=pair_cond`` writes each normalized band over
    its input band (:func:`~src.ops.bands.rowwise`).
    """
    return rowwise(lambda x: _ln(p, "pair_input_layer_norm", x), pair_cond, band_rows, out=out)


def _token_bias_projection(token_bias_projection: str | None, attention_backend: str | None) -> str:
    """The checked product of :data:`TOKEN_BIAS_PROJECTIONS`. ``None`` follows ``attention_backend``: the fixed-tile
    ``"triton"`` product on a flash attention backend, ``"torch"`` or ``"triton"``, and ``"cublas"`` without one."""
    if token_bias_projection is None:
        token_bias_projection = "triton" if attention_backend in ("torch", "triton", "cute") else "cublas"
    if token_bias_projection not in TOKEN_BIAS_PROJECTIONS:
        raise ValueError(f"token_bias_projection must be one of {TOKEN_BIAS_PROJECTIONS}, got {token_bias_projection!r}")
    if token_bias_projection == "triton" and attention_backend not in ("torch", "triton", "cute"):
        raise ValueError("token_bias_projection='triton' runs on the flash attention backend: pass "
                         "attention_backend 'triton', 'cute', or 'torch' for its reference")
    return token_bias_projection


def _bf16_cache(cache_dtype, token_bias_projection: str) -> bool:
    """True for the BF16 cache. Raises for a dtype outside :data:`CACHE_DTYPES`, and for BF16 on cuBLAS."""
    if cache_dtype not in CACHE_DTYPES:
        raise ValueError(f"cache_dtype must be one of {CACHE_DTYPES}, got {cache_dtype!r}")
    if cache_dtype == torch.bfloat16 and token_bias_projection != "triton":
        raise ValueError("the BF16 cache projects its logits on the fixed-tile product, which converts each BF16 "
                         "load to float32: token_bias_projection must be 'triton', with a flash attention_backend")
    return cache_dtype == torch.bfloat16


def super_block_weights(p: ParamScope, super_block: int, *, super_block_size: int = 4, num_head: int = 16):
    """The pair logits projection of one super-block, ``(128, super_block_size, num_head)`` as stored."""
    weights = p.child("__layer_stack_with_per_layer", layer=super_block).get("pair_logits_projection", "weights")
    if tuple(weights.shape[1:]) != (super_block_size, num_head):
        raise ValueError(f"unexpected pair logits projection {tuple(weights.shape)}")
    return weights


@torch.no_grad()
def super_block_projection(p: ParamScope, pair_act, super_block: int, *, super_block_size: int = 4,
                           num_head: int = 16, token_bias_projection: str | None = None,
                           backend: str | None = None):
    """The pair logits of one super-block as projected, ``(N, N, super_block_size, num_head)``
    (``diffusion_transformer.py:246-251``), from :func:`transformer_pair_act`.

    ``token_bias_projection="triton"``, the default with a flash attention ``backend``, computes the product on
    the fixed-tile projection (:func:`~src.ops.attention.project_pair_bias`) on ``backend``, into the
    layout of ``"cublas"``, the default without a backend. The two differ in the last bits. A BF16 ``pair_act``,
    the BF16 cache, gives BF16 logits on the fixed-tile product only: each logit is the float32 sum rounded.
    """
    weights = super_block_weights(p, super_block, super_block_size=super_block_size, num_head=num_head)
    if _token_bias_projection(token_bias_projection, backend) == "cublas":
        if pair_act.dtype == torch.bfloat16:
            raise ValueError("a BF16 pair conditioning projects on the fixed-tile product only: cuBLAS would "
                             "multiply in BF16")
        return linear(pair_act, weights)
    out = torch.empty((*pair_act.shape[:-1], super_block_size, num_head), device=pair_act.device,
                      dtype=torch.bfloat16 if pair_act.dtype == torch.bfloat16 else torch.float32)
    attention_ops.project_pair_bias(pair_act, weights.reshape(weights.shape[0], -1), backend=backend,
                                    out=out.flatten(-2))
    return out


def block_logits(projection, block: int):
    """Block ``block``'s ``(num_head, N, N)`` logits from :func:`super_block_projection`, contiguous.

    A copy of one block's heads only, so the projection and a transposed copy of all its blocks never
    exist together. The values are those of :func:`super_block_logits` at ``[block]``.
    """
    return projection[:, :, block].permute(2, 0, 1).contiguous()


@torch.no_grad()
def super_block_logits(p: ParamScope, pair_act, super_block: int, *, super_block_size: int = 4,
                       num_head: int = 16, token_bias_projection: str | None = None, backend: str | None = None):
    """The pair logits of one super-block, ``(super_block_size, num_head, N, N)``
    (``diffusion_transformer.py:246-256``), from :func:`transformer_pair_act`."""
    # (N, N, blocks, heads) -> (blocks, heads, N, N), diffusion_transformer.py:252-256. Contiguous, so a
    # head's [N, N] logits are contiguous rows for the attention kernel, not every 64th value.
    return super_block_projection(p, pair_act, super_block, super_block_size=super_block_size,
                                  num_head=num_head, token_bias_projection=token_bias_projection,
                                  backend=backend).permute(2, 3, 0, 1).contiguous()


def _bias_rows(pair_act, weights, backend: str, rows: slice):
    """One block's ``[num_head, rows, N]`` pair logits for a band of query rows, on the fixed-tile product."""
    return attention_ops.project_pair_bias(pair_act[rows], weights, backend=backend)


@torch.no_grad()
def diffusion_transformer(p: ParamScope, act, mask, single_cond, pair_cond, *, num_blocks: int = 24,
                          super_block_size: int = 4, num_head: int = 16, num_intermediate_factor: int = 2,
                          pair_logits=None, pair_act=None, attention_backend: str | None = None,
                          token_bias_projection: str | None = None, query_band_rows: int | None = None,
                          pair_logit_blocks=None, packed_logit_blocks=None):
    """``Transformer`` (``diffusion_transformer.py:189-263``).

    ``p`` is the transformer's scope, ``diffuser/~/diffusion_head/transformer``. Its last path
    component prefixes the block parameters. ``act`` is ``(N, 768)``, ``mask`` ``(N,)``,
    ``single_cond`` ``(N, 384)`` and ``pair_cond`` ``(N, N, 128)``. The pair conditioning is
    normalized once. Each super-block of ``super_block_size`` blocks projects it to its own pair
    logits ``(super_block_size, num_head, N, N)``, block ``b`` of the super-block reads slice ``b``.
    ``pair_logits`` passes all logits already built (``DiffusionStatic.token_pair_logits``), and
    ``pair_act`` the normalized pair conditioning (:func:`transformer_pair_act`), from which each
    super-block then projects its own logits and each block copies its own heads
    (:func:`block_logits`); ``pair_cond`` is then unused. ``attention_backend`` selects the flash
    kernel for the attention core (``blocks.self_attention``).

    ``token_bias_projection`` names the product of the projected logits (:data:`TOKEN_BIAS_PROJECTIONS`):
    by default the fixed-tile product with a flash ``attention_backend``, and cuBLAS without one.
    ``query_band_rows`` bands the logits instead: each block projects only its own heads, for one band
    of ``query_band_rows`` query rows at a time, and the flash kernel runs that band against every key.
    Then only the normalized pair conditioning and one band of one block's logits exist, not a
    super-block's projection. It needs the ``"triton"`` projection, whose bands keep the bits of the whole
    product, and the flash kernel, and it projects from the normalized conditioning, so not from
    ``pair_logits``. On the Triton backend the bands keep the bits of one call when ``query_band_rows`` is
    a multiple of ``QUERY_BLOCK_ROWS``. :func:`sample_diffusion` checks that rule.

    ``pair_logit_blocks`` gives the logits of each block in turn instead, the logits in host memory: an iterator of
    ``(first, stop, logits)`` with block ``k``'s ``(num_head, N, N)`` logits as slices ``[k * num_head, (k + 1) *
    num_head)``, as :func:`~src.runtime.host_grid.read_slices` reads them. It takes no ``pair_logits``, ``pair_act``
    or ``query_band_rows``. The call reads the iterator to its end, so a CUDA graph captures the join of its copies.

    ``packed_logit_blocks`` yields one :class:`~src.kernels.packed_bias_attention.PackedBlockBias` per block in turn,
    from a :class:`~src.runtime.packed_logits.PackedLogitSession`. It takes a flash ``attention_backend`` and none of
    ``pair_logits``, ``pair_act``, ``query_band_rows`` or ``pair_logit_blocks``.
    """
    if num_blocks % super_block_size:
        raise ValueError(f"{num_blocks} blocks do not split into super-blocks of {super_block_size}")
    if pair_logit_blocks is not None and not (pair_logits is None and pair_act is None and query_band_rows is None):
        raise ValueError("pair_logit_blocks gives every block's logits: it takes no pair_logits, pair_act or "
                         "query_band_rows")
    if pair_logit_blocks is not None and packed_logit_blocks is not None:
        raise ValueError("give pair_logit_blocks or packed_logit_blocks, not both")
    if packed_logit_blocks is not None:
        if not (pair_logits is None and pair_act is None and query_band_rows is None):
            raise ValueError("packed_logit_blocks gives every block's logits: it takes no pair_logits, pair_act or "
                             "query_band_rows")
        if attention_backend not in ("torch", "triton", "cute"):
            raise ValueError("packed_logit_blocks runs on the flash attention backend: pass attention_backend "
                             "'triton', 'cute', or 'torch'")
    token_bias_projection = _token_bias_projection(token_bias_projection, attention_backend)
    if query_band_rows is not None:
        if token_bias_projection != "triton":
            raise ValueError("query bands project the pair logits on the fixed-tile product: pass a flash "
                             "attention_backend and token_bias_projection 'triton', its default there")
        if pair_logits is not None:
            raise ValueError("query bands project the pair logits from the normalized pair conditioning, "
                             "not from pair_logits")
        if query_band_rows < 1:
            raise ValueError("query_band_rows must be positive")
    name = p.scope.rsplit("/", 1)[-1]
    if (pair_logits is None and pair_act is None and pair_cond is not None
            and pair_logit_blocks is None and packed_logit_blocks is None):
        pair_act = transformer_pair_act(p, pair_cond)
    in_bands = query_band_rows is not None and pair_act is not None
    blocks = None if pair_logit_blocks is None else iter(pair_logit_blocks)
    packed_blocks = None if packed_logit_blocks is None else iter(packed_logit_blocks)
    for super_block in range(num_blocks // super_block_size):
        logits = projection = weights = None
        if pair_logits is not None:
            logits = pair_logits[super_block]
        elif in_bands:
            # Cast once per super-block, not once per band. A float32 copy of BF16 weights is exact.
            weights = super_block_weights(p, super_block, super_block_size=super_block_size,
                                          num_head=num_head).to(torch.float32)
        elif pair_act is not None:
            projection = super_block_projection(p, pair_act, super_block, super_block_size=super_block_size,
                                                num_head=num_head, token_bias_projection=token_bias_projection,
                                                backend=attention_backend)
        for block in range(super_block_size):
            layer = p.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer",
                            layer=(super_block, block))
            if packed_blocks is not None:
                bias = _next_packed_block(packed_blocks, super_block * super_block_size + block)
            elif blocks is not None:
                bias = _next_block(blocks, super_block * super_block_size + block, num_head)
            else:
                bias = logits[block] if logits is not None else (
                    None if projection is None else block_logits(projection, block))
            bias_rows = None if weights is None else functools.partial(
                _bias_rows, pair_act, weights[:, block], attention_backend)
            act = act + self_attention(layer, act, mask, bias, num_head=num_head, single_cond=single_cond,
                                       name=name, attention_backend=attention_backend, bias_rows=bias_rows,
                                       query_band_rows=None if bias_rows is None else query_band_rows)
            del bias, bias_rows
            act = act + transition_block(layer, act, num_intermediate_factor, single_cond, name=name)
        del logits, projection, weights
    if blocks is not None and next(blocks, None) is not None:  # the end of the reads joins their copies
        raise ValueError(f"pair_logit_blocks holds more than {num_blocks} blocks")
    if packed_blocks is not None and next(packed_blocks, None) is not None:
        raise ValueError(f"packed_logit_blocks holds more than {num_blocks} blocks")
    return act


def _next_block(blocks, block: int, num_head: int):
    """Block ``block``'s logits from the iterator of :func:`diffusion_transformer`'s ``pair_logit_blocks``."""
    try:
        first, stop, logits = next(blocks)
    except StopIteration:
        raise ValueError(f"pair_logit_blocks ended before block {block}") from None
    if (first, stop) != (block * num_head, (block + 1) * num_head):
        raise ValueError(f"block {block} reads slices [{block * num_head}, {(block + 1) * num_head}) of the logits, "
                         f"got [{first}, {stop})")
    return logits


def _next_packed_block(blocks, block: int) -> PackedBlockBias:
    """Block ``block``'s :class:`PackedBlockBias` from :func:`diffusion_transformer`'s ``packed_logit_blocks``."""
    try:
        bias = next(blocks)
    except StopIteration:
        raise ValueError(f"packed_logit_blocks ended before block {block}") from None
    if not isinstance(bias, PackedBlockBias):
        raise TypeError(f"packed_logit_blocks block {block} must be PackedBlockBias, got {type(bias).__name__}")
    return bias


@dataclass(frozen=True)
class DiffusionStatic:
    """Everything a denoiser call reads that does not change within a sampling run.

    ``atoms`` holds the atom encoder's position-free part and both atom transformers' pair logits. The
    token transformer reads ``token_pair_logits``, all ``24 x 16 x N x N`` float32 values, when they
    are cached, and otherwise ``token_pair_act``, the normalized ``N x N x 128`` pair conditioning,
    from which each call projects one super-block's logits at a time. With the BF16 cache, either one is BF16 and
    the atom parts stay float32. ``pair_cond`` is :func:`pair_conditioning`, or ``None`` once everything above is
    built from it. With the logits in host memory, ``token_logits_host`` holds the logits instead of
    ``token_pair_logits``, ``24 x 16`` slices of ``N x N``, and ``token_logits_buffers`` the two GPU buffers that each
    call reads one block into at a time (:func:`~src.runtime.host_grid.read_slices`). With a packed low-bit cache,
    ``token_logits_packed`` holds the :class:`~src.runtime.packed_logits.PackedLogitCache`.
    """

    pair_cond: torch.Tensor | None
    atoms: AtomCrossAttStatic
    token_pair_logits: list | None = None
    token_pair_act: torch.Tensor | None = None
    token_logits_host: HostStack | None = None
    token_logits_buffers: list | None = None
    token_logits_packed: PackedLogitCache | None = None


@torch.no_grad()
def diffusion_static(p, batch: Mapping, embeddings: Mapping, *, use_conditioning: bool = True,
                     gathers: AtomCrossAtt | None = None, pair_cond=None, cache_pair_logits: bool = True,
                     keep_pair_cond: bool = True, band_rows: int | None = None,
                     after_pair_cond: Callable[[], None] | None = None, token_bias_projection: str | None = None,
                     attention_backend: str | None = None, gather_in_bands: bool = False,
                     cache_in_bands: bool = False, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                     cache_dtype: torch.dtype = torch.float32, host_logits: bool = False,
                     packed_cache: str | None = None,
                     packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
                     packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
                     packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
                     packed_host_bases: bool = False) -> DiffusionStatic:
    """Build :class:`DiffusionStatic` for one sampling run. ``pair_cond`` may be given already built.

    ``cache_pair_logits=False`` keeps the normalized pair conditioning instead of the token
    transformer's logits, 128 values per token pair instead of 384, and does not keep the atom
    transformers' per-block conditioning terms. ``keep_pair_cond=False`` drops the
    pair conditioning itself, which no denoiser call reads once the static parts exist. ``band_rows``
    builds the pair conditioning and its normalization in bands of rows. With ``band_rows`` and ``keep_pair_cond=False``, a pair conditioning built here is
    normalized in place, so the two never exist as separate grids. ``after_pair_cond`` runs once the
    trunk pair has had its last read here, before anything else is built, for example to move the pair
    to the host (:func:`offload_pair_to_host`).

    ``token_bias_projection`` and ``attention_backend`` name the product of the cached logits
    (:func:`super_block_projection`): by default the fixed-tile product with a flash attention backend, and
    cuBLAS without one. ``gather_in_bands`` builds the atom encoder's 16-channel pair
    conditioning one band of ``band_rows`` token rows at a time, and gathers each band's atom pairs
    before the next band exists (:func:`.atom_attention.atom_encoder_static`). The values do not change.

    ``cache_in_bands`` is the banded cache build of store mode with the whole-run offload
    (:func:`_diffusion_static_in_bands`). It needs ``cache_pair_logits``, ``band_rows`` and
    ``keep_pair_cond=False``, and it builds the pair conditioning itself, so it takes no ``pair_cond`` and no
    ``after_pair_cond``. The trunk pair, ``embeddings['pair']``, may be a tensor or a host grid. No whole pair
    conditioning and no whole projection exists: the peak holds the cache and one band. The cache keeps the
    layout and the values of the build above, bit for bit with the fixed-tile product on the Triton backend when
    ``band_rows`` is a multiple of 64 (:func:`~src.ops.attention.project_pair_bias`).

    ``host_logits`` keeps that cache in page-locked host memory instead (:class:`DiffusionStatic`'s
    ``token_logits_host``), with the same bytes. Only ``cache_in_bands`` takes it. The GPU then holds one band's
    projection and two staging buffers of one band during the build, and two buffers of one block's logits after it.

    ``cache_dtype=torch.bfloat16`` builds the BF16 cache (:data:`CACHE_DTYPES`) on the ``"triton"`` product. The
    normalized pair conditioning rounds to BF16 band by band, before any projection. Store mode then projects BF16
    logits, in bands with ``cache_in_bands`` and whole without it, where the float32 conditioning is freed as it
    rounds. Recompute mode builds its cache in one pass over the bands of ``band_rows`` token rows
    (:func:`_diffusion_static_in_bands`): each band's pair conditioning feeds the atom encoder, and its normalized
    rows round into the cache. So no whole float32 conditioning exists beside the BF16 cache. That pass needs
    ``band_rows`` and ``keep_pair_cond=False``, and takes no ``pair_cond`` and no ``after_pair_cond``. Its cache
    equals the float32 cache of the same ``band_rows`` rounded to BF16, bit for bit.
    """
    p = _head_scope(p)
    token_bias_projection = _token_bias_projection(token_bias_projection, attention_backend)
    bf16 = _bf16_cache(cache_dtype, token_bias_projection)
    if packed_cache is not None:
        if packed_cache not in PACKED_CACHE_FORMATS:
            raise ValueError(f"packed_cache must be one of {PACKED_CACHE_FORMATS}, got {packed_cache!r}")
        if not cache_pair_logits:
            raise ValueError("packed_cache caches packed pair logits in store mode: it needs cache_pair_logits")
        if host_logits:
            raise ValueError("packed_cache cannot be combined with host_logits")
        if cache_dtype != torch.float32:
            raise ValueError("packed_cache cannot be combined with cache_dtype")
        if attention_backend not in ("torch", "triton", "cute"):
            raise ValueError("packed_cache runs on the flash attention backend: pass attention_backend 'triton', "
                             "'cute', or 'torch'")
        if token_bias_projection != "triton":
            raise ValueError("packed_cache projects pair logits on the fixed-tile product: token_bias_projection "
                             "must be 'triton'")
        if band_rows is None or band_rows < 1:
            raise ValueError("packed_cache builds packed pair logits in bands: it needs band_rows")
        pair = embeddings["pair"]
        n = pair_tokens(pair)
        if packed_cache in DYNAMIC_3D_FORMATS and band_rows < n and band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(f"packed_cache={packed_cache!r} needs band_rows to be a multiple of {PACKED_BIAS_TILE} "
                             f"(or >= N={n}), got {band_rows}")
        if pair_cond is not None or keep_pair_cond or after_pair_cond is not None:
            raise ValueError("packed_cache builds the pair conditioning one band at a time and keeps none: it takes "
                             "no pair_cond and no after_pair_cond, and needs keep_pair_cond=False")
        return _diffusion_static_in_bands(p, batch, embeddings, use_conditioning=use_conditioning, gathers=gathers,
                                          band_rows=band_rows, token_bias_projection=token_bias_projection,
                                          attention_backend=attention_backend, prefetch_depth=prefetch_depth,
                                          packed_cache=packed_cache, packed_tier_int4_frac=packed_tier_int4_frac,
                                          packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
                                          packed_tier_scores=packed_tier_scores,
                                          packed_host_bases=packed_host_bases)
    if host_logits and not cache_in_bands:
        raise ValueError("host_logits keeps the logits of the banded cache build in host memory: it needs "
                         "cache_in_bands")
    if cache_in_bands:
        if not cache_pair_logits:
            raise ValueError("cache_in_bands builds the cached pair logits: it needs cache_pair_logits")
        if band_rows is None or band_rows < 1:
            raise ValueError("cache_in_bands needs band_rows, the token rows of one band")
        if pair_cond is not None or keep_pair_cond or after_pair_cond is not None:
            raise ValueError("cache_in_bands builds the pair conditioning one band at a time and keeps none: it takes "
                             "no pair_cond and no after_pair_cond, and needs keep_pair_cond=False")
        return _diffusion_static_in_bands(p, batch, embeddings, use_conditioning=use_conditioning, gathers=gathers,
                                          band_rows=band_rows, token_bias_projection=token_bias_projection,
                                          attention_backend=attention_backend, prefetch_depth=prefetch_depth,
                                          cache_dtype=cache_dtype, host_logits=host_logits)
    if bf16 and not cache_pair_logits:
        if band_rows is None or band_rows < 1:
            raise ValueError("recompute mode builds its BF16 cache in bands: it needs band_rows, the token rows of "
                             "one band")
        if pair_cond is not None or keep_pair_cond or after_pair_cond is not None:
            raise ValueError("recompute mode builds its BF16 cache from the pair conditioning one band at a time and "
                             "keeps none: it takes no pair_cond and no after_pair_cond, and needs keep_pair_cond=False")
        return _diffusion_static_in_bands(p, batch, embeddings, use_conditioning=use_conditioning, gathers=gathers,
                                          band_rows=band_rows, token_bias_projection=token_bias_projection,
                                          attention_backend=attention_backend, prefetch_depth=prefetch_depth,
                                          cache_pair_logits=False, cache_dtype=cache_dtype)
    owned = pair_cond is None
    if owned:
        pair_cond = pair_conditioning(p, batch, embeddings["pair"], use_conditioning=use_conditioning,
                                      band_rows=band_rows, prefetch_depth=prefetch_depth)
    if after_pair_cond is not None:
        after_pair_cond()
    atoms = atom_encoder_static(p, batch, "diffusion", trunk_single_cond=embeddings["single"],
                                trunk_pair_cond=(lambda rows: pair_cond[rows]) if gather_in_bands else pair_cond,
                                gathers=gathers, with_block_statics=cache_pair_logits, band_rows=band_rows,
                                gather_in_bands=gather_in_bands)
    transformer = p.child("transformer")
    pair_cond32 = pair_cond.to(torch.float32)
    in_place = owned and not keep_pair_cond and band_rows is not None and pair_cond32 is pair_cond
    pair_act = transformer_pair_act(transformer, pair_cond32, band_rows=band_rows,
                                    out=pair_cond32 if in_place else None)
    del pair_cond32
    if not keep_pair_cond:
        pair_cond = None  # the logits below read pair_act only, so free the conditioning first
    if bf16:
        pair_act = pair_act.to(torch.bfloat16)  # store mode's rounding point: the float32 grid is freed here
    token_logits = None
    if cache_pair_logits:
        # The last super-block's projection is the last read of pair_act, so pair_act is freed before
        # that projection's transposed copy exists. The values are those of super_block_logits.
        token_logits = []
        last = NUM_BLOCKS // SUPER_BLOCK_SIZE - 1
        for index in range(last + 1):
            projection = super_block_projection(transformer, pair_act, index,
                                                token_bias_projection=token_bias_projection,
                                                backend=attention_backend)
            if index == last:
                pair_act = None
            token_logits.append(projection.permute(2, 3, 0, 1).contiguous())
            del projection
    return DiffusionStatic(pair_cond if keep_pair_cond else None, atoms, token_logits, pair_act)


@torch.no_grad()
def _diffusion_static_in_bands(p: ParamScope, batch: Mapping, embeddings: Mapping, *, use_conditioning: bool,
                               gathers: AtomCrossAtt | None, band_rows: int, token_bias_projection: str,
                               attention_backend: str | None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                               cache_pair_logits: bool = True, cache_dtype: torch.dtype = torch.float32,
                               host_logits: bool = False, packed_cache: str | None = None,
                               packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
                               packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
                               packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
                               packed_host_bases: bool = False) -> DiffusionStatic:
    """The banded cache build of store mode (``diffusion_static``'s ``cache_in_bands``), and the one-pass build of
    recompute mode's BF16 cache (``cache_pair_logits=False``).

    The atom parts come first. One pass over the bands of the trunk pair makes each band's rows of the pair
    conditioning (:func:`_pair_conditioning_rows`), and the atom encoder gathers its share of them before the next
    band exists (``gather_in_bands`` of :func:`.atom_attention.atom_encoder_static`). A second pass makes each band's
    pair conditioning again and normalizes it. Each super-block projects the band into a contiguous
    ``[rows, N, 4, 16]`` tensor, the layout of :func:`super_block_projection`, and copies it into those rows of its
    cache, ``[4, 16, N, N]``, which the first band allocates. Each band runs the operations of the build without
    bands on the same rows. Only the projection's product sees fewer rows, and the fixed-tile product keeps their
    bits. With the BF16 cache each band's normalized conditioning rounds to BF16 before its projections.

    With ``host_logits`` the cache is a :class:`~src.runtime.host_grid.HostStack` of ``24 x 16`` slices of
    ``N x N``, page-locked before the second pass. Super-block ``s`` holds slices ``[64 s, 64 s + 64)`` in the order of
    its ``[4, 16]`` blocks and heads, so block ``k`` holds slices ``[16 k, 16 k + 16)``. A
    :class:`~src.runtime.host_grid.SliceWriter` stores each projection's ``[64, rows, N]`` view in those rows of the
    super-block's slices, through two staging buffers. The bytes are those of the cache on the GPU. The build then
    makes the two buffers of :func:`~src.runtime.host_grid.read_slices`, and it closes the stack when it fails.

    Recompute mode makes the first pass only. Each band's pair conditioning feeds the atom encoder, and its
    normalized rows, rounded to ``cache_dtype``, go into an ``[N, N, 128]`` cache, which the first band allocates.
    The atom encoder then builds no per-block conditioning terms, as recompute mode's build without bands.
    """
    pair = embeddings["pair"]
    device = batch["pred_dense_atom_mask"].device
    n = pair.n if isinstance(pair, HostGrid) else pair.shape[0]

    def cond_rows(band, rows):
        return _pair_conditioning_rows(p, batch, band, use_conditioning, rows)

    transformer = p.child("transformer")
    token_pair_act = []  # recompute mode: the one [N, N, 128] cache, made with the first band
    bands = pair_bands(pair, band_rows, device, prefetch_depth=prefetch_depth)
    try:
        def rows_of(rows):
            # atom_encoder_static asks for the bands in order, from row 0, as pair_bands yields them.
            start, stop, band = next(bands)
            if (start, stop) != (rows.start, rows.stop):
                raise RuntimeError(f"the atom encoder asked for rows [{rows.start}, {rows.stop}), and the next band "
                                   f"of the trunk pair is [{start}, {stop})")
            cond = cond_rows(band, rows)
            if not cache_pair_logits:
                act = transformer_pair_act(transformer, cond.to(torch.float32)).to(cache_dtype)
                if not token_pair_act:
                    token_pair_act.append(act.new_empty((n, *act.shape[1:])))
                token_pair_act[0][start:stop] = act
                del act
            return cond

        atoms = atom_encoder_static(p, batch, "diffusion", trunk_single_cond=embeddings["single"],
                                    trunk_pair_cond=rows_of, gathers=gathers, with_block_statics=cache_pair_logits,
                                    band_rows=band_rows, gather_in_bands=True)
        if next(bands, None) is not None:
            raise RuntimeError("the atom encoder left bands of the trunk pair unread")
    finally:
        bands.close()  # a ring of a host grid makes the current stream wait for its copies
    if not cache_pair_logits:
        return DiffusionStatic(None, atoms, None, token_pair_act[0])
    cache = []  # (blocks, heads, N, N) per super-block, made with the first band's projection
    stack = writer = packed_writer = None
    heads = None
    if host_logits or packed_cache is not None:
        heads = super_block_weights(transformer, 0).shape[-1]
    if host_logits:
        stack = HostStack(NUM_BLOCKS * heads, n, cache_dtype, pin=device.type == "cuda")
    if packed_cache is not None:
        packed_writer = PackedLogitWriter(
            NUM_BLOCKS, heads, n, packed_cache, device, band_rows=band_rows,
            host_bases=packed_host_bases,
            tier_int4_frac=packed_tier_int4_frac, tier_u2_3d_frac=packed_tier_u2_3d_frac,
            tier_scores=packed_tier_scores,
        )
        valid_k = batch["seq_mask"].to(device=device, dtype=torch.bool)
    else:
        valid_k = None
    try:
        if stack is not None:
            writer = SliceWriter(stack, SUPER_BLOCK_SIZE * heads, band_rows, device)
        bands = pair_bands(pair, band_rows, device, prefetch_depth=prefetch_depth)
        try:
            for start, stop, band in bands:
                pair_act = transformer_pair_act(transformer, cond_rows(band, slice(start, stop)).to(torch.float32))
                del band
                if cache_dtype == torch.bfloat16 or packed_writer is not None:
                    pair_act = pair_act.to(torch.bfloat16)  # the cache's rounding point, before the projections
                for index in range(NUM_BLOCKS // SUPER_BLOCK_SIZE):
                    projection = super_block_projection(transformer, pair_act, index,
                                                        token_bias_projection=token_bias_projection,
                                                        backend=attention_backend)
                    if packed_writer is not None:
                        for b_in in range(SUPER_BLOCK_SIZE):
                            packed_writer.write_band(index * SUPER_BLOCK_SIZE + b_in, start,
                                                     projection[:, :, b_in, :].permute(2, 0, 1),
                                                     valid_k=valid_k, backend=attention_backend)
                    elif writer is not None:
                        # [rows, N, blocks * heads] as [blocks * heads, rows, N]: the slices of this super-block
                        group = SUPER_BLOCK_SIZE * heads
                        writer.store(index * group, (index + 1) * group, start, stop,
                                     projection.flatten(2).permute(2, 0, 1))
                    else:
                        if index == len(cache):
                            cache.append(projection.new_empty((*projection.shape[2:], n, n)))
                        cache[index][:, :, start:stop] = projection.permute(2, 3, 0, 1)
                    del projection
                del pair_act
        finally:
            bands.close()  # also when a band fails, for example out of memory partway through the build
            if writer is not None:
                writer.close()  # the current stream waits for the last stores, so the staging buffers may go
                writer = None
        if packed_writer is not None:
            packed = packed_writer.finish()
            packed_writer = None
            return DiffusionStatic(None, atoms, None, None, None, None, packed)
        buffers = None if stack is None else slice_buffers(stack, heads, device)
    except BaseException:
        if packed_writer is not None:
            packed_writer.close()
        if stack is not None:
            stack.close()
        raise
    if stack is not None:
        return DiffusionStatic(None, atoms, None, None, stack, buffers)
    return DiffusionStatic(None, atoms, cache, None)


@torch.no_grad()
def diffusion_head(p: ParamScope, positions_noisy, noise_level, batch: Mapping, embeddings: Mapping, *,
                   use_conditioning: bool = True, pair_cond=None, gathers: AtomCrossAtt | None = None,
                   trace: dict | None = None, static: DiffusionStatic | None = None,
                   attention_backend: str | None = None, token_bias_projection: str | None = None,
                   query_band_rows: int | None = None, packed_logit_blocks=None):
    """``DiffusionHead.__call__`` (``diffusion_head.py:211-303``), one denoiser call.

    ``positions_noisy`` is ``(num_tokens, 24, 3)``, or ``(num_samples, num_tokens, 24, 3)`` for several
    samples at one noise level, as the official ``hk.vmap`` batches them. ``noise_level`` is a scalar.
    Returns the denoised positions in the shape of ``positions_noisy``, zero at masked atoms. ``pair_cond`` may hold the
    output of :func:`pair_conditioning`. Official AF3's source builds it in every call. ``static``, from
    :func:`diffusion_static` with the same batch and embeddings, replaces ``pair_cond`` and every other
    part that does not depend on the positions or the noise level. A ``static`` with the logits in host memory
    (``token_logits_host``) gives the token transformer each block's logits one block ahead
    (:func:`~src.runtime.host_grid.read_slices`). A ``static`` with ``token_logits_packed`` feeds packed low-bit blocks
    through ``packed_logit_blocks`` (:class:`~src.runtime.packed_logits.PackedLogitSession`). ``attention_backend`` runs
    the token transformer's attention through the flash kernel. ``token_bias_projection`` and ``query_band_rows``
    choose how the token transformer projects its pair logits (:func:`diffusion_transformer`). ``trace``,
    when given a dict, receives the intermediate activations.

    Official quirk, kept: the atom encoder takes the raw trunk single output as its single
    conditioning (``diffusion_head.py:240``), not the conditioned ``single_cond`` and not scaled
    by ``use_conditioning``. Its pair conditioning is the conditioned ``pair_cond``.
    """
    p = _head_scope(p)
    noise_level = _level(noise_level, positions_noisy)
    if static is not None and static.token_pair_logits is None and static.token_pair_act is None and (
            static.token_logits_host is None and static.token_logits_packed is None):
        raise ValueError("the static parts hold no pair logits of the token transformer and nothing to project them "
                         "from (diffusion_static)")
    if static is not None:
        # Only the single conditioning depends on the noise level. The pair parts come from static.
        trunk_single_cond = single_conditioning(p, embeddings["single"], embeddings["target_feat"], noise_level,
                                                use_conditioning=use_conditioning)
        trunk_pair_cond = static.pair_cond
    else:
        trunk_single_cond, trunk_pair_cond = conditioning(p, batch, embeddings, noise_level,
                                                          use_conditioning=use_conditioning, pair_cond=pair_cond)
    sequence_mask = batch["seq_mask"]
    atom_mask = batch["pred_dense_atom_mask"].to(positions_noisy.dtype)

    act = positions_noisy * atom_mask[..., None]
    act = act / torch.sqrt(noise_level**2 + SIGMA_DATA**2)
    if trace is not None:
        trace["token_atoms_act"] = act
    enc = atom_cross_att_encoder(p, batch, "diffusion", token_atoms_act=act,
                                 trunk_single_cond=embeddings["single"], trunk_pair_cond=trunk_pair_cond,
                                 gathers=gathers, static=None if static is None else static.atoms)
    act = enc.token_act.to(torch.float32)
    if trace is not None:
        trace.update(single_cond=trunk_single_cond, pair_cond=trunk_pair_cond, enc_token_act=act)
    act = act + _linear(p, "single_cond_embedding_projection", _ln(p, "single_cond_embedding_norm",
                                                                   trunk_single_cond), highest=True)
    if trace is not None:
        trace["transformer_input"] = act
    stack = None if static is None else static.token_logits_host
    packed = None if static is None else static.token_logits_packed
    blocks = None if stack is None else read_slices(stack, stack.count // NUM_BLOCKS, positions_noisy.device,
                                                    buffers=static.token_logits_buffers)
    packed_blocks = packed_logit_blocks
    if packed is not None and packed_blocks is None:
        if packed.fmt == "int4":
            if packed.bases_on_host:
                raise ValueError("packed cache with host_bases=True requires packed_logit_blocks from a PackedLogitSession")
            packed_blocks = (PackedBlockBias(base, None) for base in packed.bases)
        else:
            raise ValueError(f"packed cache {packed.fmt!r} requires packed_logit_blocks from a PackedLogitSession")
    try:
        act = diffusion_transformer(p.child("transformer"), act,
                                    sequence_mask.to(torch.float32).expand(act.shape[:-1]),
                                    trunk_single_cond.to(torch.float32),
                                    None if trunk_pair_cond is None else trunk_pair_cond.to(torch.float32),
                                    pair_logits=None if static is None else static.token_pair_logits,
                                    pair_act=None if static is None else static.token_pair_act,
                                    attention_backend=attention_backend, token_bias_projection=token_bias_projection,
                                    query_band_rows=query_band_rows, pair_logit_blocks=blocks,
                                    packed_logit_blocks=packed_blocks)
    finally:
        if blocks is not None:
            blocks.close()  # after an error too: the current stream waits for the copies of the reads
        if packed_blocks is not None and hasattr(packed_blocks, "close"):
            packed_blocks.close()
    if trace is not None:
        trace["transformer_output"] = act
    act = _ln(p, "output_norm", act)
    if trace is not None:
        trace["output_norm"] = act
    position_update = atom_cross_att_decoder(
        p, act, enc, batch, "diffusion", gathers=gathers,
        pair_logits=None if static is None else static.atoms.decoder_pair_logits,
        block_statics=None if static is None else static.atoms.decoder_blocks)
    if trace is not None:
        trace["position_update"] = position_update

    skip_scaling = SIGMA_DATA**2 / (noise_level**2 + SIGMA_DATA**2)
    out_scaling = noise_level * SIGMA_DATA / torch.sqrt(noise_level**2 + SIGMA_DATA**2)
    return (skip_scaling * positions_noisy + out_scaling * position_update) * atom_mask[..., None]


# ------------------------------------------------------------------ sampler


def _randn(shape, generator: torch.Generator | None, device, dtype=torch.float32) -> torch.Tensor:
    """Standard normal draws of ``shape`` from ``generator`` on ``device``."""
    # Draw on the generator's own device, then move: a CPU generator may feed a GPU run.
    source = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=source, dtype=dtype).to(device)


@dataclass(frozen=True)
class SamplerDraws:
    """The standard normal draws of one sampling run (``diffusion_head.py:333-376``).

    ``rotation`` holds the ``(2, 3)`` draws that :func:`random_rotation` turns into a rotation, one
    per step and sample. All draws are unscaled: the sampler scales ``initial`` by the first noise
    level and ``noise`` by the step's noise scale. The draws may be any floating dtype on any device.
    :func:`sample` reads them as float32 on the atom mask's device, as the official JAX draws are
    float32. :meth:`check` rejects draws that are not floating point.
    """

    initial: torch.Tensor  # (num_samples, num_tokens, atoms, 3)
    rotation: torch.Tensor  # (num_steps, num_samples, 2, 3)
    translation: torch.Tensor  # (num_steps, num_samples, 3)
    noise: torch.Tensor  # (num_steps, num_samples, num_tokens, atoms, 3)

    @property
    def num_steps(self) -> int:
        return self.noise.shape[0]

    @property
    def num_samples(self) -> int:
        return self.initial.shape[0]

    @classmethod
    def draw(cls, num_steps: int, num_samples: int, atom_shape, *, generator: torch.Generator | None = None,
             device=None, dtype=torch.float32) -> SamplerDraws:
        """Fresh draws from ``generator``, which must live on ``device``."""
        atom_shape = tuple(atom_shape)
        shapes = ((num_samples, *atom_shape, 3), (num_steps, num_samples, 2, 3), (num_steps, num_samples, 3),
                  (num_steps, num_samples, *atom_shape, 3))
        return cls(*(_randn(shape, generator, device, dtype) for shape in shapes))

    def check(self, num_steps: int, num_samples: int, atom_shape) -> None:
        atom_shape = tuple(atom_shape)
        expected = {
            "initial": (num_samples, *atom_shape, 3), "rotation": (num_steps, num_samples, 2, 3),
            "translation": (num_steps, num_samples, 3), "noise": (num_steps, num_samples, *atom_shape, 3),
        }
        for field, shape in expected.items():
            tensor = getattr(self, field)
            got = tuple(tensor.shape)
            if got != shape:
                raise ValueError(f"draws.{field} has shape {got}, the sampler needs {shape}")
            if not tensor.is_floating_point():
                raise TypeError(f"draws.{field} has dtype {tensor.dtype}, the sampler needs floating draws")


@torch.no_grad()
def sample(denoising_step: Callable, atom_mask, *, num_steps: int = 200, num_samples: int = 5,
           draws: SamplerDraws | None = None, generator: torch.Generator | None = None, gamma_0: float = 0.8,
           gamma_min: float = 1.0, noise_scale: float = 1.003, step_scale: float = 1.5,
           return_trajectory: bool = False, batch_samples: bool = False,
           draw_tokens: int | None = None) -> dict[str, torch.Tensor]:
    """``sample`` (``diffusion_head.py:306-381``), the stochastic sampler of official AF3.

    ``denoising_step(positions_noisy, noise_level)`` maps ``(num_tokens, atoms, 3)`` positions to
    denoised positions. Each step re-augments every sample with a random rotation and translation,
    raises the noise level from ``prev`` to ``t_hat = prev (1 + gamma)``, adds noise of scale
    ``noise_scale * sqrt(t_hat^2 - prev^2)``, and takes an Euler step of ``step_scale`` times the
    step to the next level. ``gamma`` is ``gamma_0`` while the next level is above ``gamma_min``,
    else 0. The official defaults are 200 steps and 5 samples (``diffusion_head.py:124-127``). The defaults
    of ``gamma_0``, ``gamma_min``, ``noise_scale`` and ``step_scale`` are those of ``SampleConfig``
    (``diffusion_head.py:103-106``).

    Randomness comes from ``draws`` when given, else from ``generator`` step by step. Draws are read
    as float32 on the device of ``atom_mask``. Samples run one after another, as the official
    ``hk.vmap`` runs them independently. With ``batch_samples`` one denoiser call takes all samples of
    a step, ``(num_samples, num_tokens, atoms, 3)``, as the vmap does; the draws are made in the same
    order. The noise lands on masked atoms too and is carried to the output, as in official AF3.

    ``draw_tokens`` draws the initial positions and the noise of every step for the first ``draw_tokens`` tokens
    only, and gives the tokens after them zero. A batch padded to a larger bucket (:mod:`.buckets`) then draws the
    numbers of the input bucket, in the same order, so its real atoms get the noise of the unpadded run. The padding
    tokens are masked, so their zero noise reaches no real atom.

    Returns ``atom_positions`` ``(num_samples, num_tokens, atoms, 3)`` and ``mask``, a new tensor
    that repeats ``atom_mask`` per sample (``jnp.tile`` at ``diffusion_head.py:379``). With
    ``return_trajectory`` it also returns ``trajectory`` ``(num_steps, num_samples, ...)``, the
    positions after every step, and ``t_hat`` ``(num_steps,)``, the noise level of every step's
    denoiser call.
    """
    mask = atom_mask
    atom_shape = tuple(mask.shape)
    device = mask.device
    if draws is not None:
        draws.check(num_steps, num_samples, atom_shape)
    if draw_tokens is not None:
        if draws is not None:
            raise ValueError("draw_tokens sets the draws of the generator: give draws at the batch's shape instead")
        if not 0 < draw_tokens <= atom_shape[0]:
            raise ValueError(f"draw_tokens {draw_tokens} must lie in 1 ... {atom_shape[0]}, the batch's tokens")
    levels = noise_levels(num_steps, device=device)

    def draw(*shape):
        return _randn(shape, generator, device)

    def draw_atoms(*lead):
        """Draws of ``(*lead, *atom_shape, 3)``: those of ``draw_tokens`` tokens, then zeros on the token axis."""
        if draw_tokens is None:
            return draw(*lead, *atom_shape, 3)
        value = draw(*lead, draw_tokens, *atom_shape[1:], 3)
        return torch.nn.functional.pad(value, (0, 0) * len(atom_shape) + (0, atom_shape[0] - draw_tokens))

    def read(value):
        return value.to(device=device, dtype=torch.float32)

    initial = read(draws.initial) if draws is not None else draw_atoms(num_samples)
    positions = [initial[s] * levels[0] for s in range(num_samples)]
    noise_level_prev = levels[0]
    trajectory, t_hats = [], []
    for step in range(num_steps):
        noise_level = levels[step + 1]
        gamma = gamma_0 * (noise_level > gamma_min).to(torch.float32)
        t_hat = noise_level_prev * (1 + gamma)
        # Don't take the square root of a tiny negative number (diffusion_head.py:345-347).
        step_noise_scale = noise_scale * torch.sqrt(torch.clamp(t_hat**2 - noise_level_prev**2, min=0.0))
        noisy = []
        for s in range(num_samples):
            if draws is not None:
                rotation, translation = read(draws.rotation[step, s]), read(draws.translation[step, s])
                noise = read(draws.noise[step, s])
            else:
                rotation, translation, noise = draw(2, 3), draw(3), draw_atoms()
            augmented = random_augmentation(positions[s], mask, rotation, translation)
            noisy.append(augmented + step_noise_scale * noise)
            if not batch_samples:
                positions[s] = _euler(denoising_step, noisy[s], t_hat, noise_level, step_scale)
        if batch_samples:
            stepped = _euler(denoising_step, torch.stack(noisy), t_hat, noise_level, step_scale)
            positions = list(stepped.unbind(0))
        noise_level_prev = noise_level
        if return_trajectory:
            trajectory.append(torch.stack(positions))
            t_hats.append(t_hat)
    out = {"atom_positions": torch.stack(positions), "mask": mask[None].repeat(num_samples, *([1] * mask.ndim))}
    if return_trajectory:
        out["trajectory"] = torch.stack(trajectory)
        out["t_hat"] = torch.stack(t_hats)
    return out


def _euler(denoising_step: Callable, positions_noisy, t_hat, noise_level, step_scale: float):
    """One Euler step of the sampler (``diffusion_head.py:366-372``)."""
    positions_denoised = denoising_step(positions_noisy, t_hat)
    grad = (positions_noisy - positions_denoised) / t_hat
    d_t = noise_level - t_hat
    return positions_noisy + step_scale * d_t * grad


def _token_centroids_3d(
    atom_positions: torch.Tensor,
    atom_mask: torch.Tensor,
    seq_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked per-token 3D atom centroids for ``(N, A, 3)`` or ``(S, N, A, 3)`` denoised AF3 coordinates."""
    am = atom_mask.to(device=atom_positions.device, dtype=torch.float32)
    atom_cnt = am.sum(dim=-1)
    tok_valid = seq_mask.to(device=atom_positions.device, dtype=torch.bool) & (atom_cnt > 0.0)
    pos_f = atom_positions.float()
    if pos_f.ndim == 3:
        centroids = (pos_f * am[:, :, None]).sum(dim=-2) / atom_cnt.clamp_min(1.0)[:, None]
    elif pos_f.ndim == 4:
        centroids = (pos_f * am[None, :, :, None]).sum(dim=-2) / atom_cnt.clamp_min(1.0)[None, :, None]
    else:
        raise ValueError(f"atom_positions must be 3D or 4D, got {tuple(atom_positions.shape)}")
    return centroids, tok_valid


@torch.no_grad()
def sample_diffusion(p, batch: Mapping, embeddings: Mapping, *, num_steps: int = 200, num_samples: int = 5,
                     draws: SamplerDraws | None = None, generator: torch.Generator | None = None,
                     cache_pair_cond: bool = True, cache_static: bool = True, use_conditioning: bool = True,
                     gathers: AtomCrossAtt | None = None, attention_backend: str | None = None,
                     cuda_graph: bool = False, cache_pair_logits: bool = True, band_rows: int | None = None,
                     release_cache: bool = True, offload_pair: bool = False, token_bias_projection: str | None = None,
                     offload_whole: bool = False, host_pair: bool | None = None,
                     prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, cache_dtype: torch.dtype = torch.float32,
                     host_logits: bool = False, packed_cache: str | None = None,
                     packed_r_cut: float = DEFAULT_CONTACT_RADIUS,
                     packed_sigma_cut: float = DEFAULT_SIGMA_CUT,
                     packed_res_keep_frac: float | None = None,
                     packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
                     packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
                     packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
                     packed_host_bases: bool = False,
                     packed_telemetry_out: dict | None = None, **sample_kwargs) -> dict[str, torch.Tensor]:
    """``Model._sample_diffusion`` (``model.py:249-270``): the sampler around the denoiser.

    ``p`` is the head's ``ParamScope``, or the ``OfficialParams``. ``embeddings`` holds the trunk
    outputs ``single`` and ``pair``, which ``model.py:298-299`` casts to float32 after every pass,
    and the 447-channel ``target_feat``. That one is not cast: it is BF16 under the official policy
    (``bfloat16='all'``, ``model.py:159``) and float32 on the verification path. The single
    conditioning concatenates it with the float32 single, which promotes it to float32
    (``diffusion_head.py:176-177``).

    With ``cache_pair_cond`` the pair conditioning is built once for the whole run. Official AF3's
    source builds it in every denoiser call, and its compiled sampler once per loop trip of four steps.
    It depends only on the trunk pair output and the batch, so both give the same numbers. With
    ``cache_static`` as well, every other position-free part is built once (:class:`DiffusionStatic`),
    again with the same numbers. The token transformer's pair logits then hold ``24 x 16 x N x N``
    float32 values for the run, 1.5 GiB at ``N = 1024``.

    ``cache_pair_logits=False`` caches the normalized pair conditioning instead of the token
    transformer's logits (:func:`diffusion_static`), a third of the memory, and projects one
    super-block's logits per call. ``band_rows`` builds the pair conditioning in bands of rows.

    ``cuda_graph`` captures one denoiser call in a CUDA graph and replays it for every step and sample.
    Every call has the same shapes, so the replay runs the same kernels without launching each one
    from Python. It needs CUDA tensors.

    ``release_cache`` returns the allocator's cached free blocks to the device when the phase starts
    and again before the graph's warm-up. The trunk leaves large free blocks behind, and a warm-up on a
    side stream cannot reuse free blocks of the default stream. It changes no value.

    ``offload_pair``, the diffusion offload, moves the trunk pair to ordinary host memory right after the pair
    conditioning is built, its last read, so neither the rest of the static build nor any denoiser call holds
    it (:func:`offload_pair_to_host`). It replaces ``embeddings['pair']`` in the caller's dict, and
    :func:`~src.runtime.memory.restore_pair` brings it back for the heads. It needs
    ``cache_pair_cond`` and changes no value.

    ``token_bias_projection`` names the matrix product of the token transformer's pair logits
    (:data:`TOKEN_BIAS_PROJECTIONS`). ``None`` takes ``"triton"``, the fixed-tile projection, with a flash
    ``attention_backend``, in both modes and with either offload, and ``"cublas"``, ``primitives.linear``, without
    an attention backend. ``"cublas"`` with a backend is the reference product of the tests. The two differ in
    the last bits. Both modes take the same product, so store mode and recompute mode stay bit-identical with
    either.

    ``offload_whole`` is step 1 of the bands-with-offload design, in either mode. The static build gathers the
    atom encoder's 16-channel pair conditioning one band of ``band_rows`` token rows at a time (``gather_in_bands``
    of :func:`diffusion_static`). In recompute mode each denoiser call also projects each block's pair logits for
    one band of ``band_rows`` query rows at a time, and the flash kernel runs that band
    (:func:`diffusion_transformer`). So the sampler holds the normalized pair conditioning, 512 bytes per token
    pair, and one band, where recompute mode also holds one super-block's projection and one block's copy
    of it, 320 bytes per token pair more. In store mode the denoiser calls read the cache as they do without the
    offload, and the static build makes the cache one band of ``band_rows`` token rows at a time
    (``cache_in_bands`` of :func:`diffusion_static`). So the build holds the cache, 1536 bytes per token pair, and
    one band. The build without bands peaks at 2048 bytes per token pair beside the trunk pair: five super-blocks,
    the whole pair conditioning and the last super-block's projection. The whole-run offload needs a flash
    attention backend and the ``"triton"`` product, the default there. Its samples equal those of the same product
    without it, in either mode, bit for bit on the Triton backend when the token count is a multiple of 16
    (``tests/core/models/af3/test_diffusion_offload.py``, ``tests/core/models/af3/test_store_offload.py``).
    There ``band_rows`` must be a multiple of 64. In recompute mode that is the flash kernel's query block,
    ``QUERY_BLOCK_ROWS``, so each program of a band holds the rows of a program without bands
    (:func:`~src.ops.attention.flash_self_attention`). With IEEE float32 products, bands of 48 rows changed
    the last bits. In store mode it is the row tile of the fixed-tile projection
    (:func:`~src.ops.attention.project_pair_bias`).

    ``host_pair`` is step 2 of that design, and ``None`` follows ``offload_whole``. It moves a GPU trunk pair to a
    :class:`~src.runtime.host_grid.HostGrid` right after the pair conditioning is built, as
    ``offload_pair`` moves it, but into host memory page-locked at its exact size
    (:func:`~src.runtime.memory.pair_to_host_grid`). The pair then stays there: the heads read it in
    bands, and :func:`~src.runtime.memory.close_pair` unlocks it after the distogram. It needs
    ``cache_pair_cond``, changes no value, and makes ``offload_pair`` redundant. A pair already in host memory
    stays as it is. In store mode with ``offload_whole``, either move comes before the banded cache build, which
    reads the pair's bands from host memory.

    ``cache_dtype=torch.bfloat16`` keeps the token transformer's cache in BF16 (:func:`diffusion_static`), half the
    bytes of the float32 cache, in either mode and with or without either offload. It needs a flash attention
    backend, the ``"triton"`` product, ``cache_pair_cond``, ``cache_static`` and ``band_rows``. In recompute mode the
    static build then runs in bands, so the trunk pair leaves the GPU before it, as in store mode with
    ``offload_whole``. Store mode and recompute mode read the same BF16 logits, so their samples stay bit-identical.

    ``host_logits`` keeps store mode's cache of pair logits in page-locked host memory for the sampling run, 768
    bytes per token pair in BF16 and 1536 in float32 (``host_logits`` of :func:`diffusion_static`). Each denoiser call
    copies each block's ``[16, N, N]`` logits into one of two GPU buffers, one block ahead of its attention, so the GPU
    holds 64 bytes per token pair of them in BF16. It needs ``cache_pair_logits`` and ``offload_whole``, whose banded
    build makes the cache. It changes no value: the samples equal those of store mode with ``offload_whole``, bit for
    bit on any backend (``tests/core/models/af3/test_host_logits.py``). Each call copies the whole cache, so
    ``batch_samples`` makes one copy serve every sample. The stack is page-locked in the static build, before a CUDA
    graph's warm-up, and the sampler closes it when it ends or fails.
    """
    if host_pair is None:
        host_pair = offload_whole
    if offload_pair and not cache_pair_cond:
        raise ValueError("offload_pair needs cache_pair_cond: without it every denoiser call reads the pair")
    if host_pair and not cache_pair_cond:
        raise ValueError("host_pair needs cache_pair_cond: without it every denoiser call reads the pair")
    if offload_whole and attention_backend not in ("torch", "triton", "cute"):
        raise ValueError("offload_whole runs on the flash attention backend: pass attention_backend 'triton', "
                         "'cute', or 'torch' for its reference")
    token_bias_projection = _token_bias_projection(token_bias_projection, attention_backend)
    if offload_whole:
        if token_bias_projection != "triton":
            raise ValueError("offload_whole projects the pair logits on the fixed-tile product: token_bias_projection "
                             "must be 'triton'")
        if not (cache_pair_cond and cache_static):
            raise ValueError("offload_whole builds the static parts once, in bands: it needs cache_pair_cond and "
                             "cache_static")
        if band_rows is None or band_rows < 1:
            raise ValueError("offload_whole needs band_rows, the rows of one band")
        if attention_backend in ("triton", "cute") and band_rows % QUERY_BLOCK_ROWS:
            raise ValueError("with the Triton/CuTe backend, offload_whole needs band_rows that are a multiple of the flash "
                             f"kernel's query block of {QUERY_BLOCK_ROWS} rows, which is also the row tile of the "
                             f"fixed-tile projection, got {band_rows}")
    if cache_dtype == torch.bfloat16:
        if attention_backend not in ("torch", "triton", "cute"):
            raise ValueError("the BF16 cache runs on the flash attention backend: pass attention_backend 'triton', "
                             "'cute', or 'torch' for its reference")
        if not (cache_pair_cond and cache_static):
            raise ValueError("the BF16 cache is part of the static build: it needs cache_pair_cond and cache_static")
        if band_rows is None or band_rows < 1:
            raise ValueError("the BF16 cache rounds the pair conditioning band by band: it needs band_rows")
    if packed_cache is not None and host_logits:
        raise ValueError("packed_cache cannot be combined with host_logits")
    if host_logits and not (cache_pair_logits and offload_whole):
        raise ValueError("host_logits keeps store mode's cache of pair logits in host memory: it needs "
                         "cache_pair_logits and offload_whole, whose banded build makes the cache")
    eff_band_rows = band_rows
    if packed_cache is not None:
        if packed_cache not in PACKED_CACHE_FORMATS:
            raise ValueError(f"packed_cache must be one of {PACKED_CACHE_FORMATS}, got {packed_cache!r}")
        if not cache_pair_logits:
            raise ValueError("packed_cache caches packed pair logits in store mode: it needs cache_pair_logits")
        if cache_dtype != torch.float32:
            raise ValueError("packed_cache cannot be combined with cache_dtype")
        if attention_backend not in ("torch", "triton", "cute"):
            raise ValueError("packed_cache runs on the flash attention backend: pass attention_backend 'triton', "
                             "'cute', or 'torch' for its reference")
        if token_bias_projection != "triton":
            raise ValueError("packed_cache projects pair logits on the fixed-tile product: token_bias_projection "
                             "must be 'triton'")
        if not (cache_pair_cond and cache_static):
            raise ValueError("packed_cache is part of the static build: it needs cache_pair_cond and cache_static")
        if cuda_graph and packed_host_bases:
            raise ValueError("packed_host_bases streams packed logit bases over PCIe per step and refuses cuda_graph=True")
        if cuda_graph and packed_cache in DYNAMIC_3D_FORMATS:
            raise ValueError(f"packed_cache={packed_cache!r} uses dynamic 3D-contact residual tiles per step and "
                             f"refuses cuda_graph=True; use packed_cache='int4' or cuda_graph=False")
        if eff_band_rows is None:
            eff_band_rows = QUERY_BLOCK_ROWS
        if eff_band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {eff_band_rows}")
        pair = embeddings["pair"]
        n = pair_tokens(pair)
        if packed_cache in DYNAMIC_3D_FORMATS and eff_band_rows < n and eff_band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(f"packed_cache={packed_cache!r} needs band_rows to be a multiple of {PACKED_BIAS_TILE} "
                             f"(or >= N={n}), got {eff_band_rows}")
    bf16 = _bf16_cache(cache_dtype, token_bias_projection)
    p = _head_scope(p)
    on_cuda = batch["pred_dense_atom_mask"].is_cuda
    if release_cache and on_cuda:
        # This release stays inline on purpose, not in runtime/. It is one torch call, and the moment
        # to make it, the start of this phase, is the AF3 sampler's own decision.
        torch.cuda.empty_cache()
    gathers = AtomCrossAtt.from_batch(batch) if gathers is None else gathers
    move_pair = None
    if host_pair:
        move_pair = functools.partial(pair_to_host_grid, embeddings)
    elif offload_pair:
        move_pair = functools.partial(offload_pair_to_host, embeddings)
    # Store mode with the whole-run offload builds its logits cache in bands (diffusion_static's cache_in_bands).
    cache_in_bands = offload_whole and cache_pair_logits
    # Recompute mode's BF16 cache and packed caches also build in one banded pass over the trunk pair.
    banded = cache_in_bands or (bf16 and not cache_pair_logits) or (packed_cache is not None)
    static, pair_cond = None, None
    if cache_pair_cond and cache_static:
        # diffusion_static builds the pair conditioning itself and drops it once used, so no reference
        # here keeps it alive while the logits or the normalized conditioning are built.
        # With offload_pair or host_pair the trunk pair leaves the GPU right after its last read, before the
        # atom statics and the logits are built, so it is not part of the static build's peak. The banded cache
        # build reads the pair once for the atom parts and once for the cache, so the pair leaves before it.
        if banded and move_pair is not None:
            move_pair()
        static = diffusion_static(p, batch, embeddings, use_conditioning=use_conditioning, gathers=gathers,
                                  cache_pair_logits=cache_pair_logits, keep_pair_cond=False, band_rows=eff_band_rows,
                                  after_pair_cond=None if banded else move_pair,
                                  token_bias_projection=token_bias_projection, attention_backend=attention_backend,
                                  gather_in_bands=offload_whole, cache_in_bands=cache_in_bands,
                                  prefetch_depth=prefetch_depth, cache_dtype=cache_dtype, host_logits=host_logits,
                                  packed_cache=packed_cache, packed_tier_int4_frac=packed_tier_int4_frac,
                                  packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
                                  packed_tier_scores=packed_tier_scores,
                                  packed_host_bases=packed_host_bases)
    elif cache_pair_cond:
        pair_cond = pair_conditioning(p, batch, embeddings["pair"], use_conditioning=use_conditioning,
                                      band_rows=band_rows, prefetch_depth=prefetch_depth)
    if move_pair is not None:
        move_pair()

    # Store mode reads its cache in every call, so only recompute mode projects query bands.
    query_band_rows = band_rows if offload_whole and not cache_pair_logits else None

    stack = None if static is None else static.token_logits_host
    packed = None if static is None else static.token_logits_packed
    session = None
    try:
        if packed is not None:
            session = PackedLogitSession(
                packed, r_cut=packed_r_cut, sigma_cut=packed_sigma_cut, res_keep_frac=packed_res_keep_frac,
            )
            seq_mask = batch["seq_mask"]
            atom_mask = batch["pred_dense_atom_mask"]
            call_index = [0]

            def denoising_step(positions_noisy, noise_level):
                if packed.fmt == "int4" and not packed.bases_on_host:
                    # Fixed GPU packed bases and zero host synchronization -> compatible with CUDA graphs.
                    return diffusion_head(
                        p, positions_noisy, noise_level, batch, embeddings, use_conditioning=use_conditioning,
                        pair_cond=pair_cond, gathers=gathers, static=static, attention_backend=attention_backend,
                        token_bias_projection=token_bias_projection, query_band_rows=query_band_rows,
                        packed_logit_blocks=session.blocks_for_step(noise_level),
                    )
                slot = 0 if positions_noisy.ndim == 4 else (call_index[0] % max(1, num_samples))
                call_index[0] += 1
                denoised = diffusion_head(
                    p, positions_noisy, noise_level, batch, embeddings, use_conditioning=use_conditioning,
                    pair_cond=pair_cond, gathers=gathers, static=static, attention_backend=attention_backend,
                    token_bias_projection=token_bias_projection, query_band_rows=query_band_rows,
                    packed_logit_blocks=session.blocks_for_step(noise_level, slot=slot),
                )
                centroids, tok_valid = _token_centroids_3d(denoised, atom_mask, seq_mask)
                session.update_centroids(centroids, tok_valid, slot=slot)
                return denoised
        else:
            def denoising_step(positions_noisy, noise_level):
                return diffusion_head(p, positions_noisy, noise_level, batch, embeddings,
                                      use_conditioning=use_conditioning, pair_cond=pair_cond, gathers=gathers,
                                      static=static, attention_backend=attention_backend,
                                      token_bias_projection=token_bias_projection, query_band_rows=query_band_rows)

        if cuda_graph:
            shape = tuple(batch["pred_dense_atom_mask"].shape) + (3,)
            if sample_kwargs.get("batch_samples"):
                shape = (num_samples, *shape)
            denoising_step = graphed_denoiser(denoising_step, shape, batch["pred_dense_atom_mask"].device,
                                              release_cache=release_cache)
        return sample(denoising_step, batch["pred_dense_atom_mask"], num_steps=num_steps, num_samples=num_samples,
                      draws=draws, generator=generator, **sample_kwargs)
    finally:
        if session is not None:
            if packed_telemetry_out is not None:
                packed_telemetry_out.update(session.telemetry())
            session.close()
        if packed is not None:
            packed.close()
        if stack is not None:
            stack.close()  # it waits for the last call, also a graph's replay, before it unlocks the pages
