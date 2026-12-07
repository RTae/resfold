"""The diffusion module and the sampler of Boltz-2.

Ports, at Boltz v2.2.1 (cb04aec, MIT):

- ``benchmarks-models/boltz2/src/boltz/model/modules/diffusion_conditioning.py``: the conditioning that a sampling run builds once;
- ``benchmarks-models/boltz2/src/boltz/model/modules/encodersv2.py:17-33,123-217``: the Fourier embedding and the single and pair
  conditioners;
- ``benchmarks-models/boltz2/src/boltz/model/modules/diffusionv2.py:38-530``: ``DiffusionModule``, the preconditioning, the noise
  schedule and ``AtomDiffusion.sample`` at ``boltz predict``'s settings;
- ``benchmarks-models/boltz2/src/boltz/model/modules/utils.py:46-53,225-303``: the random rotation and translation;
- ``benchmarks-models/boltz2/src/boltz/model/loss/diffusionv2.py:9-84``: ``weighted_rigid_align``.

The sampler follows native at its defaults: no FK steering and no physical guidance. ``contact_guidance_update``
is on natively, and its potentials return zero updates for an input without contact, pocket or forced-template
constraints (``benchmarks-models/boltz2/src/boltz/model/potentials/potentials.py:91-96``). The port refuses such inputs, so the
sampler leaves the potentials out. It aligns the noisy positions to the denoised ones every step
(``alignment_reverse_diff``, ``diffusionv2.py:512-521``). Padded atoms carry noise and updates and enter the centre
of every augmentation, so the sampler keeps every padded slot (``diffusionv2.py:351-357``).

Token-transformer pair logits (``diffusion_conditioning.py:74-81,111-114``). ``bind.token_bias_fold`` folds each
layer's LayerNorm scale into its projection and drops the per-head constant ``b_l W_l``, which the softmax removes.
``"store"`` keeps ``norm(z) @ W'`` for all layers, ``"recompute"`` keeps ``norm(z)`` and projects one layer per
call. Both call :func:`src.ops.attention.project_pair_bias` on the same columns and the same bands of rows, so they
give the same bits.

The conditioning reads the trunk pair one band of ``band_rows`` rows at a time, from a device tensor or from a host
grid (``src/models/boltz2/bands.py``). Each band runs the pairwise conditioning, its two transitions, the atom
encoder's pair projection, the unscaled LayerNorm of the token logits and, in store mode, every layer's logits.
Only one band of the conditioned pair exists at a time.

Inference only, float32, no autograd graph.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import pi, sqrt

import torch
import torch.nn.functional as F  # noqa: N812

from src.kernels.constants import PACKED_BIAS_TILE
from src.models.boltz2 import bands, bind
from src.models.boltz2.atom_attention import (
    AtomWindows,
    _linear,
    _ln,
    atom_attention_decoder,
    atom_attention_encoder,
    atom_encoder,
    diffusion_transformer_layer,
)
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.weights import ParamScope
from src.ops import attention as attention_ops
from src.ops import transition as transition_ops
from src.runtime.host_grid import band_bounds
from src.runtime.legacy.modes import MODES, check_mode
from src.runtime.packed_logits import (
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    DYNAMIC_3D_FORMATS,
    PACKED_LOGIT_FORMATS,
    PackedLogitCache,
    PackedLogitWriter,
)

__all__ = [
    "DiffusionConditioning", "SamplerDraws", "c_noise", "denoise", "diffusion_conditioning", "fourier_embedding",
    "pairwise_conditioning", "pairwise_input_rows", "random_rotations", "sample", "sample_schedule", "score_model",
    "single_conditioning", "token_centroids_3d", "token_transformer", "weighted_rigid_align",
]

CONDITIONING = "diffusion_conditioning"
SCORE_MODEL = "structure_module.score_model"
LOG_EPS = 1e-20  # modules/utils.py:25-26
TOKEN_BIAS_MODES = MODES


def _transitions(p: ParamScope, x, count: int, backend: str):
    """``x = transition(x) + x`` for ``transitions.0 .. count - 1`` (``encodersv2.py:174-175,214-215``), in place
    on a contiguous copy through the shared fused transition."""
    x = x.contiguous().clone()
    for i in range(count):
        transition_ops.transition(x, bind.transition(p.child(f"transitions.{i}")), backend=backend,
                                  fast_variance=False, update_mask=None, band_rows=None)
    return x


# ---- conditioning, built once per sampling run ----


def _encoding_rows(relative_position_encoding):
    """The relative encoding as a function of a slice of rows, ``[R, N, Cz]``. It is such a function already, a
    tensor ``[1, N, N, Cz]``, or a one-item list of that tensor, which this empties: the function then holds the only
    reference, and the encoding is freed with it."""
    if callable(relative_position_encoding):
        return relative_position_encoding
    if isinstance(relative_position_encoding, list):
        relative_position_encoding = relative_position_encoding.pop()
    rel = relative_position_encoding
    return lambda rows: rel[0, rows]


def pairwise_input_rows(p: ParamScope, z_rows, rel_rows):
    """The input of ``PairwiseConditioning`` on rows ``[R, N, Cz]``: ``Linear(LayerNorm(cat(z, rel_pos)))``. The join
    is freed before the ``Linear``."""
    x = torch.cat((z_rows, rel_rows), dim=-1)
    y = _ln(p, "dim_pairwise_init_proj.0", x)
    del x
    z = _linear(p, "dim_pairwise_init_proj.1", y)
    del y
    return z


def pairwise_conditioning(p: ParamScope, z_trunk, relative_position_encoding, *, backend: str = "torch",
                          probe: Callable[[str], None] | None = None, band_rows: int | None = None):
    """``PairwiseConditioning`` (``encodersv2.py:206-217``): ``LayerNorm``-``Linear`` of ``cat(z, rel_pos)``, then two
    transitions, ``[1, N, N, Cz]``, one band of ``band_rows`` rows at a time (``None``: one band). ``probe(stage)``,
    when given, is called after the first band's ``Linear`` (``"pairwise_input"``) and after its transitions
    (``"pairwise_transitions"``).

    ``relative_position_encoding`` is a tensor, a one-item list that the function empties, so a caller that hands
    over its only reference frees the encoding after the last band, or a function of a slice of rows. The operations
    are those of ``Linear(LayerNorm(cat(z, rel_pos)))``, so one band keeps every bit."""
    mark = probe or (lambda stage: None)
    rel = _encoding_rows(relative_position_encoding)
    n = bands.size(z_trunk)
    out = None
    for start, stop, band in bands.rows(z_trunk, band_rows, z_trunk.device):
        z = pairwise_input_rows(p, band.float(), rel(slice(start, stop)))
        del band
        if start == 0:
            mark("pairwise_input")
        z = _transitions(p, z, 2, backend)
        if start == 0:
            mark("pairwise_transitions")
        if stop - start == n:
            return z[None]
        if out is None:
            out = z.new_empty((n, n, z.shape[-1]))
        out[start:stop] = z
    return out[None]


@dataclass(frozen=True, eq=False)
class DiffusionConditioning:
    """What ``DiffusionConditioning.forward`` returns (``diffusion_conditioning.py:83-116``), with the token logits
    folded. ``token_bias`` holds ``[1, N, N, L * H]`` in store mode, ``pair_norm`` the unscaled ``norm(z)``
    ``[1, N, N, Cz]`` in recompute mode. ``band_rows`` is the rows of each band of the logits' product, in both
    modes (``None``: one band)."""

    q: torch.Tensor
    c: torch.Tensor
    windows: AtomWindows
    atom_enc_bias: torch.Tensor
    atom_dec_bias: torch.Tensor
    fold: bind.TokenBiasFold
    mode: str
    backend: str
    token_bias: torch.Tensor | None = None
    pair_norm: torch.Tensor | None = None
    band_rows: int | None = None
    token_logits_packed: PackedLogitCache | None = None

    @property
    def num_heads(self) -> int:
        return self.fold.projection.shape[1] // self.fold.num_layers

    def close(self) -> None:
        if self.token_logits_packed is not None:
            self.token_logits_packed.close()

    def layer_bias(self, layer: int) -> torch.Tensor:
        """The pair logits of token-transformer layer ``layer``, ``[1, N, N, H]``, without the per-head constant."""
        if self.token_logits_packed is not None:
            raise RuntimeError("packed cache biases must be read from a PackedLogitSession")
        cols = slice(layer * self.num_heads, (layer + 1) * self.num_heads)
        if self.mode == "store":
            return self.token_bias[..., cols]
        n = self.pair_norm.shape[1]
        out = torch.empty((1, n, n, self.num_heads), device=self.pair_norm.device, dtype=self.pair_norm.dtype)
        for start, stop in band_bounds(n, self.band_rows or n):
            attention_ops.project_pair_bias(self.pair_norm[0, start:stop], self.fold.projection[:, cols],
                                            backend=self.backend, out=out[0, start:stop])
        return out

    def token_bias_with_constant(self) -> torch.Tensor:
        """Every layer's logits with the per-head constant added back, as native caches them, for parity tests."""
        layers = [self.layer_bias(i) for i in range(self.fold.num_layers)]
        return torch.cat(layers, dim=-1) + self.fold.constant


def _projected(p: ParamScope, x, depth: int):
    """``cat([Linear(LayerNorm_l(x)) for l in range(depth)], -1)`` (``diffusion_conditioning.py:101-109``)."""
    return torch.cat([_linear(p, f"{i}.1", _ln(p, f"{i}.0", x)) for i in range(depth)], dim=-1)


def _center_packed_bias_rows(
    layer_band: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    has_valid: bool = True,
) -> torch.Tensor:
    """Center each row of ``layer_band [H, R, N]`` by its valid midpoint (softmax-invariant, helps INT4 scale)."""
    if layer_band.numel() == 0 or not has_valid:
        return layer_band
    if valid_mask is None:
        hi = layer_band.amax(dim=-1, keepdim=True)
        lo = layer_band.amin(dim=-1, keepdim=True)
    else:
        hi = layer_band.masked_fill(~valid_mask, float("-inf")).amax(dim=-1, keepdim=True)
        lo = layer_band.masked_fill(~valid_mask, float("inf")).amin(dim=-1, keepdim=True)
    center = 0.5 * (hi + lo)
    center = torch.where(center.isfinite(), center, torch.zeros_like(center))
    layer_band.sub_(center)
    return layer_band


@torch.no_grad()
def diffusion_conditioning(params, s_trunk, z_trunk, relative_position_encoding, feats, *, mode: str = "store",
                           backend: str = "torch", config: Boltz2Config = Boltz2Config(),
                           probe: Callable[[str], None] | None = None,
                           band_rows: int | None = None,
                           packed_cache: str | None = None,
                           packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
                           packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
                           packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
                           packed_host_bases: bool = False,
                           ) -> DiffusionConditioning:
    """``DiffusionConditioning.forward`` (``diffusion_conditioning.py:83-116``). ``params`` is the whole parameter
    set. ``z_trunk`` is the trunk pair ``[1, N, N, Cz]`` or a host grid of it, ``relative_position_encoding`` a tensor,
    a one-item list that is emptied, or a function of a slice of rows (:func:`pairwise_conditioning`).

    One loop over the bands of ``band_rows`` rows of the trunk pair builds every pair tensor (``None``: one band).
    Each band runs the pairwise conditioning and its transitions, then the atom encoder's pair projection, which the
    encoder gathers band by band, then the unscaled ``norm(z)``. Recompute mode keeps ``norm(z)``; store mode projects
    it into every layer's logits at once. The outputs are allocated after the first band's transitions.

    ``probe(stage)``, when given, is called at the first band's ``"pairwise_input"`` and ``"pairwise_transitions"``,
    then after the atom encoder (``"atom_encoder"``), and then ``"pair_norm"`` and, in store mode, ``"token_bias"``,
    whose tensors the loop has completed."""
    check_mode(mode)
    mark = probe or (lambda stage: None)
    p = params.scope(CONDITIONING)
    conditioner = p.child("pairwise_conditioner")
    rel = _encoding_rows(relative_position_encoding)
    fold = bind.token_bias_fold(params.scope(""))
    heads = fold.projection.shape[1] // fold.num_layers
    n = bands.size(z_trunk)
    writer: PackedLogitWriter | None = None
    valid_k: torch.Tensor | None = None
    has_valid_k = False
    center_valid_mask: torch.Tensor | None = None
    if packed_cache is not None:
        if packed_cache not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"packed_cache must be one of {PACKED_LOGIT_FORMATS}, got {packed_cache!r}")
        if mode != "store":
            raise ValueError(f"packed_cache={packed_cache!r} stores packed pair logits and requires mode='store', "
                             f"got {mode!r}")
        if backend not in ("torch", "triton", "cute"):
            raise ValueError(f"packed_cache requires backend 'triton', 'cute', or 'torch', got {backend!r}")
        writer_band_rows = band_rows if band_rows is not None else n
        if writer_band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {writer_band_rows}")
        if packed_cache in DYNAMIC_3D_FORMATS and writer_band_rows < n and writer_band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(f"packed_cache={packed_cache!r} needs band_rows to be a multiple of {PACKED_BIAS_TILE} "
                             f"(or >= N={n}), got {writer_band_rows}")
        valid_k = feats["token_pad_mask"][0].to(device=s_trunk.device, dtype=torch.bool)
        has_valid_k = bool(valid_k.any())
        center_valid_mask = None if bool(valid_k.all()) else valid_k.view(1, 1, -1)
        writer = PackedLogitWriter(
            fold.num_layers, heads, n, packed_cache, s_trunk.device,
            band_rows=writer_band_rows, host_bases=packed_host_bases,
            tier_int4_frac=packed_tier_int4_frac,
            tier_u2_3d_frac=packed_tier_u2_3d_frac, tier_scores=packed_tier_scores,
        )
    source = bands.rows(z_trunk, band_rows, s_trunk.device)
    built = {}

    def conditioned_rows(rows):
        """The rows of the conditioned pair for the atom encoder's gather, which calls it once per band in order."""
        start, stop, band = next(source)
        if (start, stop) != (rows.start, rows.stop):
            raise RuntimeError(f"the gather asks rows {rows.start}:{rows.stop}, the trunk pair's band is {start}:{stop}")
        z = pairwise_input_rows(conditioner, band.float(), rel(rows))
        del band
        if start == 0:
            mark("pairwise_input")
        z = _transitions(conditioner, z, 2, backend)
        if start == 0:
            mark("pairwise_transitions")
        norm = F.layer_norm(z, z.shape[-1:]).float().contiguous()
        if writer is not None:
            for layer in range(fold.num_layers):
                cols = slice(layer * heads, (layer + 1) * heads)
                layer_band = attention_ops.project_pair_bias(norm, fold.projection[:, cols], backend=backend)
                _center_packed_bias_rows(layer_band, center_valid_mask, has_valid=has_valid_k)
                writer.write_band(layer, start, layer_band, valid_k=valid_k, backend=backend)
                del layer_band
            return z
        if mode == "recompute":
            if "pair_norm" not in built:
                built["pair_norm"] = norm.new_empty((1, n, n, norm.shape[-1]))
            built["pair_norm"][0, rows] = norm
            return z
        if "token_bias" not in built:
            built["token_bias"] = norm.new_empty((1, n, n, fold.projection.shape[1]))
        for layer in range(fold.num_layers):
            cols = slice(layer * heads, (layer + 1) * heads)
            attention_ops.project_pair_bias(norm, fold.projection[:, cols], backend=backend,
                                            out=built["token_bias"][0, rows, :, cols])
        return z

    try:
        try:
            enc = atom_encoder(p.child("atom_encoder"), feats, s_trunk=s_trunk, z_rows=conditioned_rows,
                               structure_prediction=True, queries=config.atoms_per_window_queries,
                               keys=config.atoms_per_window_keys, band_rows=band_rows)
        finally:
            source.close()
        atom_enc_bias = _projected(p.child("atom_enc_proj_z"), enc.p, config.atom_encoder_depth)
        atom_dec_bias = _projected(p.child("atom_dec_proj_z"), enc.p, config.atom_decoder_depth)
        if writer is not None:
            built["token_logits_packed"] = writer.finish()
            writer = None
    except BaseException:
        if writer is not None:
            writer.close()
        raise
    mark("atom_encoder")
    mark("pair_norm")
    if mode == "store":
        mark("token_bias")
    return DiffusionConditioning(enc.q, enc.c, enc.windows, atom_enc_bias, atom_dec_bias, fold, mode, backend,
                                 band_rows=band_rows, **built)


# ---- the denoiser ----


def fourier_embedding(p: ParamScope, times):
    """``FourierEmbedding`` with the checkpoint's weights (``encodersv2.py:17-33``)."""
    return torch.cos(2 * pi * _linear(p, "proj", times[:, None], bias=True))


def single_conditioning(p: ParamScope, times, s_trunk, s_inputs, *, backend: str = "torch"):
    """``SingleConditioning.forward`` (``encodersv2.py:157-177``). Returns ``(s, normed_fourier)``."""
    s = torch.cat((s_trunk, s_inputs), dim=-1)
    s = _linear(p, "single_embed", _ln(p, "norm_single", s), bias=True)
    normed_fourier = _ln(p, "norm_fourier", fourier_embedding(p.child("fourier_embed"), times))
    s = _linear(p, "fourier_to_single", normed_fourier)[:, None, :] + s
    return _transitions(p, s, 2, backend), normed_fourier


def token_transformer(p: ParamScope, a, s, cond: DiffusionConditioning, mask, *, multiplicity: int,
                      packed_logit_blocks=None):
    """``DiffusionTransformer`` over tokens (``transformersv2.py:97-137``) with the cached pair logits."""
    blocks = None if packed_logit_blocks is None else iter(packed_logit_blocks)
    try:
        for layer in range(cond.fold.num_layers):
            bias = next(blocks) if blocks is not None else cond.layer_bias(layer)
            a = diffusion_transformer_layer(p.child(f"layers.{layer}"), a, s, bias, mask,
                                            num_heads=cond.num_heads, multiplicity=multiplicity,
                                            attention_backend=cond.backend)
    finally:
        close = getattr(blocks, "close", None)
        if callable(close):
            close()
    return a


@torch.no_grad()
def score_model(params, s_inputs, s_trunk, r_noisy, times, feats, cond: DiffusionConditioning, *,
                multiplicity: int, config: Boltz2Config = Boltz2Config(), packed_logit_blocks=None):
    """``DiffusionModule.forward`` (``diffusionv2.py:115-176``). Returns the position update ``[M, A, 3]``."""
    p = params.scope(SCORE_MODEL)
    s, _ = single_conditioning(p.child("single_conditioner"), times, s_trunk.repeat_interleave(multiplicity, 0),
                               s_inputs.repeat_interleave(multiplicity, 0), backend=cond.backend)
    a, q_skip, c_skip = atom_attention_encoder(p.child("atom_attention_encoder"), feats, cond.q.float(),
                                               cond.c.float(), cond.atom_enc_bias.float(), cond.windows, r=r_noisy,
                                               multiplicity=multiplicity, depth=config.atom_encoder_depth,
                                               num_heads=config.atom_heads)
    a = a + _linear(p, "s_to_a_linear.1", _ln(p, "s_to_a_linear.0", s))
    mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0).float()
    a = token_transformer(p.child("token_transformer"), a, s, cond, mask, multiplicity=multiplicity,
                          packed_logit_blocks=packed_logit_blocks)
    a = _ln(p, "a_norm", a)
    return atom_attention_decoder(p.child("atom_attention_decoder"), a, q_skip, c_skip, cond.atom_dec_bias.float(),
                                  feats, cond.windows, multiplicity=multiplicity, depth=config.atom_decoder_depth,
                                  num_heads=config.atom_heads)


def c_noise(sigma, sigma_data: float = 16.0):
    """``log(sigma / sigma_data) / 4`` with native's clamp (``diffusionv2.py:248-249``, ``modules/utils.py:25-26``)."""
    return torch.log((sigma / sigma_data).clamp(min=LOG_EPS)) * 0.25


def token_centroids_3d(atom_positions: torch.Tensor, feats) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked per-token 3D atom centroids for ``[M, A, 3]`` (or ``[A, 3]``) denoised Boltz-2 coordinates."""
    dev = atom_positions.device
    am = feats["atom_pad_mask"][0].to(device=dev, dtype=torch.float32)
    pos_f = atom_positions.float()
    if pos_f.ndim not in (2, 3):
        raise ValueError(f"atom_positions must be 2D or 3D, got {tuple(atom_positions.shape)}")
    if "atom_to_token_idx" in feats:
        idx_raw = feats["atom_to_token_idx"][0].to(device=dev, dtype=torch.long)
        valid = (idx_raw >= 0) & (am > 0)
        num_tokens = int(feats["token_pad_mask"].shape[1])
        idx = idx_raw[valid]
        counts = torch.zeros(num_tokens, device=dev, dtype=torch.float32)
        counts.index_add_(0, idx, torch.ones(idx.shape[0], device=dev, dtype=torch.float32))
        cent_shape = (num_tokens, 3) if pos_f.ndim == 2 else (pos_f.shape[0], num_tokens, 3)
        centroids = torch.zeros(cent_shape, device=dev, dtype=torch.float32)
        if pos_f.ndim == 2:
            centroids.index_add_(0, idx, pos_f[valid])
        else:
            centroids.index_add_(1, idx, pos_f[:, valid])
    else:
        a2t = feats["atom_to_token"][0]
        num_atoms, num_tokens = a2t.shape
        counts = torch.zeros(num_tokens, device=dev, dtype=torch.float32)
        cent_shape = (num_tokens, 3) if pos_f.ndim == 2 else (pos_f.shape[0], num_tokens, 3)
        centroids = torch.zeros(cent_shape, device=dev, dtype=torch.float32)
        chunk = 2048
        for a0 in range(0, num_atoms, chunk):
            a1 = min(a0 + chunk, num_atoms)
            w_a = a2t[a0:a1].to(device=dev, dtype=torch.float32) * am[a0:a1, None]
            counts.add_(w_a.sum(dim=0))
            if pos_f.ndim == 2:
                centroids.add_(torch.matmul(w_a.t(), pos_f[a0:a1]))
            else:
                centroids.add_(torch.einsum("an,mad->mnd", w_a, pos_f[:, a0:a1]))
    tok_valid = feats["token_pad_mask"][0].to(device=dev, dtype=torch.bool) & (counts > 0.0)
    denom = counts.clamp_min(1.0)
    if pos_f.ndim == 2:
        centroids = centroids / denom[:, None]
    else:
        centroids = centroids / denom[None, :, None]
    return centroids, tok_valid


@torch.no_grad()
def denoise(params, noised, sigma: float, s_inputs, s_trunk, feats, cond: DiffusionConditioning, *,
            config: Boltz2Config = Boltz2Config(), packed_logit_blocks=None):
    """``preconditioned_network_forward`` (``diffusionv2.py:251-274``) for one float noise level, every sample
    in one call. No atom mask on the input or the output."""
    sd = config.sigma_data
    sigma = torch.full((noised.shape[0],), sigma, device=noised.device)
    padded = sigma[:, None, None]
    r_update = score_model(params, s_inputs, s_trunk, 1 / torch.sqrt(padded**2 + sd**2) * noised,
                           c_noise(sigma, sd), feats, cond, multiplicity=noised.shape[0], config=config,
                           packed_logit_blocks=packed_logit_blocks)
    return (sd**2) / (padded**2 + sd**2) * noised + padded * sd / torch.sqrt(sd**2 + padded**2) * r_update


# ---- the sampler ----


def sample_schedule(num_steps: int, config: Boltz2Config = Boltz2Config(), device=None):
    """``sample_schedule`` (``diffusionv2.py:276-293``): ``num_steps`` levels from ``i / (n - 1)``, then a 0."""
    if num_steps < 2:
        raise ValueError("Boltz-2 requires at least two diffusion steps")
    inv_rho = 1 / config.rho
    steps = torch.arange(num_steps, device=device, dtype=torch.float32)
    sigmas = (config.sigma_max**inv_rho
              + steps / (num_steps - 1) * (config.sigma_min**inv_rho - config.sigma_max**inv_rho)) ** config.rho
    return F.pad(sigmas * config.sigma_data, (0, 1), value=0.0)


def _copysign(a, b):
    """``_copysign`` of ``modules/utils.py:218-229``."""
    return torch.where((a < 0) != (b < 0), -a, a)


def random_rotations(draws):
    """Rotation matrices ``[M, 3, 3]`` from ``[M, 4]`` normal draws: ``random_quaternions`` and
    ``quaternion_to_matrix`` (``modules/utils.py:231-303``). Positions rotate as ``x @ R``."""
    o = draws / _copysign(torch.sqrt((draws * draws).sum(1)), draws[:, 0])[:, None]
    r, i, j, k = torch.unbind(o, -1)
    two_s = 2.0 / (o * o).sum(-1)
    matrix = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return matrix.reshape(o.shape[:-1] + (3, 3))


def weighted_rigid_align(true_coords, pred_coords, weights, mask):
    """``weighted_rigid_align`` (``loss/diffusionv2.py:9-84``): ``true_coords`` moved onto ``pred_coords``."""
    *batch_size, _, dim = torch.broadcast_shapes(true_coords.shape, pred_coords.shape)
    weights = (mask * weights).unsqueeze(-1)
    true_centroid = (true_coords * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
    pred_centroid = (pred_coords * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
    true_centered = true_coords - true_centroid
    pred_centered = pred_coords - pred_centroid
    cov = torch.einsum("...ni,...nj->...ij", weights * pred_centered, true_centered)
    original_dtype = cov.dtype
    cov32 = cov.to(dtype=torch.float32)
    u, _, v = torch.linalg.svd(cov32, driver="gesvd" if cov32.is_cuda else None)
    v = v.mH
    rot = torch.einsum("...ij,...kj->...ik", u, v).to(dtype=torch.float32)
    flip = torch.eye(dim, dtype=cov32.dtype, device=cov.device)[None].repeat(*batch_size, 1, 1)
    flip[..., -1, -1] = torch.det(rot)
    rot = torch.einsum("...ij,...jk,...lk->...il", u, flip, v).to(dtype=original_dtype)
    return torch.einsum("...ni,...ji->...nj", true_centered, rot) + pred_centroid


class SamplerDraws:
    """The normal draws of one sampling run, in native's call order: the start positions ``[M, A, 3]``, then per
    step the quaternions ``[M, 4]``, the translation ``[M, 1, 3]`` and the noise ``[M, A, 3]``
    (``diffusionv2.py:344-345,351-353,376-377``). ``recorded`` replays a native dump. Without it, ``generator``
    draws them on its own device (allowing a CPU generator to drive a GPU run) and moves them to ``device``."""

    def __init__(self, recorded: Sequence[torch.Tensor] | None = None, generator: torch.Generator | None = None):
        self.recorded = None if recorded is None else list(recorded)
        self.generator = generator
        self.taken = 0

    def randn(self, shape, device) -> torch.Tensor:
        if self.recorded is None:
            source = self.generator.device if self.generator is not None else device
            out = torch.randn(shape, generator=self.generator, device=source).to(device)
        else:
            if self.taken >= len(self.recorded):
                raise IndexError(f"only {len(self.recorded)} recorded draws")
            out = self.recorded[self.taken].to(device)
            if tuple(out.shape) != tuple(shape):
                raise ValueError(f"draw {self.taken} has shape {tuple(out.shape)}, the sampler asks {tuple(shape)}")
        self.taken += 1
        return out

    def check_used(self) -> None:
        if self.recorded is not None and self.taken != len(self.recorded):
            raise ValueError(f"the sampler took {self.taken} of {len(self.recorded)} recorded draws")


@torch.no_grad()
def sample(denoiser: Callable, atom_mask, *, num_steps: int, multiplicity: int, draws: SamplerDraws,
           config: Boltz2Config = Boltz2Config()):
    """``AtomDiffusion.sample`` (``diffusionv2.py:295-530``) at the CLI defaults, every sample in one denoiser call.

    ``denoiser(noised, t_hat)`` returns the denoised positions ``[M, A, 3]``. ``atom_mask`` is ``[1, A]``.
    Returns the positions of every padded slot ``[M, A, 3]``."""
    atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
    shape = (*atom_mask.shape, 3)
    device = atom_mask.device
    sigmas = sample_schedule(num_steps, config, device=device)
    gammas = torch.where(sigmas > config.gamma_min, config.gamma_0, 0.0)
    coords = sigmas[0] * draws.randn(shape, device)
    for sigma_tm, sigma_t, gamma in zip(sigmas[:-1], sigmas[1:], gammas[1:]):
        rotation = random_rotations(draws.randn((multiplicity, 4), device))
        translation = draws.randn((multiplicity, 1, 3), device) * 1.0
        coords = coords - coords.mean(dim=-2, keepdims=True)
        coords = torch.einsum("bmd,bds->bms", coords, rotation) + translation
        sigma_tm, sigma_t, gamma = sigma_tm.item(), sigma_t.item(), gamma.item()
        t_hat = sigma_tm * (1 + gamma)
        noise_var = config.noise_scale**2 * (t_hat**2 - sigma_tm**2)
        noisy = coords + sqrt(noise_var) * draws.randn(shape, device)
        denoised = denoiser(noisy, t_hat)
        noisy = weighted_rigid_align(noisy.float(), denoised.float(), atom_mask.float(), atom_mask.float())
        noisy = noisy.to(denoised)
        coords = noisy + config.step_scale * (sigma_t - t_hat) * ((noisy - denoised) / t_hat)
    draws.check_used()
    return coords
