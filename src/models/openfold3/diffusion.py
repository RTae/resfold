"""The OpenFold3 diffusion module and its sampler (upstream OpenFold3, Apache 2.0; AF3 Algorithms 18-21).

Native files, all under ``benchmarks-models/openfold3/openfold3/core/model/``: ``structure/diffusion_module.py`` (the schedule, the module
and the sampler), ``layers/diffusion_conditioning.py`` and ``structure/augmentation.py``.

``DiffusionCache`` builds once per sampling run every part that no noise level changes: the conditioned pair, the
trunk single's projection, the atom features of the encoder and the token transformer's pair input. Each denoiser
call then rebuilds only what depends on the positions or the noise level. Two modes keep the token transformer's
pair input:

* ``"store"`` keeps the 24 per-block pair biases ``[16, N, N]``;
* ``"recompute"`` keeps the conditioned pair, normalized once when the checkpoint shares one pair LayerNorm (v0.5.0),
  and projects each block's bias on each call, one block at a time.

Both modes run the same operations on the same bands of rows, so they give the same bits. Every matrix product over
the pair grid runs in bands of ``band_rows`` rows (``bands``).
"""

from __future__ import annotations

import torch

from src.models.openfold3.atom_attention import (
    AtomFeatures,
    _linear,
    atom_decoder,
    atom_encoder,
    atom_features,
    diffusion_transformer,
    layer_norm,
    swiglu,
    token_pair_bias_blocks,
    token_pair_biases,
)
from src.models.openfold3.bands import banded
from src.models.openfold3.config import OpenFold3Config
from src.models.openfold3.offload import PairRows
from src.models.openfold3.trunk import Draws, relative_encoding
from src.models.openfold3.weights import OpenFold3Params, ParamScope
from src.runtime.modes import check_mode

__all__ = ["DiffusionCache", "centre_random_augmentation", "denoise", "noise_schedule", "quat_to_rot", "sample"]


def noise_schedule(steps: int, config: OpenFold3Config = OpenFold3Config(), *, dtype=torch.float32, device=None):
    """``create_noise_schedule`` (``structure/diffusion_module.py:52-89``): ``steps + 1`` noise levels."""
    t = torch.arange(0, 1 + steps, dtype=dtype, device=device) / steps
    p = config.p
    return config.sigma_data * (config.s_max ** (1 / p) + t * (config.s_min ** (1 / p) - config.s_max ** (1 / p))) ** p


def _transition(p: ParamScope, x, mask):
    """``SwiGLUTransition`` (``layers/transition.py:232-278``): the update, times ``mask``."""
    h = layer_norm(x, p, "layer_norm")
    return _linear(swiglu(h, p.packed("glu")), p, "linear_out") * mask[..., None]


def conditioned_pair_rows(params: OpenFold3Params, batch: dict, z_rows: PairRows):
    """The rows of the conditioned pair ``zij`` (``layers/diffusion_conditioning.py:133-258``): a function of a slice
    of rows, each row computed on its own from the same rows of the trunk pair, which ``z_rows`` reads."""
    c = params.scope("diffusion_module.diffusion_conditioning")
    dtype = z_rows.dtype
    token_mask = batch["token_mask"].to(dtype)
    pair_mask = token_mask[:, None] * token_mask[None, :]

    def rows_of(rows: slice):
        zij = torch.cat([z_rows(rows), relative_encoding(batch, rows=rows).to(dtype)], dim=-1)
        zij = _linear(layer_norm(zij, c, "layer_norm_z"), c, "linear_z")
        for k in range(c.count("transition_z")):
            zij = zij + _transition(c.child(f"transition_z.{k}"), zij, pair_mask[rows])
        return zij

    return rows_of


class DiffusionCache:
    """The parts of the denoiser that a sampling run shares (``layers/diffusion_conditioning.py:133-258`` and
    ``structure/diffusion_module.py:191-215``). ``mode`` is ``"store"`` or ``"recompute"`` (module docstring). The
    products over the pair grid run in bands of ``band_rows`` rows.

    ``z_trunk`` is the trunk pair on the device, or in host memory (a ``HostGrid``, the offload's ``confidence``
    phase), which the cache reads in bands. With ``in_bands`` (the offload's ``diffusion`` phase) one pass over the
    trunk pair's bands gives the atom encoder each band's share. In store mode a second pass projects each band into
    the token biases, so the cache never holds the whole conditioned pair. Recompute mode still keeps the whole
    conditioned pair as the token transformer's pair input, ``[N, N, 128]`` float32, 512 bytes per token pair. Each
    band runs the operations of the build without ``in_bands`` on the same rows, so the cache gets the same bits.
    """

    def __init__(self, params: OpenFold3Params, batch: dict, s_input, s_trunk, z_trunk, *, mode: str = "store",
                 config: OpenFold3Config = OpenFold3Config(), band_rows: int | None = None, in_bands: bool = False):
        check_mode(mode)
        self.params, self.batch, self.mode, self.config = params, batch, mode, config
        self.band_rows, self.device = band_rows, s_trunk.device
        p = params.scope("diffusion_module")
        c = p.child("diffusion_conditioning")
        t = p.child("diffusion_transformer")
        n = s_trunk.shape[0]
        si = torch.cat([s_trunk, s_input], dim=-1)
        self.si_base = _linear(layer_norm(si, c, "layer_norm_s"), c, "linear_s")
        self.token_mask = batch["token_mask"].to(s_trunk.dtype)
        self.s_trunk = s_trunk
        self.shared_norm = t.has("layer_norm_z.weight")
        self.biases = self.pair = None

        def zij_pass():
            return PairRows(z_trunk, band_rows, self.device)

        def atoms(zij):
            return atom_features(p.child("atom_attn_enc"), batch, s_trunk=s_trunk, z_trunk=zij,
                                 n_query=config.n_query, n_key=config.n_key, band_rows=band_rows)

        if in_bands:
            with zij_pass() as z_rows:
                self.atoms: AtomFeatures = atoms(conditioned_pair_rows(params, batch, z_rows))
            with zij_pass() as z_rows:
                zij_rows = conditioned_pair_rows(params, batch, z_rows)
                if mode == "store":
                    self.biases = token_pair_biases(t, zij_rows, n, band_rows)
                else:
                    self.pair = banded(lambda rows: self._normed(zij_rows(rows), t), n, band_rows)
            return
        with zij_pass() as z_rows:
            zij = banded(conditioned_pair_rows(params, batch, z_rows), n, band_rows)
        self.atoms = atoms(zij)
        if mode == "store":
            self.biases = token_pair_biases(t, lambda rows: zij[rows], n, band_rows)
        else:
            self.pair = banded(lambda rows: self._normed(zij[rows], t), n, band_rows) if self.shared_norm else zij

    def _normed(self, zij, t: ParamScope):
        """Recompute mode's pair rows: normalized by the shared pair LayerNorm, when the checkpoint has one."""
        return layer_norm(zij, t, "layer_norm_z") if self.shared_norm else zij

    def token_biases(self):
        """The pair bias ``[H, N, N]`` of each token transformer block, in block order: the stored list, or in
        recompute mode a generator that projects each block's bias when the block reads it."""
        if self.biases is not None:
            return self.biases
        return token_pair_bias_blocks(self.params.scope("diffusion_module.diffusion_transformer"), self.pair,
                                      self.band_rows)

    def single(self, t):
        """The conditioned single ``[..., N, c_s]`` at the noise level ``t`` (a scalar or one per sample)."""
        c = self.params.scope("diffusion_module.diffusion_conditioning")
        t = torch.as_tensor(t, dtype=self.si_base.dtype, device=self.si_base.device)
        n = 0.25 * torch.log(t / self.config.sigma_data)
        n = torch.cos(2 * torch.pi * (n[..., None] * c.get("fourier_emb.w") + c.get("fourier_emb.b")))
        si = self.si_base + _linear(layer_norm(n, c, "layer_norm_n"), c, "linear_n")[..., None, :]
        for k in range(c.count("transition_s")):
            si = si + _transition(c.child(f"transition_s.{k}"), si, self.token_mask)
        return si


def denoise(cache: DiffusionCache, xl_noisy, t):
    """``DiffusionModule.forward`` (``structure/diffusion_module.py:135-253``) on ``xl_noisy`` ``[S, n_atom, 3]`` at
    the noise level ``t``: the denoised positions."""
    p = cache.params.scope("diffusion_module")
    batch, sigma = cache.batch, cache.config.sigma_data
    atom_mask = batch["atom_mask"].to(xl_noisy.dtype)
    t = torch.as_tensor(t, dtype=xl_noisy.dtype, device=xl_noisy.device)
    tt = t[..., None, None] if t.ndim else t
    si = cache.single(t)
    xl_noisy = xl_noisy * atom_mask[..., None]
    rl = xl_noisy / torch.sqrt(tt ** 2 + sigma ** 2)
    ai, ql, _ = atom_encoder(p.child("atom_attn_enc"), batch, cache.atoms, rl=rl)
    ai = ai + _linear(layer_norm(si, p, "layer_norm_s"), p, "linear_s")
    ai = diffusion_transformer(p.child("diffusion_transformer"), ai, si, None, cache.token_mask,
                               biases=cache.token_biases())
    ai = layer_norm(ai, p, "layer_norm_a")
    r_update = atom_decoder(p.child("atom_attn_dec"), batch, ai, ql, cache.atoms)
    out = sigma ** 2 / (sigma ** 2 + tt ** 2) * xl_noisy + sigma * tt / torch.sqrt(sigma ** 2 + tt ** 2) * r_update
    return out * atom_mask[..., None]


def quat_to_rot(q):
    """``quat_to_rot`` (``benchmarks-models/openfold3/openfold3/core/utils/rigid_utils.py:158-177``) of unit quaternions ``[..., 4]``."""
    a, b, c, d = q.unbind(-1)
    rows = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def centre_random_augmentation(xl, atom_mask, draws: Draws):
    """``centre_random_augmentation`` (``structure/augmentation.py:33-76``): centre, rotate, translate.

    Draws the quaternions, then the translations, with native's batch axis of 1 in front.
    """
    samples = xl.shape[:-2]
    q = draws.randn((1, *samples, 4), device=xl.device)[0].to(xl.dtype)
    rots = quat_to_rot(q / torch.linalg.norm(q, dim=-1, keepdim=True))
    trans = draws.randn((1, *samples, 3), device=xl.device)[0].to(xl.dtype)
    mask = atom_mask[..., None].to(xl.dtype)
    mean = (xl * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True).clamp(min=1)
    return ((xl - mean) @ rots.transpose(-1, -2) + trans[..., None, :]) * mask


def sample(cache: DiffusionCache, *, num_samples: int | None = None, steps: int | None = None,
           draws: Draws | None = None, on_step=None):
    """``SampleDiffusion`` (``structure/diffusion_module.py:256-482``) without pocket sampling: ``[S, n_atom, 3]``.

    The draws follow native's order: the initial positions, then per step the quaternions, the translations and
    the noise, each with native's batch axis of 1 in front.
    """
    config = cache.config
    num_samples = config.num_samples if num_samples is None else num_samples
    steps = config.diffusion_steps if steps is None else steps
    draws = draws or Draws()
    batch = cache.batch
    atom_mask = batch["atom_mask"].float()
    device = cache.device
    schedule = noise_schedule(steps, config, device=device)
    n_atom = atom_mask.shape[-1]
    xl = schedule[0] * draws.randn((1, num_samples, n_atom, 3), device=device)[0]
    for tau, c_tau in enumerate(schedule[1:]):
        xl = centre_random_augmentation(xl, atom_mask, draws)
        gamma = config.gamma_0 if c_tau > config.gamma_min else 0
        t = schedule[tau] * (gamma + 1)
        noise = config.noise_scale * torch.sqrt(t ** 2 - schedule[tau] ** 2) * draws.randn(
            (1, *xl.shape), device=device)[0]
        xl_noisy = xl + noise
        xl_denoised = denoise(cache, xl_noisy, t)
        delta = (xl_noisy - xl_denoised) / t
        xl = xl_noisy + config.step_scale * (c_tau - t) * delta
        if on_step is not None:
            on_step(tau, xl)
    return xl

