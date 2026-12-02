"""Native OpenFold3 reference outputs for the ops group (upstream OpenFold3, Apache 2.0).

Each case calls one native module of the first trunk blocks with the selected release's weights, on the CPU in
float32, as its parent block calls it in that release, on synthetic inputs. Every case runs twice: ``_pad`` with a pair mask of five padded tokens,
which is symmetric as the trunk's is (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:221-222), and ``_asym``
with holes in one triangle of the real tokens as well, so that a swapped or transposed mask convention shows. The MSA
mask has gaps inside the real tokens. Each file also holds the module's own weights (``w/<name>``), so the tests of
this group need no checkpoint (``_common.py`` holds the paths)::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/ops.py \
        [--release 0.4.3|0.5.0] [case ...]

Array names: ``in/<argument>``, ``out`` or ``out/<index>``, ``w/<parameter>``. The meta names the module and its
checkpoint prefix, ``model.<module>.``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.parity.openfold3 import _common  # noqa: E402

GROUP = "ops"
TOKENS, PADDED, ROWS = 37, 5, 8
PAIR = "pairformer_stack.blocks.0.pair_stack"
PAIRFORMER = "pairformer_stack.blocks.0"
MSA = "msa_module.blocks.0"
TEMPLATE = "template_embedder.template_pair_stack.blocks.0"
OFF = {"use_deepspeed_evo_attention": False, "use_cueq_triangle_kernels": False,
       "use_triton_triangle_kernels": False, "use_lma": False}
TRIMUL = {"inplace_safe": False, "_add_with_inplace": False, "use_cueq_triangle_kernels": False,
          "use_triton_triangle_kernels": False}
BLOCK = {"chunk_size": None, **OFF, "inplace_safe": False, "_mask_trans": True}


def masks(seed: int, asymmetric: bool) -> dict[str, Any]:
    """Token, pair and MSA masks with a batch axis of 1, as float32.

    The last PADDED tokens are padding. With ``asymmetric``, about 15% of the real pairs above the diagonal are also
    masked, so the pair mask differs from its transpose. The first MSA row is complete on the real tokens.
    """
    import torch

    generator = torch.Generator().manual_seed(seed)
    token = torch.ones(TOKENS)
    token[-PADDED:] = 0
    pair = token[:, None] * token[None, :]
    if asymmetric:
        holes = (torch.rand(TOKENS, TOKENS, generator=generator) < 0.15).triu(1)
        pair = pair * (~holes)
    msa = token[None, :] * (torch.rand(ROWS, TOKENS, generator=generator) > 0.2)
    msa[0] = token
    return {"token": token[None], "pair": pair[None], "msa": msa[None]}


def activations(seed: int, widths: dict[str, int]) -> dict[str, Any]:
    import torch

    generator = torch.Generator().manual_seed(seed)

    def normal(*shape: int) -> Any:
        return torch.randn(1, *shape, generator=generator)
    return {"z": normal(TOKENS, TOKENS, widths["z"]), "s": normal(TOKENS, widths["s"]),
            "m": normal(ROWS, TOKENS, widths["m"]), "t": normal(1, TOKENS, TOKENS, widths["t"])}


def calls(x: dict[str, Any], mask: dict[str, Any], last_msa: str,
          release: _common.Release | None = None) -> dict[str, tuple[str, dict[str, Any]]]:
    """Each case: the module and the keywords that its parent block passes it in ``release``, the selected one by
    default.

    The parents in 0.5.0: benchmarks-models/openfold3/openfold3/core/model/latent/base_blocks.py:309-488,
    benchmarks-models/openfold3/openfold3/core/model/latent/msa_module.py:149-284, benchmarks-models/openfold3/openfold3/core/model/latent/pairformer.py:122-214
    and benchmarks-models/openfold3/openfold3/core/model/latent/template_module.py:174-260. The ending-node triangle attention gets the
    transposed pair and mask. In 0.5.0 it also gets ``transpose_bias``, as
    benchmarks-models/openfold3/openfold3/core/model/latent/base_blocks.py:387-409 calls it. In 0.4.3 the keyword does not exist, and the
    bias comes from the transposed pair (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/model/latent/base_blocks.py:387-408).
    The single attention takes the keywords of ``Release.single_attention``.
    """
    release = release or _common.RELEASE
    z, s, m, t = x["z"], x["s"], x["m"], x["t"]
    pair, token, msa = mask["pair"], mask["token"], mask["msa"]
    attention = {"chunk_size": None, **OFF, "inplace_safe": False}

    def bias(transpose: bool) -> dict[str, bool]:
        return {"transpose_bias": transpose} if release.transpose_bias else {}
    return {
        "tri_mul_out": (f"{PAIR}.tri_mul_out", {"z": z, "mask": pair, **TRIMUL}),
        "tri_mul_in": (f"{PAIR}.tri_mul_in", {"z": z, "mask": pair, **TRIMUL}),
        "tri_att_start": (f"{PAIR}.tri_att_start", {"x": z, "mask": pair, **bias(False), **attention}),
        "tri_att_end": (f"{PAIR}.tri_att_end", {"x": z.transpose(-2, -3), "mask": pair.transpose(-1, -2),
                                                 **bias(True), **attention}),
        "pair_transition": (f"{PAIR}.pair_transition", {"x": z, "mask": pair, "chunk_size": None}),
        "outer_product_mean": (f"{MSA}.outer_product_mean", {"m": m, "mask": msa, "chunk_size": None,
                                                              "inplace_safe": False}),
        "msa_averaging": (f"{MSA}.msa_att_row", {"m": m, "z": z, "mask": pair, "chunk_size": None}),
        "msa_transition": (f"{MSA}.msa_transition", {"x": m, "mask": msa, "chunk_size": None}),
        "single_attention": (f"{PAIRFORMER}.attn_pair_bias", {"a": s, "z": z, "mask": token,
                                                              **release.single_attention}),
        "single_transition": (f"{PAIRFORMER}.single_transition", {"x": s, "mask": token, "chunk_size": None}),
        "pair_block": (PAIR, {"z": z, "pair_mask": pair, **BLOCK}),
        "pairformer_block": (PAIRFORMER, {"s": s, "z": z, "single_mask": token, "pair_mask": pair, **BLOCK}),
        "msa_block": (MSA, {"m": m, "z": z, "msa_mask": msa, "pair_mask": pair, **BLOCK}),
        "msa_block_last": (last_msa, {"m": m, "z": z, "msa_mask": msa, "pair_mask": pair, **BLOCK}),
        "template_block": (TEMPLATE, {"t": t, "mask": pair[:, None], **BLOCK}),
    }


def widths(model: Any) -> dict[str, int]:
    """The channel widths, read from the weights: pair, single, MSA and template."""
    return {"z": model.layer_norm_z.weight.shape[0], "s": model.layer_norm_s.weight.shape[0],
            "m": model.msa_module_embedder.linear_m.weight.shape[0],
            "t": model.template_embedder.template_pair_embedder.linear_z.weight.shape[0]}


NAMES = ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "pair_transition", "outer_product_mean",
         "msa_averaging", "msa_transition", "single_attention", "single_transition", "pair_block",
         "pairformer_block", "msa_block", "msa_block_last", "template_block")


def case_names() -> list[str]:
    return [f"{name}_{kind}" for name in NAMES for kind in ("pad", "asym")]


def run_case(session: Any, case: str) -> None:
    import torch

    name, kind = case.rsplit("_", 1)
    seed = 1000 + NAMES.index(name)
    model = session.model
    last_msa = f"msa_module.blocks.{len(model.msa_module.blocks) - 1}"
    x = activations(seed, widths(model))
    mask = masks(seed, asymmetric=kind == "asym")
    path, kwargs = calls(x, mask, last_msa)[name]
    module = model.get_submodule(path)
    arrays: dict[str, np.ndarray] = {}
    fields: dict[str, Any] = {}
    _common.flatten(kwargs, "in", arrays, fields)
    inputs = dict(arrays)
    with torch.no_grad():
        output = module(**kwargs)
    _common.flatten(output, "out", arrays, fields)
    for key, value in module.state_dict().items():
        arrays[f"w/{key}"] = _common.to_numpy(value)
    _common.savez(GROUP, case, arrays, session.meta(
        inputs, module=path, checkpoint_prefix=f"model.{path}.", module_class=type(module).__name__,
        call_fields=fields, mask_kind=kind, tokens=TOKENS, padded=PADDED, msa_rows=ROWS))


def main(argv: list[str] | None = None) -> int:
    cases = _common.cases_from_argv(dict.fromkeys(case_names()), argv)
    session = _common.Session(GROUP)
    for case in cases:
        run_case(session, case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
