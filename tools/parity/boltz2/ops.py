#!/usr/bin/env python3
"""Dump single native Boltz-2 operations on seeded synthetic inputs, with the inputs that clean folds hide.

Each case calls one module of the loaded native model in float32 with the arguments that the native
forward passes in eval mode: no kernels, and the triangle attention chunk of 512 inside a layer
(``benchmarks-models/boltz2/src/boltz/model/layers/pairformer.py:180-184``). The inputs have ``N = 37`` tokens with three
padded rows, an asymmetric pair mask and ``S = 11`` MSA rows. The relative-encoding cases read the
stored batches of ``batch.py``, with and without the cyclic branch.

Each case writes ``in/<name>``, ``out/<i>`` and the module's own parameters as ``param/<full key>``, so the
test of one operation needs no checkpoint. Writes ``<out>/ops/<case>.npz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402

N, S, PADDED, SEED = 37, 11, 3, 0
CHUNK_TRI_ATTN = 512  # what PairformerModule and MSAModule pass in eval at N <= 384 (trunkv2.py:594-606)


def synthetic(seed: int = SEED) -> dict[str, torch.Tensor]:
    """The shared synthetic inputs: activations, a token mask with padded rows and an asymmetric pair mask."""
    g = _common.generator(seed)
    token = torch.ones(1, N)
    token[:, N - PADDED:] = 0
    pair = token[:, :, None] * token[:, None, :]
    pair = pair * (torch.rand(1, N, N, generator=g) > 0.1).float()  # asymmetric holes inside real tokens
    msa_mask = token[:, None, :].expand(1, S, N).clone()
    msa_mask[:, -2:, : N // 2] = 0  # two rows with gaps
    classes = torch.randint(0, 5, (1, N, N), generator=g)
    return {
        "z": torch.randn(1, N, N, 128, generator=g), "z64": torch.randn(1, N, N, 64, generator=g),
        "s": torch.randn(1, N, 384, generator=g), "m": torch.randn(1, S, N, 64, generator=g),
        "token_mask": token, "pair_mask": pair, "token_pair_mask": token[:, :, None] * token[:, None, :],
        "msa_mask": msa_mask,
        "contact_conditioning": torch.nn.functional.one_hot(classes, 5).float(),
        "contact_threshold": 4 + 16 * torch.rand(1, N, N, generator=g),
    }


_PF, _MSA, _TPL = "pairformer_module.layers.0", "msa_module.layers.0", "template_module.pairformer.layers.0"
# ``case: (module path, args, kwargs)``; the arguments name entries of ``synthetic()``.
CASES = {
    "trimul_out": (f"{_PF}.tri_mul_out", ("z",), {"mask": "pair_mask"}),
    "trimul_in": (f"{_PF}.tri_mul_in", ("z",), {"mask": "pair_mask"}),
    "trimul_out_c64": (f"{_TPL}.tri_mul_out", ("z64",), {"mask": "pair_mask"}),
    "trimul_in_c64": (f"{_TPL}.tri_mul_in", ("z64",), {"mask": "pair_mask"}),
    "tri_att_start": (f"{_PF}.tri_att_start", ("z",), {"mask": "pair_mask"}),
    "tri_att_end": (f"{_PF}.tri_att_end", ("z",), {"mask": "pair_mask"}),
    "tri_att_start_c64": (f"{_TPL}.tri_att_start", ("z64",), {"mask": "pair_mask"}),
    "tri_att_end_c64": (f"{_TPL}.tri_att_end", ("z64",), {"mask": "pair_mask"}),
    "outer_product_mean": (f"{_MSA}.outer_product_mean", ("m", "msa_mask"), {}),
    "pair_weighted_averaging": (f"{_MSA}.pair_weighted_averaging", ("m", "z", "pair_mask"), {}),
    "transition_z": (f"{_PF}.transition_z", ("z",), {}),
    "transition_s": (f"{_PF}.transition_s", ("s",), {}),
    "msa_transition": (f"{_MSA}.msa_transition", ("m",), {}),
    "single_attention": (f"{_PF}.attention", (), {"s": "s", "z": "z", "mask": "token_mask", "k_in": "s"}),
    "pairformer_layer": (_PF, ("s", "z", "token_mask", "pair_mask"), {}),
    "msa_layer": (_MSA, ("z", "m", "pair_mask", "msa_mask"), {}),
    "pair_only_layer": (f"{_MSA}.pairformer_layer", ("z", "pair_mask"), {}),
    "template_layer": (_TPL, ("z64", "pair_mask"), {}),
    "contact_conditioning": ("contact_conditioning", (), {}),
}


# Arguments that each module takes beyond its tensors, as the native forward passes them in eval.
EXTRA = {
    "tri_att_start": {"chunk_size": None, "use_kernels": False},
    "pair_weighted_averaging": {"chunk_heads": False},  # the default is the class bool, which is truthy
    "outer_product_mean": {"chunk_size": None},
    "pairformer_layer": {"chunk_size_tri_attn": CHUNK_TRI_ATTN, "use_kernels": False},
    "msa_layer": {"chunk_heads_pwa": False, "chunk_size_tri_attn": CHUNK_TRI_ATTN, "use_kernels": False},
    "pair_only_layer": {"chunk_size_tri_attn": CHUNK_TRI_ATTN, "use_kernels": False},
    "trimul": {"use_kernels": False},
}


def extra(case: str) -> dict:
    for prefix in ("tri_att", "trimul"):
        if case.startswith(prefix):
            return EXTRA["tri_att_start" if prefix == "tri_att" else "trimul"]
    if case == "template_layer":
        return EXTRA["pair_only_layer"]
    return EXTRA.get(case, {})


def run_case(model, case: str, x: dict) -> dict:
    path, names, keywords = CASES[case]
    module = model.get_submodule(path)
    args = [x[name] for name in names]
    kwargs = {key: x[name] for key, name in keywords.items()} | extra(case)
    if case == "contact_conditioning":
        args = [{"contact_conditioning": x["contact_conditioning"], "contact_threshold": x["contact_threshold"]}]
    if case == "single_attention":
        # PairformerLayer normalizes s first and passes the normalized s as the keys (pairformer.py:105-109).
        normed = model.get_submodule("pairformer_module.layers.0.pre_norm_s")(x["s"])
        kwargs |= {"s": normed, "k_in": normed}
    with torch.no_grad():
        _common.assert_no_autocast()
        out = module(*args, **kwargs)
    arrays, skipped = {}, []
    _common.flatten("out", out, arrays, skipped)
    for name in set(names) | set(keywords.values()):
        arrays[f"in/{name}"] = x[name]
    if case == "single_attention":
        arrays["in/s_normed"] = kwargs["s"]
    if case == "contact_conditioning":
        arrays |= {"in/contact_conditioning": x["contact_conditioning"], "in/contact_threshold": x["contact_threshold"]}
    arrays |= _common.module_params(model, path)
    if case == "single_attention":
        arrays |= _common.module_params(model, "pairformer_module.layers.0.pre_norm_s")
    return {"arrays": arrays, "meta": {"module": path, "args": list(names), "kwargs": {k: str(v) for k, v in
            (keywords | extra(case)).items()}, "skipped": skipped}}


def relative_encoding_cases() -> list[str]:
    return ["complex", "cyclic"]


def main(argv=None) -> int:
    known = list(CASES) + [f"rel_pos_{case}" for case in relative_encoding_cases()]
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=known)
    model = _common.load_model(threads=args.threads)
    provenance = _common.provenance()
    x = synthetic()
    for case in args.case:
        inputs = {}
        if case.startswith("rel_pos_"):
            inputs = _common.stored_inputs(case.removeprefix("rel_pos_"), ("batch",))
            feats = _common.load_batch(case.removeprefix("rel_pos_"))
            with torch.no_grad():
                _common.assert_no_autocast()
                out = model.rel_pos(feats)
            keys = ("asym_id", "residue_index", "entity_id", "token_index", "sym_id", "cyclic_period")
            result = {"arrays": {"out/0": out, **{f"in/{k}": feats[k] for k in keys}, **_common.module_params(
                model, "rel_pos")}, "meta": {"module": "rel_pos", "cyclic": bool((feats["cyclic_period"] > 0).any())}}
        else:
            result = run_case(model, case, x)
        path = _common.savez("ops", case, result["arrays"], {**result["meta"], "seed": SEED, "inputs": inputs,
                                                         "provenance": provenance})
        print(f"{case} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
