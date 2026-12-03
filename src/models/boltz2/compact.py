"""Compact 1D index and sparse bond helpers for Boltz-2 inference batches."""

from __future__ import annotations

import torch

__all__ = [
    "atom_to_token_indices",
    "compact_boltz2_feats",
    "gather_rep_atoms",
    "gather_tokens_to_atoms",
    "scatter_atoms_to_tokens_mean",
    "token_bonds_rows",
]


def atom_to_token_indices(feats: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return ``(token_idx, valid_mask, num_tokens)`` from compact or dense ``atom_to_token``."""
    if "atom_to_token_idx" in feats:
        raw = feats["atom_to_token_idx"].long()
        return raw.clamp(min=0), raw >= 0, int(feats["token_pad_mask"].shape[1])
    a2t = feats["atom_to_token"]
    return a2t.argmax(-1), a2t.sum(-1) > 0, int(a2t.shape[-1])


def gather_tokens_to_atoms(feats: dict, x_tok: torch.Tensor, *, multiplicity: int = 1) -> torch.Tensor:
    """Gather token features ``[B(*M), N, D]`` to atom positions ``[B(*M), A, D]``."""
    idx, valid, _ = atom_to_token_indices(feats)
    idx = idx.to(x_tok.device)
    valid = valid.to(x_tok.device)
    if multiplicity != 1:
        idx = idx.repeat_interleave(multiplicity, 0)
        valid = valid.repeat_interleave(multiplicity, 0)
    gathered = x_tok.gather(1, idx.unsqueeze(-1).expand(-1, -1, x_tok.shape[-1]))
    return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))


def scatter_atoms_to_tokens_mean(
    feats: dict, q_to_a: torch.Tensor, *, eps: float, multiplicity: int = 1
) -> torch.Tensor:
    """Average atom features ``[B*M, A, D]`` onto each token using float32 accumulation."""
    dev = q_to_a.device
    idx, valid, n = atom_to_token_indices(feats)
    idx = idx.to(dev)
    w = valid.to(device=dev, dtype=torch.float32)
    counts = torch.zeros((idx.shape[0], n), dtype=torch.float32, device=dev)
    counts.scatter_add_(1, idx, w)
    inv = 1.0 / (counts + eps)
    if multiplicity != 1:
        inv = inv.repeat_interleave(multiplicity, 0)
        idx_m = idx.repeat_interleave(multiplicity, 0)
        w_m = w.repeat_interleave(multiplicity, 0)
    else:
        idx_m, w_m = idx, w
    sums = torch.zeros((q_to_a.shape[0], n, q_to_a.shape[-1]), dtype=torch.float32, device=dev)
    sums.scatter_add_(1, idx_m.unsqueeze(-1).expand(-1, -1, q_to_a.shape[-1]), q_to_a.float() * w_m.unsqueeze(-1))
    return sums * inv.unsqueeze(-1)


def gather_rep_atoms(feats: dict, x_pred: torch.Tensor) -> torch.Tensor:
    """Gather or project representative atom coordinates ``[B, N, D]`` from ``x_pred``."""
    if "token_to_rep_atom_idx" in feats:
        raw = feats["token_to_rep_atom_idx"].to(x_pred.device, dtype=torch.long)
        valid = raw >= 0
        idx = raw.clamp(min=0)
        x_f = x_pred.to(torch.promote_types(torch.float32, x_pred.dtype))
        gathered = x_f.gather(1, idx.unsqueeze(-1).expand(-1, -1, x_f.shape[-1]))
        return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    rep_mat = feats["token_to_rep_atom"]
    n_tok = rep_mat.shape[1]
    x_repr = torch.empty(
        (rep_mat.shape[0], n_tok, x_pred.shape[-1]),
        dtype=torch.promote_types(torch.float32, x_pred.dtype),
        device=x_pred.device,
    )
    for t0 in range(0, n_tok, 256):
        t1 = min(t0 + 256, n_tok)
        x_repr[:, t0:t1, :] = torch.bmm(rep_mat[:, t0:t1, :].float(), x_pred)
    return x_repr


def token_bonds_rows(feats: dict, rows: slice, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(token_bonds_rows, type_bonds_rows)`` as ``[B, R, N, 1]`` float32 and ``[B, R, N]`` long."""
    if "token_bonds" in feats and "type_bonds" in feats:
        return (
            feats["token_bonds"][:, rows].to(device, dtype=torch.float32),
            feats["type_bonds"][:, rows].to(device, dtype=torch.long),
        )
    edges = feats["token_bond_edges"]
    b, n = int(feats["token_pad_mask"].shape[0]), int(feats["token_pad_mask"].shape[1])
    start, stop, step = rows.indices(n)
    if step != 1:
        raise ValueError("strided row slices are not supported for sparse token_bond_edges")
    r = max(0, stop - start)
    bonds = torch.zeros((b, r, n, 1), dtype=torch.float32, device=device)
    types = torch.zeros((b, r, n), dtype=torch.long, device=device)
    if edges.shape[1] > 0 and r > 0:
        for bi in range(b):
            e_b = edges[bi]
            u = e_b[:, 0].long()
            sel = (u >= start) & (u < stop)
            if bool(sel.any()):
                e_sel = e_b[sel].to(device, dtype=torch.long)
                u_rel = e_sel[:, 0] - start
                v_col = e_sel[:, 1]
                bonds[bi, u_rel, v_col, 0] = 1.0
                types[bi, u_rel, v_col] = e_sel[:, 2]
    return bonds, types


def compact_boltz2_feats(feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert dense inference Boltz-2 batch tensors to compact 1D/sparse representations."""
    out = dict(feats)
    for dead in ("disto_target", "r_set_to_rep_atom", "token_to_center_atom"):
        out.pop(dead, None)
    if "atom_to_token" in out and "atom_to_token_idx" not in out:
        a2t = out.pop("atom_to_token")
        valid = a2t.sum(-1) > 0
        idx = a2t.argmax(-1).to(torch.int32)
        out["atom_to_token_idx"] = torch.where(valid, idx, torch.full_like(idx, -1))
    if "token_to_rep_atom" in out and "token_to_rep_atom_idx" not in out:
        rep = out.pop("token_to_rep_atom")
        valid = rep.sum(-1) > 0
        idx = rep.argmax(-1).to(torch.int32)
        out["token_to_rep_atom_idx"] = torch.where(valid, idx, torch.full_like(idx, -1))
    if "contact_conditioning" in out and not bool(out["contact_conditioning"][..., 1:].any()):
        out.pop("contact_conditioning")
        out.pop("contact_threshold", None)
        out["contact_unspecified"] = torch.tensor([True], dtype=torch.bool)
    if (
        "token_bonds" in out
        and "type_bonds" in out
        and "token_bond_edges" not in out
        and out["token_bonds"].shape[0] == 1
    ):
        tb = out["token_bonds"][0]
        tb2 = tb[..., 0] if tb.ndim == 3 else tb
        ty2 = out["type_bonds"][0]
        if bool(((tb2 == 0) | (tb2 == 1)).all()) and bool((ty2[tb2 == 0] == 0).all()):
            nz = torch.nonzero(tb2 != 0, as_tuple=False)
            edges = (
                torch.cat([nz.to(torch.int32), ty2[nz[:, 0], nz[:, 1]].to(torch.int32).unsqueeze(-1)], dim=-1)
                if nz.numel() > 0
                else torch.zeros((0, 3), dtype=torch.int32, device=ty2.device)
            )
            out.pop("token_bonds")
            out.pop("type_bonds")
            out["token_bond_edges"] = edges.unsqueeze(0)
    for key in ("ref_element", "ref_atom_name_chars", "msa", "msa_mask", "msa_paired"):
        t = out.get(key)
        if t is not None and not t.is_floating_point() and t.dtype != torch.uint8:
            if t.numel() == 0 or (int(t.min().item()) >= 0 and int(t.max().item()) <= 255):
                out[key] = t.to(torch.uint8)
    return out
