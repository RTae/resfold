"""Compact inference-only Boltz-2 featurizer hooks avoiding dense O(N^2) and one-hot allocations."""

from __future__ import annotations

import contextlib
from unittest.mock import patch

import numpy as np
import torch


@contextlib.contextmanager
def patch_compact_boltz2():
    """Patch ``boltz.data.feature.featurizerv2`` to emit 1D indices and sparse bonds during inference."""
    from boltz.data.feature import featurizerv2 as fv2

    orig_token = fv2.process_token_features

    def compact_token_features(
        data,
        random,
        max_tokens=None,
        binder_pocket_conditioned_prop=0.0,
        contact_conditioned_prop=0.0,
        binder_pocket_cutoff_min=4.0,
        binder_pocket_cutoff_max=20.0,
        binder_pocket_sampling_geometric_p=0.0,
        only_ligand_binder_pocket=False,
        only_pp_contact=False,
        inference_pocket_constraints=False,
        inference_contact_constraints=False,
        override_method=None,
    ):
        if (
            inference_pocket_constraints
            or inference_contact_constraints
            or (binder_pocket_conditioned_prop or 0.0) > 0.0
            or (contact_conditioned_prop or 0.0) > 0.0
        ):
            return orig_token(
                data,
                random,
                max_tokens=max_tokens,
                binder_pocket_conditioned_prop=binder_pocket_conditioned_prop,
                contact_conditioned_prop=contact_conditioned_prop,
                binder_pocket_cutoff_min=binder_pocket_cutoff_min,
                binder_pocket_cutoff_max=binder_pocket_cutoff_max,
                binder_pocket_sampling_geometric_p=binder_pocket_sampling_geometric_p,
                only_ligand_binder_pocket=only_ligand_binder_pocket,
                only_pp_contact=only_pp_contact,
                inference_pocket_constraints=inference_pocket_constraints,
                inference_contact_constraints=inference_contact_constraints,
                override_method=override_method,
            )

        token_data = data.tokens
        token_bonds = data.bonds

        token_index = torch.arange(len(token_data), dtype=torch.long)
        residue_index = fv2.from_numpy(token_data["res_idx"]).long()
        asym_id = fv2.from_numpy(token_data["asym_id"]).long()
        entity_id = fv2.from_numpy(token_data["entity_id"]).long()
        sym_id = fv2.from_numpy(token_data["sym_id"]).long()
        mol_type = fv2.from_numpy(token_data["mol_type"]).long()
        res_type = fv2.from_numpy(token_data["res_type"]).long()
        res_type = fv2.one_hot(res_type, num_classes=fv2.const.num_tokens)
        disto_center = fv2.from_numpy(token_data["disto_coords"])
        modified = fv2.from_numpy(token_data["modified"]).long()
        cyclic_period = fv2.from_numpy(token_data["cyclic_period"].copy())
        affinity_mask = fv2.from_numpy(token_data["affinity_mask"]).float()

        method = (
            np.zeros(len(token_data))
            + fv2.const.method_types_ids[
                "x-ray diffraction" if override_method is None else override_method.lower()
            ]
        )
        if data.record is not None:
            if (
                override_method is None
                and data.record.structure.method is not None
                and data.record.structure.method.lower() in fv2.const.method_types_ids
            ):
                method = (method * 0) + fv2.const.method_types_ids[data.record.structure.method.lower()]
        method_feature = fv2.from_numpy(method).long()

        pad_mask = torch.ones(len(token_data), dtype=torch.float)
        resolved_mask = fv2.from_numpy(token_data["resolved_mask"]).float()
        disto_mask = fv2.from_numpy(token_data["disto_mask"]).float()

        tok_to_idx = {tok["token_idx"]: idx for idx, tok in enumerate(token_data)}
        edge_map: dict[tuple[int, int], int] = {}
        for token_bond in token_bonds:
            t1 = tok_to_idx[token_bond["token_1"]]
            t2 = tok_to_idx[token_bond["token_2"]]
            bt = int(token_bond["type"])
            edge_map[(t1, t2)] = bt
            edge_map[(t2, t1)] = bt
        if edge_map:
            bond_edges = torch.tensor(
                [[u, v, bt] for (u, v), bt in edge_map.items()],
                dtype=torch.int32,
            )
        else:
            bond_edges = torch.zeros((0, 3), dtype=torch.int32)

        cyclic_ids = {}
        for idx_chain, asym_id_iter in enumerate(data.structure.chains["asym_id"]):
            for connection in data.structure.bonds:
                if (
                    idx_chain == connection["chain_1"] == connection["chain_2"]
                    and data.structure.chains[connection["chain_1"]]["res_num"] > 2
                    and connection["res_1"] != connection["res_2"]
                ):
                    res_num = data.structure.chains[connection["chain_1"]]["res_num"]
                    if (res_num == (connection["res_2"] + 1) and connection["res_1"] == 0) or (
                        res_num == (connection["res_1"] + 1) and connection["res_2"] == 0
                    ):
                        cyclic_ids[asym_id_iter] = res_num
        cyclic = fv2.from_numpy(
            np.array([cyclic_ids.get(asym_id_iter, 0) for asym_id_iter in token_data["asym_id"]])
        ).float()
        cyclic_period = torch.maximum(cyclic, cyclic_period)

        if max_tokens is not None:
            pad_len = max_tokens - len(token_data)
            if pad_len > 0:
                token_index = fv2.pad_dim(token_index, 0, pad_len)
                residue_index = fv2.pad_dim(residue_index, 0, pad_len)
                asym_id = fv2.pad_dim(asym_id, 0, pad_len)
                entity_id = fv2.pad_dim(entity_id, 0, pad_len)
                sym_id = fv2.pad_dim(sym_id, 0, pad_len)
                mol_type = fv2.pad_dim(mol_type, 0, pad_len)
                res_type = fv2.pad_dim(res_type, 0, pad_len)
                disto_center = fv2.pad_dim(disto_center, 0, pad_len)
                pad_mask = fv2.pad_dim(pad_mask, 0, pad_len)
                resolved_mask = fv2.pad_dim(resolved_mask, 0, pad_len)
                disto_mask = fv2.pad_dim(disto_mask, 0, pad_len)
                method_feature = fv2.pad_dim(method_feature, 0, pad_len)
                modified = fv2.pad_dim(modified, 0, pad_len)
                cyclic_period = fv2.pad_dim(cyclic_period, 0, pad_len)
                affinity_mask = fv2.pad_dim(affinity_mask, 0, pad_len)

        return {
            "token_index": token_index,
            "residue_index": residue_index,
            "asym_id": asym_id,
            "entity_id": entity_id,
            "sym_id": sym_id,
            "mol_type": mol_type,
            "res_type": res_type,
            "disto_center": disto_center,
            "token_bond_edges": bond_edges,
            "contact_unspecified": torch.tensor(True, dtype=torch.bool),
            "token_pad_mask": pad_mask,
            "token_resolved_mask": resolved_mask,
            "token_disto_mask": disto_mask,
            "method_feature": method_feature,
            "modified": modified,
            "cyclic_period": cyclic_period,
            "affinity_token_mask": affinity_mask,
        }

    def compact_atom_features(
        data,
        random,
        ensemble_features,
        molecules,
        atoms_per_window_queries=32,
        min_dist=2.0,
        max_dist=22.0,
        num_bins=64,
        max_atoms=None,
        max_tokens=None,
        disto_use_ensemble=False,
        override_bfactor=False,
        compute_frames=False,
        override_coords=None,
        bfactor_md_correction=False,
    ):
        atom_data = []
        atom_name = []
        atom_element = []
        atom_charge = []
        atom_conformer = []
        atom_chirality = []
        ref_space_uid = []
        coord_data = []
        if compute_frames:
            frame_data = []
            resolved_frame_data = []
        atom_to_token = []
        token_to_rep_atom = []
        disto_coords_ensemble = []
        backbone_feat_index = []

        e_offsets = data.structure.ensemble["atom_coord_idx"]
        atom_idx = 0
        ensemble_atom_starts = [
            data.structure.ensemble[idx]["atom_coord_idx"]
            for idx in ensemble_features["ensemble_ref_idxs"]
        ]
        unk_chirality = fv2.const.chirality_type_ids[fv2.const.unk_chirality_type]

        chain_res_ids = {}
        res_index_to_conf_id = {}
        for token_id, token in enumerate(data.tokens):
            chain_idx, res_id = token["asym_id"], token["res_idx"]
            chain = data.structure.chains[chain_idx]
            if (chain_idx, res_id) not in chain_res_ids:
                new_idx = len(chain_res_ids)
                chain_res_ids[(chain_idx, res_id)] = new_idx
            else:
                new_idx = chain_res_ids[(chain_idx, res_id)]

            mol = molecules[token["res_name"]]
            atom_name_to_ref = {a.GetProp("name"): a for a in mol.GetAtoms()}

            if (chain_idx, res_id) not in res_index_to_conf_id:
                conf_ids = [int(conf.GetId()) for conf in mol.GetConformers()]
                conf_id = int(random.choice(conf_ids))
                res_index_to_conf_id[(chain_idx, res_id)] = conf_id

            conf_id = res_index_to_conf_id[(chain_idx, res_id)]
            conformer = mol.GetConformer(conf_id)

            ref_space_uid.extend([new_idx] * token["atom_num"])
            atom_to_token.extend([token_id] * token["atom_num"])

            start = token["atom_idx"]
            end = token["atom_idx"] + token["atom_num"]
            token_atoms = data.structure.atoms[start:end]

            token_atom_name = np.array([fv2.convert_atom_name(a["name"]) for a in token_atoms])
            token_atoms_ref = np.array([atom_name_to_ref[a["name"]] for a in token_atoms])
            token_atoms_element = np.array([a.GetAtomicNum() for a in token_atoms_ref])
            token_atoms_charge = np.array([a.GetFormalCharge() for a in token_atoms_ref])
            token_atoms_conformer = np.array([
                (
                    conformer.GetAtomPosition(a.GetIdx()).x,
                    conformer.GetAtomPosition(a.GetIdx()).y,
                    conformer.GetAtomPosition(a.GetIdx()).z,
                )
                for a in token_atoms_ref
            ])
            token_atoms_chirality = np.array([
                fv2.const.chirality_type_ids.get(a.GetChiralTag().name, unk_chirality)
                for a in token_atoms_ref
            ])

            token_to_rep_atom.append(atom_idx + token["disto_idx"] - start)

            if chain["mol_type"] == fv2.const.chain_type_ids["PROTEIN"]:
                backbone_index = [
                    (
                        fv2.const.protein_backbone_atom_index[aname] + 1
                        if aname in fv2.const.protein_backbone_atom_index
                        else 0
                    )
                    for aname in token_atoms["name"]
                ]
            elif (
                chain["mol_type"] == fv2.const.chain_type_ids["DNA"]
                or chain["mol_type"] == fv2.const.chain_type_ids["RNA"]
            ):
                backbone_index = [
                    (
                        fv2.const.nucleic_backbone_atom_index[aname]
                        + 1
                        + len(fv2.const.protein_backbone_atom_index)
                        if aname in fv2.const.nucleic_backbone_atom_index
                        else 0
                    )
                    for aname in token_atoms["name"]
                ]
            else:
                backbone_index = [0] * token["atom_num"]
            backbone_feat_index.extend(backbone_index)

            token_coords = np.array([
                data.structure.coords[ensemble_atom_start + start : ensemble_atom_start + end]["coords"]
                for ensemble_atom_start in ensemble_atom_starts
            ])
            coord_data.append(token_coords)

            if compute_frames:
                res_type = fv2.const.tokens[token["res_type"]]
                res_name = str(token["res_name"])

                if token["atom_num"] < 3 or res_type in ["PAD", "UNK", "-"]:
                    idx_frame_a, idx_frame_b, idx_frame_c = 0, 0, 0
                    mask_frame = False
                elif (token["mol_type"] == fv2.const.chain_type_ids["PROTEIN"]) and (
                    res_name in fv2.const.ref_atoms
                ):
                    idx_frame_a, idx_frame_b, idx_frame_c = (
                        fv2.const.ref_atoms[res_name].index("N"),
                        fv2.const.ref_atoms[res_name].index("CA"),
                        fv2.const.ref_atoms[res_name].index("C"),
                    )
                    mask_frame = (
                        token_atoms["is_present"][idx_frame_a]
                        and token_atoms["is_present"][idx_frame_b]
                        and token_atoms["is_present"][idx_frame_c]
                    )
                elif (
                    token["mol_type"] == fv2.const.chain_type_ids["DNA"]
                    or token["mol_type"] == fv2.const.chain_type_ids["RNA"]
                ) and (res_name in fv2.const.ref_atoms):
                    idx_frame_a, idx_frame_b, idx_frame_c = (
                        fv2.const.ref_atoms[res_name].index("C1'"),
                        fv2.const.ref_atoms[res_name].index("C3'"),
                        fv2.const.ref_atoms[res_name].index("C4'"),
                    )
                    mask_frame = (
                        token_atoms["is_present"][idx_frame_a]
                        and token_atoms["is_present"][idx_frame_b]
                        and token_atoms["is_present"][idx_frame_c]
                    )
                elif token["mol_type"] == fv2.const.chain_type_ids["PROTEIN"]:
                    is_ca = token_atoms["name"] == "CA"
                    idx_frame_a = is_ca.argmax()
                    ca_present = token_atoms[idx_frame_a]["is_present"] if is_ca.any() else False
                    is_n = token_atoms["name"] == "N"
                    idx_frame_b = is_n.argmax()
                    n_present = token_atoms[idx_frame_b]["is_present"] if is_n.any() else False
                    is_c = token_atoms["name"] == "C"
                    idx_frame_c = is_c.argmax()
                    c_present = token_atoms[idx_frame_c]["is_present"] if is_c.any() else False
                    mask_frame = ca_present and n_present and c_present
                elif (token["mol_type"] == fv2.const.chain_type_ids["DNA"]) or (
                    token["mol_type"] == fv2.const.chain_type_ids["RNA"]
                ):
                    is_c1 = token_atoms["name"] == "C1'"
                    idx_frame_a = is_c1.argmax()
                    c1_present = token_atoms[idx_frame_a]["is_present"] if is_c1.any() else False
                    is_c3 = token_atoms["name"] == "C3'"
                    idx_frame_b = is_c3.argmax()
                    c3_present = token_atoms[idx_frame_b]["is_present"] if is_c3.any() else False
                    is_c4 = token_atoms["name"] == "C4'"
                    idx_frame_c = is_c4.argmax()
                    c4_present = token_atoms[idx_frame_c]["is_present"] if is_c4.any() else False
                    mask_frame = c1_present and c3_present and c4_present
                else:
                    idx_frame_a, idx_frame_b, idx_frame_c = 0, 0, 0
                    mask_frame = False
                frame_data.append([idx_frame_a + atom_idx, idx_frame_b + atom_idx, idx_frame_c + atom_idx])
                resolved_frame_data.append(mask_frame)

            disto_coords_ensemble.append(data.structure.coords[e_offsets + token["disto_idx"]]["coords"])

            token_atoms = token_atoms.copy()
            token_atoms["coords"] = token_coords[0]
            atom_data.append(token_atoms)
            atom_name.append(token_atom_name)
            atom_element.append(token_atoms_element)
            atom_charge.append(token_atoms_charge)
            atom_conformer.append(token_atoms_conformer)
            atom_chirality.append(token_atoms_chirality)
            atom_idx += len(token_atoms)

        disto_coords_ensemble_t = fv2.from_numpy(np.array(disto_coords_ensemble))[
            :, ensemble_features["ensemble_ref_idxs"]
        ].permute(1, 0, 2)
        atom_data_arr = np.concatenate(atom_data)
        atom_name_arr = np.concatenate(atom_name)
        atom_element_arr = np.concatenate(atom_element)
        atom_charge_arr = np.concatenate(atom_charge)
        atom_conformer_arr = np.concatenate(atom_conformer)
        atom_chirality_arr = np.concatenate(atom_chirality)
        coord_data_arr = np.concatenate(coord_data, axis=1)
        ref_space_uid_arr = np.array(ref_space_uid)

        backbone_feat_index_t = fv2.from_numpy(np.asarray(backbone_feat_index)).long()
        ref_atom_name_chars_t = fv2.from_numpy(atom_name_arr).long()
        ref_element_t = fv2.from_numpy(atom_element_arr).long()
        ref_charge_t = fv2.from_numpy(atom_charge_arr).float()
        ref_pos_t = fv2.from_numpy(atom_conformer_arr).float()
        ref_space_uid_t = fv2.from_numpy(ref_space_uid_arr)
        ref_chirality_t = fv2.from_numpy(atom_chirality_arr).long()
        coords_t = fv2.from_numpy(coord_data_arr.copy())
        resolved_mask_t = fv2.from_numpy(atom_data_arr["is_present"])
        pad_mask_t = torch.ones(len(atom_data_arr), dtype=torch.float)
        atom_to_token_1d = torch.tensor(atom_to_token, dtype=torch.long)
        atom_to_token_idx_t = fv2.from_numpy(np.asarray(atom_to_token, dtype=np.int32))
        token_to_rep_atom_idx_t = fv2.from_numpy(np.asarray(token_to_rep_atom, dtype=np.int32))
        bfactor_t = fv2.from_numpy(atom_data_arr["bfactor"].copy())
        plddt_t = fv2.from_numpy(atom_data_arr["plddt"].copy())
        if override_bfactor:
            bfactor_t = bfactor_t * 0.0
        if bfactor_md_correction and data.record.structure.method.lower() == "md":
            bfactor_t = 8 * (np.pi**2) * (bfactor_t**2)

        if compute_frames:
            frames_list = []
            frame_resolved_list = []
            for i in range(coord_data_arr.shape[0]):
                frame_data_, resolved_frame_data_ = fv2.compute_frames_nonpolymer(
                    data,
                    coord_data_arr[i],
                    atom_data_arr["is_present"],
                    atom_to_token_1d,
                    frame_data,
                    resolved_frame_data,
                )
                frames_list.append(frame_data_.copy())
                frame_resolved_list.append(resolved_frame_data_.copy())
            frames_t = fv2.from_numpy(np.stack(frames_list))
            frame_resolved_mask_t = fv2.from_numpy(np.stack(frame_resolved_list))
        del atom_to_token_1d

        backbone_feat_index_t = fv2.one_hot(
            backbone_feat_index_t,
            num_classes=1
            + len(fv2.const.protein_backbone_atom_index)
            + len(fv2.const.nucleic_backbone_atom_index),
        ).to(torch.uint8)
        ref_atom_name_chars_t = fv2.one_hot(ref_atom_name_chars_t, num_classes=64).to(torch.uint8)
        ref_element_t = fv2.one_hot(ref_element_t, num_classes=fv2.const.num_elements).to(torch.uint8)

        center = (coords_t * resolved_mask_t[None, :, None]).sum(dim=1)
        center = center / resolved_mask_t.sum().clamp(min=1)
        coords_t = coords_t - center[:, None]
        if isinstance(override_coords, torch.Tensor):
            coords_t = override_coords.unsqueeze(0)

        # Preserve exact RNG order of upstream `for i in range(torch.max(ref_space_uid))` in O(A).
        uid_groups: dict[int, list[int]] = {}
        for a_i, uid_val in enumerate(ref_space_uid_arr.tolist()):
            uid_groups.setdefault(uid_val, []).append(a_i)
        max_uid = int(torch.max(ref_space_uid_t).item()) if ref_space_uid_t.numel() > 0 else 0
        for i in range(max_uid):
            idxs = uid_groups.get(i)
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                if torch.any(resolved_mask_t[idx_t]):
                    ref_pos_t[idx_t] = fv2.center_random_augmentation(
                        ref_pos_t[idx_t][None], resolved_mask_t[idx_t][None], centering=True
                    )[0]

        if max_atoms is not None:
            assert max_atoms % atoms_per_window_queries == 0
            pad_len = max_atoms - len(atom_data_arr)
        else:
            pad_len = ((len(atom_data_arr) - 1) // atoms_per_window_queries + 1) * atoms_per_window_queries - len(
                atom_data_arr
            )
        if pad_len > 0:
            pad_mask_t = fv2.pad_dim(pad_mask_t, 0, pad_len)
            ref_pos_t = fv2.pad_dim(ref_pos_t, 0, pad_len)
            resolved_mask_t = fv2.pad_dim(resolved_mask_t, 0, pad_len)
            ref_atom_name_chars_t = fv2.pad_dim(ref_atom_name_chars_t, 0, pad_len)
            ref_element_t = fv2.pad_dim(ref_element_t, 0, pad_len)
            ref_charge_t = fv2.pad_dim(ref_charge_t, 0, pad_len)
            ref_chirality_t = fv2.pad_dim(ref_chirality_t, 0, pad_len)
            backbone_feat_index_t = fv2.pad_dim(backbone_feat_index_t, 0, pad_len)
            ref_space_uid_t = fv2.pad_dim(ref_space_uid_t, 0, pad_len)
            coords_t = fv2.pad_dim(coords_t, 1, pad_len)
            atom_to_token_idx_t = fv2.pad_dim(atom_to_token_idx_t, 0, pad_len, -1)
            bfactor_t = fv2.pad_dim(bfactor_t, 0, pad_len)
            plddt_t = fv2.pad_dim(plddt_t, 0, pad_len)

        if max_tokens is not None:
            pad_len_tok = max_tokens - token_to_rep_atom_idx_t.shape[0]
            if pad_len_tok > 0:
                token_to_rep_atom_idx_t = fv2.pad_dim(token_to_rep_atom_idx_t, 0, pad_len_tok, -1)
                disto_coords_ensemble_t = fv2.pad_dim(disto_coords_ensemble_t, 1, pad_len_tok)
                if compute_frames:
                    frames_t = fv2.pad_dim(frames_t, 1, pad_len_tok)
                    frame_resolved_mask_t = fv2.pad_dim(frame_resolved_mask_t, 1, pad_len_tok)

        out = {
            "ref_pos": ref_pos_t,
            "atom_resolved_mask": resolved_mask_t,
            "ref_atom_name_chars": ref_atom_name_chars_t,
            "ref_element": ref_element_t,
            "ref_charge": ref_charge_t,
            "ref_chirality": ref_chirality_t,
            "atom_backbone_feat": backbone_feat_index_t,
            "ref_space_uid": ref_space_uid_t,
            "coords": coords_t,
            "atom_pad_mask": pad_mask_t,
            "atom_to_token_idx": atom_to_token_idx_t,
            "token_to_rep_atom_idx": token_to_rep_atom_idx_t,
            "disto_coords_ensemble": disto_coords_ensemble_t,
            "bfactor": bfactor_t,
            "plddt": plddt_t,
        }
        if compute_frames:
            out["frames_idx"] = frames_t
            out["frame_resolved_mask"] = frame_resolved_mask_t
        return out

    def compact_msa_features(
        data,
        random,
        max_seqs_batch,
        max_seqs,
        max_tokens=None,
        pad_to_max_seqs=False,
        msa_sampling=False,
        affinity=False,
    ):
        msa, deletion, paired = fv2.construct_paired_msa(
            data=data,
            random=random,
            max_seqs=max_seqs_batch,
            random_subset=msa_sampling,
        )
        msa, deletion, paired = msa.transpose(1, 0), deletion.transpose(1, 0), paired.transpose(1, 0)
        assert torch.all(msa >= 0) and torch.all(msa < fv2.const.num_tokens)

        n_seqs, n_res = msa.shape
        profile_sum = torch.zeros((n_res, fv2.const.num_tokens), dtype=torch.float32)
        for r0 in range(0, n_seqs, 256):
            r1 = min(r0 + 256, n_seqs)
            profile_sum.add_(fv2.one_hot(msa[r0:r1], num_classes=fv2.const.num_tokens).sum(dim=0).float())
        profile = profile_sum / float(n_seqs)

        msa_u8 = msa.to(torch.uint8)
        del msa
        paired = paired.to(torch.uint8)
        msa_mask = torch.ones((n_seqs, n_res), dtype=torch.uint8)
        has_deletion = deletion > 0
        deletion = np.pi / 2 * np.arctan(deletion / 3)
        deletion_mean = deletion.mean(axis=0)

        if pad_to_max_seqs:
            pad_len = max_seqs - msa_u8.shape[0]
            if pad_len > 0:
                msa_u8 = fv2.pad_dim(msa_u8, 0, pad_len, fv2.const.token_ids["-"])
                paired = fv2.pad_dim(paired, 0, pad_len)
                msa_mask = fv2.pad_dim(msa_mask, 0, pad_len)
                has_deletion = fv2.pad_dim(has_deletion, 0, pad_len)
                deletion = fv2.pad_dim(deletion, 0, pad_len)

        if max_tokens is not None:
            pad_len = max_tokens - msa_u8.shape[1]
            if pad_len > 0:
                msa_u8 = fv2.pad_dim(msa_u8, 1, pad_len, fv2.const.token_ids["-"])
                paired = fv2.pad_dim(paired, 1, pad_len)
                msa_mask = fv2.pad_dim(msa_mask, 1, pad_len)
                has_deletion = fv2.pad_dim(has_deletion, 1, pad_len)
                deletion = fv2.pad_dim(deletion, 1, pad_len)
                profile = fv2.pad_dim(profile, 0, pad_len)
                deletion_mean = fv2.pad_dim(deletion_mean, 0, pad_len)

        if affinity:
            return {"deletion_mean_affinity": deletion_mean, "profile_affinity": profile}
        return {
            "msa": msa_u8,
            "msa_paired": paired,
            "deletion_value": deletion,
            "has_deletion": has_deletion,
            "deletion_mean": deletion_mean,
            "profile": profile,
            "msa_mask": msa_mask,
        }

    with (
        patch.object(fv2, "process_token_features", compact_token_features),
        patch.object(fv2, "process_atom_features", compact_atom_features),
        patch.object(fv2, "process_msa_features", compact_msa_features),
    ):
        yield
