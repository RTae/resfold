#!/usr/bin/env python3
"""Profile official AF3 stages and full forwards with XLA allocator counters.

Random parameters measure shape/memory only; --model-dir loads released weights.
Isolated JIT stages can change fusion and buffer lifetimes. Keep XLA in-use
peaks, compiler plans and NVML process readings distinct. A fit does not prove
finite coordinates, and exit 3 bounds memory only with a memory failure class.
Real batches retain their format, bucket, revision and feature digests.
Commands, preparation and configuration overrides are in README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import dataclasses
import datetime as dt
import hashlib
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, NoReturn

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import zstandard
from absl import flags as absl_flags
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation as data_featurisation
from alphafold3.model import feat_batch
from alphafold3.model import model as af3_model
from alphafold3.model import params as af3_params
from alphafold3.model.components import mapping, utils
from alphafold3.model.network import confidence_head, distogram_head
from alphafold3.model.network import evoformer as evoformer_network
from alphafold3.model.network import featurization as model_featurization
from alphafold3.model.network import modules as network_modules
from alphafold3.model.pipeline import pipeline as feature_pipeline

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# Fixed, so the synthetic MSA's content does not change with --seed.
_SYNTHETIC_MSA_SEED = 20260924
# The stock runner's --max_template_date default (run_alphafold.py:302-304),
# which it passes on as ref_max_modified_date (run_alphafold.py:1000, :1077).
# It lets a CCD ligand without an RDKit conformer or ideal coordinates use the
# CCD model coordinates (features.py:1522-1534).  None fails that comparison.
_REF_MAX_MODIFIED_DATE = dt.date(2021, 9, 30)


def _tree_block_until_ready(tree: Any) -> Any:
  return jax.tree.map(
      lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
      tree,
  )


def _tree_nbytes(tree: Any) -> int:
  total = 0
  for leaf in jax.tree.leaves(tree):
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
      total += int(np.prod(leaf.shape, dtype=np.int64)) * np.dtype(
          leaf.dtype
      ).itemsize
  return total


def _tree_shapes(tree: Any) -> list[dict[str, Any]]:
  result = []
  for leaf in jax.tree.leaves(tree):
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
      result.append({
          "shape": [int(x) for x in leaf.shape],
          "dtype": str(leaf.dtype),
      })
  return result


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
  tmp.replace(path)


def _synthetic_unpaired_msa(query: str, depth: int) -> str:
  """An A3M of ``depth`` rows for the synthetic chain, with the query first.

  Depth 1 gives the empty string, which AF3 reads as the query alone
  (msa.py:108-110).  That is note 1's input, so its caches stay the same.  AF3
  keeps a user MSA row for row (deduplicate=False, features.py:507-512), so
  every row here reaches the crop.  A synthetic row substitutes about 30% of
  the query's residues and gaps about 5%.  It holds no insertion, so the
  deletion features stay zero.  Only the row count matters for memory.  The
  rows do not follow --seed: seeds 1, 2 and 3 of one input read one alignment,
  as they would with a real MSA.
  """
  if depth <= 1:
    return ""
  rng = np.random.default_rng(_SYNTHETIC_MSA_SEED)
  residues = np.frombuffer(AMINO_ACIDS.encode("ascii"), dtype=np.uint8)
  query_codes = np.frombuffer(query.encode("ascii"), dtype=np.uint8)
  lines = [">query", query]
  # Blocks of about 16 M residues bound the host memory of a deep, long MSA.
  block = max(1, (1 << 24) // len(query))
  row = 1
  while row < depth:
    rows = np.tile(query_codes, (min(block, depth - row), 1))
    draw = rng.random(rows.shape, dtype=np.float32)
    substitute = draw < 0.30
    rows[substitute] = rng.choice(residues, size=int(substitute.sum()))
    rows[draw >= 0.95] = ord("-")
    for codes in rows:
      lines.append(f">synthetic_{row}")
      lines.append(codes.tobytes().decode("ascii"))
      row += 1
  return "\n".join(lines) + "\n"


def _make_fold_input(
    seq_len: int, seed: int, msa_depth: int = 1
) -> folding_input.Input:
  sequence = "".join(AMINO_ACIDS[i % len(AMINO_ACIDS)] for i in range(seq_len))
  payload = {
      "name": f"af3-memory-n{seq_len}",
      "sequences": [{
          "protein": {
              "id": "A",
              "sequence": sequence,
              # An empty unpairedMsa is the query alone, and --msa-depth above
              # 1 fills it with synthetic rows.  One chain is never paired
              # (features.py:447-448), so pairedMsa stays empty.  An empty list
              # suppresses template search and leaves only blank slots.
              "unpairedMsa": _synthetic_unpaired_msa(sequence, msa_depth),
              "pairedMsa": "",
              "templates": [],
          }
      }],
      "modelSeeds": [seed],
      "dialect": "alphafold3",
      "version": 4,
  }
  return folding_input.Input.from_json(json.dumps(payload))


def _a3m_rows(a3m: str | None) -> int | None:
  """Rows of one A3M.  An empty A3M is the query alone (msa.py:108-110)."""
  if a3m is None:
    return None
  return max(1, sum(1 for line in a3m.splitlines() if line.startswith(">")))


def _chain_summary(chain: Any) -> dict[str, Any]:
  """What one chain of the input holds, for the cache and the output JSON."""
  if isinstance(chain, folding_input.Ligand):
    return {
        "id": chain.id,
        "type": "ligand",
        "ccd_ids": list(chain.ccd_ids) if chain.ccd_ids else None,
        "smiles": chain.smiles,
    }
  if isinstance(chain, folding_input.ProteinChain):
    return {
        "id": chain.id,
        "type": "protein",
        "residues": len(chain.sequence),
        "unpaired_msa_rows": _a3m_rows(chain.unpaired_msa),
        "paired_msa_rows": _a3m_rows(chain.paired_msa),
        "templates": len(chain.templates or ()),
    }
  if isinstance(chain, folding_input.RnaChain):
    return {
        "id": chain.id,
        "type": "rna",
        "residues": len(chain.sequence),
        "unpaired_msa_rows": _a3m_rows(chain.unpaired_msa),
    }
  return {"id": chain.id, "type": "dna", "residues": len(chain.sequence)}


def _load_fold_input_json(
    path: str, seed: int
) -> tuple[folding_input.Input, dict[str, Any]]:
  """Read one AF3 input JSON as the stock runner does, with one seed.

  Relative MSA and template paths resolve against the JSON's own directory
  (folding_input.py:74-78), whatever the working directory.  The path keeps
  its symlinks, as in the stock loader (folding_input.py:1545).  So a linked
  JSON reads the MSA files beside the link, as run_alphafold.py does.  The
  harness runs no MSA or template search, so each protein chain must set its
  unpaired MSA, its paired MSA, and its templates, as validate_fold_input
  requires (featurisation.py:33-44).  Give "templates": [] for blank slots.
  The batch holds one seed, so --seed replaces the JSON's modelSeeds.
  """
  json_path = Path(path).absolute()
  text = json_path.read_text()
  if not isinstance(json.loads(text), dict):
    raise ValueError(
        f"{json_path} must hold one job in the alphafold3 dialect, not a list"
    )
  loaded = folding_input.Input.from_json(text, json_path=json_path)
  data_featurisation.validate_fold_input(loaded)
  # The digest covers the content, MSAs and templates included, so an edited
  # MSA file gets a new cache.  Its seed is fixed, because the name carries
  # --seed on its own.
  digest = hashlib.sha256(
      dataclasses.replace(loaded, rng_seeds=[0]).to_json().encode()
  ).hexdigest()
  # A dot would cut the status name at _status_path's split.
  name = loaded.sanitised_name().replace(".", "-")
  info = {
      "source": "fold_input_json",
      "target": f"{name}-{digest[:12]}",
      "fold_input_json": str(json_path),
      "fold_input_sha256": digest,
      "json_name": loaded.name,
      "json_model_seeds": [int(s) for s in loaded.rng_seeds],
  }
  return dataclasses.replace(loaded, rng_seeds=[seed]), info


def _stock_padding() -> tuple[int, int]:
  """The stock featuriser's MSA rows and template slots (pipeline.py:146-149)."""
  stock = feature_pipeline.WholePdbPipeline.Config()
  return stock.msa_crop_size, stock.max_templates


def _feature_padding(args: argparse.Namespace) -> tuple[int, int]:
  """The MSA rows and template slots the batch is padded to.

  These set msa_crop_size and max_templates (pipeline.py:143-151), which pad
  the MSA and template features (pipeline.py:286-292).  The official profile
  is the stock featuriser, so it keeps 16384 and 4.  The comparison profile
  holds one row and one slot by default, as in note 1.  A JSON input keeps
  the stock crop, or crops to --msa-depth when it is given.

  One chain also gets one paired row, the query alone (features.py:497-518).
  A crop of C allows C // 2 paired rows (features.py:549, msa_pairing.py:272-
  284), and the paired rows come first (merging_features.py:95).  So a
  synthetic MSA of D > 1 rows makes D + 1 rows: the query twice, then the
  D - 1 synthetic rows.  The comparison crop is D + 1, so the batch holds
  every requested row.  The official crop holds the same D + 1 rows for D up
  to 16383.  Depth 1 keeps a crop of 1, which allows no paired row and holds
  the query once, as in note 1.
  """
  stock_rows, stock_templates = _stock_padding()
  if args.feature_profile == "official":
    return stock_rows, stock_templates
  if args.fold_input_json is None and args.msa_depth is not None:
    rows = args.msa_depth + 1 if args.msa_depth > 1 else 1
  elif args.msa_depth is not None:
    rows = args.msa_depth
  elif args.fold_input_json is not None:
    rows = stock_rows
  else:
    rows = 1
  return rows, 1 if args.templates is None else args.templates


def _is_default_input(args: argparse.Namespace) -> bool:
  """True for note 1's input, whose cache keeps its old name."""
  default_templates = (
      _stock_padding()[1] if args.feature_profile == "official" else 1
  )
  return (
      args.fold_input_json is None
      and args.msa_depth in (None, 1)
      and args.templates in (None, default_templates)
      and args.seed == 1
  )


def _cache_name(args: argparse.Namespace, target: str) -> str:
  """The batch-cache file name, unique for each input.

  The default input keeps the name that the length-ceiling gate and note 1
  use.  Any other name holds the target, the MSA rows, the template slots, the
  profile, the padded length, the seed, and the AF3 revision.  The MSA part is
  the depth of the synthetic MSA, or the crop for a JSON input, whose own
  depth the digest in the target covers.
  """
  revision = args.af3_revision[:12]
  if _is_default_input(args):
    return f"query_only_{args.feature_profile}_n{args.seq_len}_{revision}.pkl.zst"
  rows, templates = _feature_padding(args)
  if args.fold_input_json is None:
    rows = args.msa_depth or 1
  return (
      f"{target}_msa{rows}_tmpl{templates}_{args.feature_profile}"
      f"_n{args.seq_len}_s{args.seed}_{revision}.pkl.zst"
  )


def _names_directory(batch_cache: str) -> bool:
  """True when --batch-cache is a directory for _cache_name's file."""
  return Path(batch_cache).is_dir() or batch_cache.endswith(("/", os.sep))


def _resolve_input(
    args: argparse.Namespace,
) -> tuple[folding_input.Input | None, dict[str, Any]]:
  """Name the input and point args.batch_cache at its file.

  A directory, or a path that ends with a separator, gets the name from
  _cache_name.  A file path must already carry that name unless the input is
  the default one.  The loaded JSON input is returned for prepare.  The
  synthetic chain is built in prepare, so it returns None.
  """
  if args.fold_input_json is None:
    fold_input = None
    info: dict[str, Any] = {"source": "synthetic", "target": "synthetic"}
  else:
    fold_input, info = _load_fold_input_json(args.fold_input_json, args.seed)
  name = _cache_name(args, info["target"])
  given = Path(args.batch_cache)
  if _names_directory(args.batch_cache):
    args.batch_cache = str(given / name)
  elif not _is_default_input(args) and given.name != name:
    raise ValueError(
        f"--batch-cache for this input must be named {name}, so that two "
        "inputs never share a cache; or pass its directory"
    )
  args.cache_name = name
  info["cache_name"] = name
  return fold_input, info


def prepare_batch(
    args: argparse.Namespace,
    fold_input: folding_input.Input | None,
    input_info: dict[str, Any],
) -> None:
  """Build and cache a deterministic official AF3 batch."""
  if jax.default_backend() != "cpu":
    raise RuntimeError(
        "prepare must run with JAX_PLATFORMS=cpu; do not occupy a GPU for it"
    )
  cache_path = Path(args.batch_cache)
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  if fold_input is None:
    fold_input = _make_fold_input(args.seq_len, args.seed, args.msa_depth or 1)
  msa_rows, template_slots = _feature_padding(args)
  started = time.perf_counter()
  # As the stock runner builds it (run_alphafold.py:585), so a ligand from the
  # input's userCCD or userCCDPath is found.  The synthetic input has none.
  ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
  if args.feature_profile == "official":
    # This is precisely the stock inference featuriser.  Even an empty MSA and
    # template list are padded to its defaults: MSA 16384 and templates 4.
    examples = data_featurisation.featurise_input(
        fold_input=fold_input,
        ccd=ccd,
        buckets=(args.seq_len,),
        ref_max_modified_date=_REF_MAX_MODIFIED_DATE,
        verbose=True,
    )
  else:
    # Note 1's comparison holds one MSA row and one blank template slot, as the
    # local PyTorch experiments do, with official AF3's 24 atom slots/token.
    # --msa-depth and --templates raise the rows and the slots.
    pipeline = feature_pipeline.WholePdbPipeline(
        config=feature_pipeline.WholePdbPipeline.Config(
            buckets=[args.seq_len],
            msa_crop_size=msa_rows,
            max_templates=template_slots,
            max_atoms_per_token=24,
            average_num_atoms_per_token=24,
            ref_max_modified_date=_REF_MAX_MODIFIED_DATE,
        )
    )
    examples = [
        pipeline.process_item(
            fold_input=fold_input,
            ccd=ccd,
            random_state=np.random.RandomState(args.seed),
            random_seed=args.seed,
        )
    ]
  if len(examples) != 1:
    raise RuntimeError(f"expected one seed/batch, got {len(examples)}")
  # The official runner applies the same filter immediately before device_put.
  batch = utils.remove_invalidly_typed_feats(examples[0])
  batch_obj = feat_batch.Batch.from_data_dict(batch)
  num_tokens = int(np.sum(batch_obj.token_features.mask))
  if batch_obj.num_res != args.seq_len:
    # AF3 makes a larger bucket instead of failing (pipeline.py:58-69).
    raise ValueError(
        f"the input has {num_tokens} tokens, more than --seq-len "
        f"{args.seq_len}; pass --seq-len {num_tokens} or larger"
    )
  input_info = {
      **input_info,
      "msa_depth_requested": args.msa_depth,
      "msa_crop_size": msa_rows,
      "max_templates": template_slots,
      "num_tokens": num_tokens,
      "num_atoms": int(np.sum(batch_obj.predicted_structure_info.atom_mask)),
      "msa_rows_in_batch": int(batch_obj.msa.num_alignments),
      "template_slots_in_batch": int(batch_obj.templates.aatype.shape[0]),
      "chains": [_chain_summary(chain) for chain in fold_input.chains],
  }
  payload = {
      "format_version": 1,
      "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
      "af3_revision": args.af3_revision,
      "seq_len": args.seq_len,
      "seed": args.seed,
      "feature_profile": args.feature_profile,
      "batch_input": input_info,
      "feature_shapes": {
          key: [int(x) for x in value.shape] for key, value in batch.items()
      },
      "batch": batch,
  }
  tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
  with zstandard.open(tmp, "wb") as handle:
    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
  tmp.replace(cache_path)
  elapsed = time.perf_counter() - started
  print(
      json.dumps(
          {
              "batch_cache": str(cache_path),
              "batch_bytes": _tree_nbytes(batch),
              "batch_input": {
                  key: value
                  for key, value in input_info.items()
                  if key != "chains"
              },
              "feature_count": len(batch),
              "feature_profile": args.feature_profile,
              "prepare_seconds": elapsed,
              "seq_len": args.seq_len,
          },
          indent=2,
          sort_keys=True,
      )
  )


def _load_batch(
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """The cached batch, and what prepare recorded about its input."""
  cache_path = Path(args.batch_cache)
  with zstandard.open(cache_path, "rb") as handle:
    payload = pickle.load(handle)
  if payload.get("format_version") != 1:
    raise ValueError(f"unsupported cache format in {cache_path}")
  if payload.get("seq_len") != args.seq_len:
    raise ValueError(
        f"cache N={payload.get('seq_len')} does not match --seq-len={args.seq_len}"
    )
  if payload.get("feature_profile") != args.feature_profile:
    raise ValueError(
        f"cache profile={payload.get('feature_profile')} does not match "
        f"--feature-profile={args.feature_profile}"
    )
  if payload.get("af3_revision") != args.af3_revision:
    raise ValueError(
        "cached batch was made by AF3 revision "
        f"{payload.get('af3_revision')}, current revision is {args.af3_revision}"
    )
  batch = payload["batch"]
  if args.feature_profile == "fold_input":
    # A real complex from prep_target.py featurise.  Its file name and its
    # padding are the official featuriser's, so the synthetic checks below do
    # not apply.  The batch was featurised once, and both programs read it.
    missing = [key for key in ("name", "features_sha256", "fold_input_sha256")
               if not payload.get(key)]
    if missing:
      raise ValueError(
          f"{cache_path} is not a batch of prep_target.py featurise: it has "
          f"no {', '.join(missing)}"
      )
    return batch, {
        "source": "fold_input",
        "target": payload["name"],
        "name": payload["name"],
        "cache_name": None,
        "seed": payload.get("seed"),
        "num_tokens": payload.get("num_tokens"),
        "fold_input": payload.get("fold_input"),
        "features_sha256": payload["features_sha256"],
        "fold_input_sha256": payload["fold_input_sha256"],
        "msa_rows_in_batch": int(np.asarray(batch["msa"]).shape[0]) if "msa" in batch else None,
    }
  # A cache made before prepare recorded its input holds note 1's input.
  batch_input = payload.get("batch_input") or {
      "source": "synthetic",
      "target": "synthetic",
      "cache_name": None,
      "msa_rows_in_batch": int(batch["num_alignments"]),
      "template_slots_in_batch": int(batch["template_aatype"].shape[0]),
  }
  # The input flags must name the input the cache holds.  Without them they
  # name note 1's input, so a cache of another input needs its own flags,
  # whatever its file is called.  Only a cache made before prepare recorded
  # its name (cache_name None) is taken as note 1's input unchecked.
  cached_name = batch_input.get("cache_name")
  if _is_default_input(args):
    if cached_name not in (None, args.cache_name):
      raise ValueError(
          f"{cache_path} holds input {cached_name}; pass its input flags"
      )
  elif cached_name != args.cache_name:
    raise ValueError(
        f"{cache_path} holds input {cached_name}, but the input flags name "
        f"{args.cache_name}"
    )
  # The name does not change with the padding rules, so a cache made before a
  # rule changed is caught here.
  expected_rows, expected_slots = _feature_padding(args)
  for key, expected in (("msa_crop_size", expected_rows),
                        ("max_templates", expected_slots)):
    if key in batch_input and batch_input[key] != expected:
      raise ValueError(
          f"{cache_path} was padded with {key}={batch_input[key]}, but this "
          f"harness pads the input to {expected}; run prepare again"
      )
  return batch, batch_input


def _make_config(args: argparse.Namespace) -> af3_model.Model.Config:
  config = af3_model.Model.Config()
  config.global_config.flash_attention_implementation = args.flash_attention
  config.num_recycles = args.recycles
  config.heads.diffusion.eval.num_samples = args.samples
  config.heads.diffusion.eval.steps = args.steps
  if args.config_overrides:
    _apply_config_overrides(config, args.config_overrides)
  return config


# The model settings that --config-overrides may set, by their path under Model.Config.  Each one
# splits a computation over rows of the pair grid into a loop over shards (mapping.sharded_apply,
# mapping.py:106-223), which lowers the memory of the intermediate tensors and costs speed.  None
# changes the function the model computes.  A different shard can change a matrix product's shape
# and so its kernel and its rounding.  DeepMind calls its A100 40 GB shard setting "numerically
# accurate" (docs/performance.md:207-234).  The value names where the model reads the setting.
_MEMORY_OVERRIDES = {
    # (bound, rows) pairs: the first pair whose bound is None or >= N gives the rows (modules.py:36-47)
    "global_config.pair_transition_shard_spec":
        ("shard_spec", "network/modules.py:504-510 and :624-630, every pair transition"),
    "global_config.pair_attention_chunk_size":
        ("shard_spec", "network/modules.py:232-245, every pair (triangle) attention"),
    # rows of the outer-product-mean output per shard, in the 4 MSA-stack blocks
    "evoformer.msa_stack.outer_product_mean.chunk_size":
        ("rows", "network/modules.py:401-415, the outer product mean"),
}


def _plain(value: Any) -> Any:
  """A config value as JSON: tuples become lists."""
  if isinstance(value, (tuple, list)):
    return [_plain(v) for v in value]
  return value


def _positive_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _check_override(path: str, kind: str, value: Any) -> Any:
  """The override as the config holds it, or ValueError."""
  if kind == "rows":
    if not _positive_int(value):
      raise ValueError(f"{path} must be a positive integer, not {value!r}")
    return value
  # a shard spec: (bound, rows) pairs, with ascending bounds and None only as the last bound
  if not isinstance(value, (list, tuple)) or not value:
    raise ValueError(f"{path} must be a non-empty list of [bound, rows] pairs")
  pairs = []
  for i, pair in enumerate(value):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
      raise ValueError(f"{path}[{i}] must be a [bound, rows] pair, not {pair!r}")
    bound, rows = pair
    if bound is not None and not _positive_int(bound):
      raise ValueError(f"{path}[{i}]: the bound must be a positive integer or null")
    if bound is None and i != len(value) - 1:
      raise ValueError(f"{path}[{i}]: only the last pair may have the bound null")
    if rows is not None and not _positive_int(rows):
      raise ValueError(f"{path}[{i}]: the rows must be a positive integer or null")
    if pairs and bound is not None and bound <= pairs[-1][0]:
      raise ValueError(f"{path}: the bounds must increase")
    pairs.append((bound, rows))
  return tuple(pairs)


def _apply_config_overrides(
    config: af3_model.Model.Config, overrides: Mapping[str, Any]
) -> None:
  """Set each override on the built config.  Only the settings of _MEMORY_OVERRIDES are allowed."""
  for path, value in overrides.items():
    if path not in _MEMORY_OVERRIDES:
      raise ValueError(
          f"--config-overrides: {path!r} is not a memory setting; allowed: "
          f"{sorted(_MEMORY_OVERRIDES)}"
      )
    kind, _ = _MEMORY_OVERRIDES[path]
    *parents, leaf = path.split(".")
    target = config
    for name in parents:
      target = getattr(target, name)
    if leaf not in {f.name for f in dataclasses.fields(target)}:
      raise ValueError(f"--config-overrides: {type(target).__name__} has no field {leaf!r}")
    setattr(target, leaf, _check_override(path, kind, value))


def _memory_settings(config: af3_model.Model.Config, num_res: int) -> dict[str, Any]:
  """The memory settings as the built config holds them, and the rows they give at num_res.

  The rows come from the model's own get_shard_size (modules.py:36-47).  None means one shard.
  """
  g = config.global_config
  return {
      "num_res": num_res,
      "pair_transition_shard_spec": _plain(g.pair_transition_shard_spec),
      "pair_transition_shard_rows": network_modules.get_shard_size(
          num_res, g.pair_transition_shard_spec
      ),
      "pair_attention_chunk_size": _plain(g.pair_attention_chunk_size),
      "pair_attention_chunk_rows": network_modules.get_shard_size(
          num_res, g.pair_attention_chunk_size
      ),
      "outer_product_mean_chunk_rows": (
          config.evoformer.msa_stack.outer_product_mean.chunk_size
      ),
      "flash_attention_implementation": g.flash_attention_implementation,
      # True by default in every stack.  False would leave the pair transition in one shard.
      "shard_transition_blocks": {
          "trunk_pairformer": config.evoformer.pairformer.shard_transition_blocks,
          "msa_stack": config.evoformer.msa_stack.shard_transition_blocks,
          "template_stack": config.evoformer.template.template_stack.shard_transition_blocks,
          "confidence_pairformer": (
              config.heads.confidence.pairformer.shard_transition_blocks
          ),
      },
  }


@contextlib.contextmanager
def _record_sharded_apply(record: dict[str, int]) -> Iterator[dict[str, int]]:
  """Count the shard sizes that the traced model passes to mapping.sharded_apply, by call site.

  Every shard and chunk setting reaches XLA through sharded_apply: directly for the pair
  transitions (modules.py:504-510, :624-630), through inference_subbatch for the pair attention
  and the outer product mean (mapping.py:226-256), and through sharded_map for the confidence
  head (model.py:328).  mapping.py calls its own global name, so replacing the module attribute
  catches all of them.  The wrapper only counts: it calls the original with the same arguments.
  The site is the first caller outside mapping.py.  A count is a traced call, not a loop trip:
  a layer stack traces its body once, and eval_shape inside sharded_apply traces again.
  """
  original = mapping.sharded_apply

  def recording(fun, shard_size=1, *args, **kwargs):
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") == mapping.__name__:
      frame = frame.f_back
    site = (
        "unknown"
        if frame is None
        else f"{frame.f_globals.get('__name__')}:{frame.f_lineno}"
    )
    key = f"{site} shard_size={shard_size}"
    record[key] = record.get(key, 0) + 1
    return original(fun, shard_size, *args, **kwargs)

  mapping.sharded_apply = recording
  try:
    yield record
  finally:
    mapping.sharded_apply = original


# ProfileModel.__call__ adapts google-deepmind/alphafold3 model.py, Copyright
# 2024 DeepMind Technologies Limited, under that repository's Apache-2.0
# license. The profiling-only additions are named scopes and stage returns.
class ProfileModel(af3_model.Model):
  """Official Model.__call__ split at phase boundaries, with the same scopes.

  The body below is intentionally kept line-for-line close to the official
  implementation.  Instantiating it as ``name='diffuser'`` and constructing
  ``self.diffusion_module`` in the inherited constructor preserves the model's
  Haiku parameter names.  The only additions are named XLA scopes and the two
  early returns used to compile a phase in isolation.
  """

  def __call__(
      self,
      batch_dict: Mapping[str, jax.Array],
      key: jax.Array | None = None,
      *,
      stage: str = "full",
      supplied_embeddings: Mapping[str, jax.Array] | None = None,
  ) -> af3_model.ModelResult:
    if key is None:
      key = hk.next_rng_key()
    batch = feat_batch.Batch.from_data_dict(batch_dict)

    if supplied_embeddings is None:
      with jax.named_scope("af3_profile/trunk"):
        embedding_module = evoformer_network.Evoformer(
            self.config.evoformer, self.global_config
        )
        target_feat = af3_model.create_target_feat_embedding(
            batch=batch,
            config=embedding_module.config,
            global_config=self.global_config,
        )

        def recycle_body(_, state):
          previous, recycle_key = state
          recycle_key, subkey = jax.random.split(recycle_key)
          embeddings = embedding_module(
              batch=batch,
              prev=previous,
              target_feat=target_feat,
              key=subkey,
          )
          embeddings["pair"] = embeddings["pair"].astype(jnp.float32)
          embeddings["single"] = embeddings["single"].astype(jnp.float32)
          return embeddings, recycle_key

        num_res = batch.num_res
        embeddings = {
            "pair": jnp.zeros(
                [num_res, num_res, self.config.evoformer.pair_channel],
                dtype=jnp.float32,
            ),
            "single": jnp.zeros(
                [num_res, self.config.evoformer.seq_channel],
                dtype=jnp.float32,
            ),
            "target_feat": target_feat,
        }
        if hk.running_init():
          embeddings, _ = recycle_body(None, (embeddings, key))
        else:
          # Official AF3 defines num_recycles as additional passes, hence +1.
          embeddings, _ = hk.fori_loop(
              0,
              self.config.num_recycles + 1,
              recycle_body,
              (embeddings, key),
          )
      if stage == "trunk":
        return embeddings
    else:
      embeddings = supplied_embeddings

    with jax.named_scope("af3_profile/diffusion"):
      samples = self._sample_diffusion(
          batch,
          embeddings,
          sample_config=self.config.heads.diffusion.eval,
      )
    if stage == "diffusion":
      return samples

    with jax.named_scope("af3_profile/confidence"):
      confidence_output = mapping.sharded_map(
          lambda dense_atom_positions: confidence_head.ConfidenceHead(
              self.config.heads.confidence, self.global_config
          )(
              dense_atom_positions=dense_atom_positions,
              embeddings=embeddings,
              seq_mask=batch.token_features.mask,
              token_atoms_to_pseudo_beta=(
                  batch.pseudo_beta_info.token_atoms_to_pseudo_beta
              ),
              asym_id=batch.token_features.asym_id,
          ),
          in_axes=0,
      )(samples["atom_positions"])

    with jax.named_scope("af3_profile/distogram"):
      distogram = distogram_head.DistogramHead(
          self.config.heads.distogram, self.global_config
      )(
          batch,
          embeddings,
          return_distogram=self.config.return_distogram,
      )

    output = {
        "diffusion_samples": samples,
        "distogram": distogram,
        **confidence_output,
    }
    if self.config.return_embeddings:
      output["single_embeddings"] = embeddings["single"]
      output["pair_embeddings"] = embeddings["pair"]
    return output


def _transformed_stage(
    stage: str, config: af3_model.Model.Config
) -> tuple[hk.Transformed, Callable[[dict[str, np.ndarray]], tuple[Any, ...]]]:
  if stage == "trunk":
    return (
        hk.transform(
            lambda batch: ProfileModel(config, name="diffuser")(
                batch, stage="trunk"
            )
        ),
        lambda _: (),
    )
  if stage == "diffusion":
    return (
        hk.transform(
            lambda batch, embeddings: ProfileModel(
                config, name="diffuser"
            )(
                batch,
                stage="diffusion",
                supplied_embeddings=embeddings,
            )
        ),
        lambda batch: (_random_embeddings(batch, config, seed=1701),),
    )
  if stage == "full":
    return (
        hk.transform(
            lambda batch: ProfileModel(config, name="diffuser")(
                batch, stage="full"
            )
        ),
        lambda _: (),
    )
  raise ValueError(f"unknown stage: {stage}")


def _random_embeddings(
    batch_dict: Mapping[str, np.ndarray],
    config: af3_model.Model.Config,
    seed: int,
) -> dict[str, np.ndarray]:
  batch = feat_batch.Batch.from_data_dict(batch_dict)
  # Derive the target dimension from official feature construction, instead of
  # baking the current value (447) into the harness.
  with jax.default_device(jax.local_devices(backend="cpu")[0]):
    raw_target = jax.eval_shape(
        lambda b: model_featurization.create_target_feat(
            feat_batch.Batch.from_data_dict(b),
            append_per_atom_features=False,
        ),
        batch_dict,
    )
  target_dim = (
      raw_target.shape[-1]
      + config.evoformer.per_atom_conditioning.per_token_channels
  )
  rng = np.random.default_rng(seed)
  n = batch.num_res
  return {
      "pair": rng.uniform(
          -1.0, 1.0, size=(n, n, config.evoformer.pair_channel)
      ).astype(np.float32),
      "single": rng.uniform(
          -1.0, 1.0, size=(n, config.evoformer.seq_channel)
      ).astype(np.float32),
      "target_feat": rng.uniform(-1.0, 1.0, size=(n, target_dim)).astype(
          jnp.bfloat16
          if config.global_config.bfloat16 == "all"
          else np.float32
      ),
  }


def _random_array(spec: jax.ShapeDtypeStruct, rng: np.random.Generator):
  dtype = np.dtype(spec.dtype)
  if np.issubdtype(dtype, np.floating) or str(dtype) == "bfloat16":
    value = rng.random(spec.shape, dtype=np.float32)
    value *= 2.0
    value -= 1.0
    return value.astype(spec.dtype)
  if np.issubdtype(dtype, np.integer):
    return rng.integers(0, 7, size=spec.shape, dtype=dtype)
  if np.issubdtype(dtype, np.bool_):
    return rng.integers(0, 2, size=spec.shape, dtype=np.int8).astype(bool)
  raise TypeError(f"cannot materialise random parameter with dtype {spec.dtype}")


def _materialise_random_params(shape_tree: hk.Params, seed: int) -> hk.Params:
  """Turn an eval_shape parameter tree into nonzero host arrays."""
  leaves, treedef = jax.tree.flatten(shape_tree)
  rng = np.random.default_rng(seed)
  arrays = [_random_array(spec, rng) for spec in leaves]
  return jax.tree.unflatten(treedef, arrays)


def _load_released_params(
    model_dir: str, shape_tree: hk.Params
) -> tuple[hk.Params, dict[str, Any]]:
  """Load DeepMind's released weights as host arrays, as the stock runner reads them.

  The stock runner passes the stored arrays unchanged (run_alphafold.py:473-475), so this keeps
  their stored dtypes. Every leaf the model expects must exist with the same shape. A dtype that
  differs from the model's own init is recorded, because it can change the compiled program.
  """
  files, compressed = af3_params.select_model_files(model_dir)
  loaded: dict[str, dict[str, np.ndarray]] = {}
  with af3_params.open_for_reading(files, compressed) as stream:
    for scope, name, arr in af3_params.read_records(stream):
      if scope == "__meta__":                  # an identifier, not a model input
        continue
      loaded.setdefault(scope, {})[name] = arr
  expected = {(scope, name): spec for scope, leaves in shape_tree.items()
              for name, spec in leaves.items()}
  found = {(scope, name): arr for scope, leaves in loaded.items()
           for name, arr in leaves.items()}
  missing = sorted(set(expected) - set(found))
  extra = sorted(set(found) - set(expected))
  wrong_shape = sorted(k for k in set(expected) & set(found)
                       if tuple(expected[k].shape) != tuple(found[k].shape))
  if missing or extra or wrong_shape:
    raise ValueError(
        f"released weights do not fit the model: {len(missing)} missing, {len(extra)} extra, "
        f"{len(wrong_shape)} with another shape; first: {(missing + extra + wrong_shape)[:3]}"
    )
  dtype_changes: dict[str, int] = {}
  for k, spec in expected.items():
    if np.dtype(found[k].dtype) != np.dtype(spec.dtype):
      pair = f"{np.dtype(spec.dtype)} -> {np.dtype(found[k].dtype)}"
      dtype_changes[pair] = dtype_changes.get(pair, 0) + 1
  report = {
      "files": [str(f) for f in files],
      "leaves": len(found),
      "stored_dtypes": sorted({str(np.dtype(a.dtype)) for a in found.values()}),
      "dtype_changes_from_init": dtype_changes,
  }
  return loaded, report


def _memory_analysis(compiled: Any) -> dict[str, int] | None:
  stats = compiled.memory_analysis()
  if stats is None:
    return None
  names = (
      "generated_code_size_in_bytes",
      "argument_size_in_bytes",
      "output_size_in_bytes",
      "alias_size_in_bytes",
      "temp_size_in_bytes",
      "host_generated_code_size_in_bytes",
      "host_argument_size_in_bytes",
      "host_output_size_in_bytes",
      "host_alias_size_in_bytes",
      "host_temp_size_in_bytes",
  )
  result = {
      name: int(getattr(stats, name))
      for name in names
      if getattr(stats, name, None) is not None
  }
  if all(
      key in result
      for key in (
          "argument_size_in_bytes",
          "output_size_in_bytes",
          "alias_size_in_bytes",
          "temp_size_in_bytes",
      )
  ):
    result["estimated_peak_bytes"] = (
        result["argument_size_in_bytes"]
        + result["output_size_in_bytes"]
        - result["alias_size_in_bytes"]
        + result["temp_size_in_bytes"]
    )
  return result


def _process_hbm_mib(pid: int) -> float | None:
  try:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
  except (FileNotFoundError, subprocess.SubprocessError):
    return None
  used = []
  for line in output.splitlines():
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 2:
      continue
    try:
      row_pid, row_used = int(fields[0]), float(fields[1])
    except ValueError:
      continue
    if row_pid == pid:
      used.append(row_used)
  return sum(used) if used else None


class HbmSampler:
  """Sample this process's NVML-accounted HBM from a background thread."""

  def __init__(self, interval_seconds: float):
    self._interval = interval_seconds
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self.samples: list[tuple[float, float]] = []

  def start(self) -> None:
    origin = time.perf_counter()

    def poll() -> None:
      while not self._stop.is_set():
        value = _process_hbm_mib(os.getpid())
        if value is not None:
          self.samples.append((time.perf_counter() - origin, value))
        self._stop.wait(self._interval)

    self._thread = threading.Thread(target=poll, name="nvml-sampler", daemon=True)
    self._thread.start()

  def stop(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=10)


class _CudaDriverProfilerRange:
  """A CUDA driver profiler range recognised by Nsight Systems."""

  def __init__(self):
    self._driver: ctypes.CDLL | None = None

  @staticmethod
  def _check(result: int, function: str) -> None:
    if result != 0:
      raise RuntimeError(f"{function} failed with CUDA driver error {result}")

  def __enter__(self):
    self._driver = ctypes.CDLL("libcuda.so.1")
    start = self._driver.cuProfilerStart
    start.argtypes = []
    start.restype = ctypes.c_int
    self._check(start(), "cuProfilerStart")
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    assert self._driver is not None
    stop = self._driver.cuProfilerStop
    stop.argtypes = []
    stop.restype = ctypes.c_int
    self._check(stop(), "cuProfilerStop")
    return False


def _device_description(device: jax.Device) -> dict[str, Any]:
  description = {
      "backend": device.platform,
      "device_kind": device.device_kind,
      "id": device.id,
  }
  for name in ("compute_capability", "memory_size"):
    value = getattr(device, name, None)
    if value is not None:
      description[name] = value
  return description


def _device_memory_stats(device: jax.Device) -> dict[str, Any]:
  try:
    return {k: int(v) for k, v in device.memory_stats().items()
            if isinstance(v, (int, float))}
  except Exception as exc:                            # not every backend reports these
    return {"error": repr(exc)}


_GIB = float(1 << 30)

# The variables that set XLA's memory behaviour, recorded with every run.
_ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "JAX_COMPILATION_CACHE_DIR",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_CLIENT_MEM_FRACTION",
    "TF_FORCE_UNIFIED_MEMORY",
    "TF_GPU_ALLOCATOR",
    "XLA_FLAGS",
    "SLURM_JOB_ID",
)


def _run_identity(args: argparse.Namespace) -> dict[str, Any]:
  """The output-JSON keys that name a run, shared by fits and failures."""
  return {
      "schema_version": 1,
      "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
      "af3_revision": args.af3_revision,
      "jax_version": jax.__version__,
      "stage": args.stage,
      "feature_profile": args.feature_profile,
      "seq_len": args.seq_len,
      # The input flags as given.  batch_input holds what the cache holds.
      "batch_cache": args.batch_cache,
      "msa_depth": args.msa_depth,
      "templates": args.templates,
      "fold_input_json": args.fold_input_json,
      "samples": args.samples,
      "diffusion_steps": args.steps,
      "num_recycles_config": args.recycles,
      "trunk_passes": args.recycles + 1,
      "flash_attention": args.flash_attention,
      # as given; memory_config holds what the built config holds
      "config_overrides": args.config_overrides,
      "seed": args.seed,
      "parameter_seed": args.parameter_seed,
      "random_parameters": args.model_dir is None,
      "model_dir": args.model_dir,
      "environment": {key: os.environ.get(key) for key in _ENVIRONMENT_KEYS},
  }


# Messages of a library handle, workspace, or CUDA graph that the driver
# allocates outside XLA's BFC pool.  The strings are in xla_cuda_plugin.so.
_OUTSIDE_ALLOCATOR_MARKERS = (
    "blas support",                  # "Failed to initialize BLAS support"
    "cublas handle",
    "cublas_status_alloc_failed",
    "cudnn handle",
    "cusolver",
    "create cufft",
    "instantiate command buffer",    # the driver's CUDA graph memory
    "cuda_error_out_of_memory",
    "cudamalloc",
)


def _classify_failure(message: str) -> str:
  """Stop rule 1 of the length-ceiling gate, applied to one error message."""
  # XLA appends a buffer dump to an allocation failure.  It lists "allocation"
  # lines and custom-call targets such as __cublas$lt$matmul, which would match
  # the outside-allocator markers, so only the message before it is read.
  text = message.split("BufferAssignment OOM Debugging", 1)[0].lower()
  if ("out of memory while trying to allocate" in text
      or "failed to allocate request for" in text):
    return "framework_oom"                 # the BFC pool sized by the MEM_FRACTION
  # XLA also says RESOURCE_EXHAUSTED when a Triton kernel needs more shared
  # memory than an SM holds.  That is a kernel limit, not an HBM ceiling.
  if "shared memory" in text or "out of resource" in text:
    return "other"
  # The markers come before the generic RESOURCE_EXHAUSTED test.  XLA gives that
  # status to driver failures outside the pool too, for example "ran out of
  # memory trying to instantiate command buffer" (CUDA graph memory).
  if (any(marker in text for marker in _OUTSIDE_ALLOCATOR_MARKERS)
      or ("cublas" in text and ("alloc" in text or "memory" in text))):
    return "outside_allocator"
  if "resource_exhausted" in text or "out of memory" in text:
    return "framework_oom"
  return "other"


def _status_payload(
    status: str,
    memory_stats: Mapping[str, Any],
    *,
    failure_class: str | None = None,
    stage: str | None = None,
    first_error_line: str | None = None,
    coords_finite: bool | None = None,
    compile_s: float | None = None,
    execute_s: float | None = None,
    compiler_memory: Mapping[str, int] | None = None,
    progress: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """One probe's status, in the shape the PyTorch harness also writes.

  ``progress`` is the last record of the watcher of the first execution
  (``ProgressWatcher``), kept in the final record when a watcher ran.
  """
  peak = memory_stats.get("peak_bytes_in_use")
  # The BFC pool is the counterpart of PyTorch's reserved memory.  Without
  # preallocation it grows on demand, and bytes_limit is only its cap, which is
  # 3.2 times the card under unified memory.  So the pool comes first, and the
  # key that was read is recorded.  Without preallocation the two differ a lot:
  # peak_pool_bytes 8.00 GiB against bytes_limit 59.39 GiB in job 8076.
  reserved_source = next(
      (key
       for key in ("peak_pool_bytes", "pool_bytes", "bytes_limit")
       if key in memory_stats),
      None,
  )
  pool = memory_stats[reserved_source] if reserved_source is not None else None
  payload = {
      "status": status,
      "failure_class": failure_class,
      "stage": stage,
      "first_error_line": first_error_line,
      "allocated_peak_gib": peak / _GIB if peak is not None else None,
      "reserved_peak_gib": pool / _GIB if pool is not None else None,
      "reserved_source": reserved_source,
      "coords_finite": coords_finite,
      # official_af3_live_range.py names the phase from the XLA dump.
      "peak_phase": None,
      "compile_s": compile_s,
      "execute_s": execute_s,
      "memory_stats": dict(memory_stats),
      "compiler_memory": compiler_memory,
  }
  if progress is not None:
    payload["progress"] = dict(progress)
  return payload


def _status_for_output_json(status: Mapping[str, Any]) -> dict[str, Any]:
  # The output JSON already uses "stage" for trunk, diffusion, or full.
  merged = dict(status)
  merged["failure_stage"] = merged.pop("stage")
  return merged


def _status_path(args: argparse.Namespace) -> Path:
  if args.status_json:
    return Path(args.status_json)
  if args.output_json:
    output = Path(args.output_json)
    return output.with_name(f"status_{output.stem}.json")
  cache = Path(args.batch_cache)
  return cache.with_name(f"status_{cache.name.split('.')[0]}.json")


def _coords_finite(output: Any) -> bool | None:
  """Stop rule 2: True when every predicted atom position is finite.

  The full stage returns the (samples, N, 24, 3) positions under
  diffusion_samples, and the diffusion stage returns them directly.  The trunk
  stage predicts no positions, so it gives None.
  """
  if not isinstance(output, Mapping):
    return None
  samples = output.get("diffusion_samples", output)
  if not isinstance(samples, Mapping) or "atom_positions" not in samples:
    return None
  positions = np.asarray(samples["atom_positions"], dtype=np.float32)
  return bool(np.isfinite(positions).all())


def _exit_classified_failure(
    args: argparse.Namespace,
    stage: str,
    exc: Exception,
    device: jax.Device | None,
    context: Mapping[str, Any],
) -> NoReturn:
  """Write the failure to the status and output JSON, then exit with 3."""
  traceback.print_exception(type(exc), exc, exc.__traceback__)
  text = str(exc)
  line = next((part.strip() for part in text.splitlines() if part.strip()), "")
  # Prepare is featurisation or host-side setup, never a GPU memory ceiling.
  failure_class = (
      "other"
      if stage == "prepare"
      else _classify_failure(f"{type(exc).__name__}: {text}")
  )
  memory_stats = _device_memory_stats(device) if device is not None else {}
  status = _status_payload(
      "error" if failure_class == "other" else "oom",
      memory_stats,
      failure_class=failure_class,
      stage=stage,
      first_error_line=f"{type(exc).__name__}: {line}"[:1000],
      compile_s=context.get("timing_seconds", {}).get("compile"),
      compiler_memory=context.get("compiler_memory"),
      progress=context.get("progress"),
  )
  status_path = _status_path(args)
  _write_status(status_path, status)
  if args.output_json:
    record = {**_run_identity(args), **context}
    record["device_memory_stats"] = {
        **context.get("device_memory_stats", {}),
        "at_failure": memory_stats,
    }
    record.update(_status_for_output_json(status))
    _write_json(Path(args.output_json), record)
  print(json.dumps(status, indent=2, sort_keys=True))
  print(f"wrote {status_path}")
  sys.stdout.flush()
  sys.exit(3)


@contextlib.contextmanager
def _classified_failures(
    args: argparse.Namespace,
    stage: str,
    device: jax.Device | None,
    context: Mapping[str, Any],
) -> Iterator[None]:
  """Turn any exception in one gate stage into a status and exit code 3.

  ``context`` is read only at the failure, so the caller can keep adding what
  each finished step measured.
  """
  try:
    yield
  except Exception as exc:
    _exit_classified_failure(args, stage, exc, device, context)


def run_stage(args: argparse.Namespace) -> None:
  # Every step before compilation is host-side setup: the GPU check, the input
  # cache, and the parameters.  A wrong card, a stale cache, or weights that are
  # missing or do not fit is never a memory ceiling, so each one is reported as
  # stage prepare with class other, like a featurisation failure.
  with _classified_failures(args, "prepare", None, {}):
    if jax.default_backend() != "gpu":
      raise RuntimeError(
          f"profile stages require a GPU, got {jax.default_backend()}"
      )
    devices = jax.local_devices(backend="gpu")
    if len(devices) != 1:
      raise RuntimeError(f"expected exactly one visible GPU, got {devices}")
    device = devices[0]
    if "H100" not in device.device_kind.upper() and not args.allow_non_h100:
      raise RuntimeError(f"expected an H100, got {device.device_kind}")
    _check_host_memory(args, device)

  # cuProfilerStart needs a current CUDA context.  Keep this one-byte logical
  # bootstrap alive through cuProfilerStop so its eventual free cannot appear
  # as an unmatched trace event.  Its allocator backing is necessarily outside
  # the capture, so the Nsight figure reports a trace-visible balance rather
  # than total process HBM.
  profiler_bootstrap = None
  if args.cuda_profiler_range:
    profiler_bootstrap = jax.device_put(np.zeros((), dtype=np.uint8), device)
    profiler_bootstrap.block_until_ready()

  profiler_context = (
      _CudaDriverProfilerRange()
      if args.cuda_profiler_range
      else contextlib.nullcontext()
  )
  with profiler_context:
    with _classified_failures(
        args, "prepare", device, {"device": _device_description(device)}
    ):
      batch, batch_input = _load_batch(args)
      config = _make_config(args)
      # Read back from the built config, so the record shows what the model gets, not what was asked.
      memory_config = _memory_settings(config, args.seq_len)
      print("memory settings of the built config: "
            + json.dumps({"config_overrides": args.config_overrides,
                          "memory_config": memory_config}, sort_keys=True),
            flush=True)
      # Gate stop rule 5.  The MSA module always reads num_msa rows: it
      # shuffles the unmasked batch rows to the front and indexes the first
      # num_msa (evoformer.py:219-220, featurization.py:140-142 and :273-277).
      # A batch with fewer rows still gives num_msa rows, from an
      # out-of-bounds gather.  The diffusion stage starts from supplied
      # embeddings, so ProfileModel.__call__ skips the trunk and its MSA
      # module (the supplied_embeddings branch).
      msa_rows_into_msa_module = (
          None if args.stage == "diffusion" else config.evoformer.num_msa
      )
      transformed, make_extra = _transformed_stage(args.stage, config)
      extra = make_extra(batch)
      # AF3's Tokamax attention has no CPU implementation.  eval_shape does not
      # materialise the parameters, but its abstract trace must still use the
      # GPU backend so Tokamax can select its supported lowering.
      rng_key = jax.random.PRNGKey(args.seed)
      param_shapes = jax.eval_shape(transformed.init, rng_key, batch, *extra)
      param_started = time.perf_counter()
      if args.model_dir is None:
        params = _materialise_random_params(param_shapes, args.parameter_seed)
        released_params = None
      else:
        params, released_params = _load_released_params(
            args.model_dir, param_shapes
        )
      param_seconds = time.perf_counter() - param_started

    # What a failure record carries.  Each finished step adds its numbers, so a
    # failure in compilation or execution reports everything measured before it.
    failure_context: dict[str, Any] = {
        "released_parameters": released_params,
        "batch_input": batch_input,
        "msa_rows_into_msa_module": msa_rows_into_msa_module,
        "memory_config": memory_config,
        "device": _device_description(device),
        "timing_seconds": {"parameter_materialisation": param_seconds},
    }
    apply_fn = jax.jit(transformed.apply, device=device)
    compile_started = time.perf_counter()
    traced_shards: dict[str, int] = {}
    failure_context["traced_shards"] = traced_shards
    with _classified_failures(args, "compile", device, failure_context):
      with _record_sharded_apply(traced_shards):
        lowered = apply_fn.lower(params, rng_key, batch, *extra)
      print("traced sharded_apply calls (site shard_size: count): "
            + json.dumps(traced_shards, sort_keys=True), flush=True)
      compiled = lowered.compile()
    compile_seconds = time.perf_counter() - compile_started
    compiler_memory = _memory_analysis(compiled)
    failure_context["compiler_memory"] = compiler_memory
    failure_context["timing_seconds"]["compile"] = compile_seconds
    _write_compiled_status(_status_path(args), compile_seconds,
                           compiler_memory, _device_memory_stats(device))

    transfer_started = time.perf_counter()
    # Placing the inputs takes device memory, so its failure counts as execute.
    with _classified_failures(args, "execute", device, failure_context):
      device_args = jax.device_put((params, rng_key, batch, *extra), device)
      _tree_block_until_ready(device_args)
    transfer_seconds = time.perf_counter() - transfer_started
    failure_context["timing_seconds"]["host_to_device"] = transfer_seconds
    baseline_mib = _process_hbm_mib(os.getpid())

    # The XLA allocator's own counters, the closest counterpart of
    # torch.cuda.max_memory_allocated. Read before and after the execution, so the peak the
    # forward reaches can be told apart from what the parameters and inputs already held.
    memory_before = _device_memory_stats(device)
    failure_context["device_memory_stats"] = {"before_execution": memory_before}

    sampler = HbmSampler(args.poll_ms / 1000.0) if args.hbm_sampler else None
    if sampler is not None:
      sampler.start()
    batch_obj = feat_batch.Batch.from_data_dict(batch)
    atom_slots = int(np.prod(batch_obj.predicted_structure_info.atom_mask.shape))
    executions: list[float] = []
    after_each: list[dict[str, Any]] = []
    finite: list[bool | None] = []

    def write_record(output: Any, memory_after: Mapping[str, Any], done: bool) -> None:
      """The output JSON and the status file after each execution, so a kill keeps the executions so far."""
      observed = [value for _, value in sampler.samples] if sampler is not None else []
      final_mib = _process_hbm_mib(os.getpid()) if done else None
      peak_mib = (
          max(observed, default=final_mib or baseline_mib or 0.0)
          if sampler is not None
          else None
      )
      result = {
          **_run_identity(args),
          "atom_slots": atom_slots,
          "released_parameters": released_params,
          "batch_input": batch_input,
          "msa_rows_into_msa_module": failure_context["msa_rows_into_msa_module"],
          "memory_config": memory_config,
          "traced_shards": traced_shards,
          "cuda_profiler_range": args.cuda_profiler_range,
          "profiler_bootstrap_logical_bytes": (
              1 if args.cuda_profiler_range else 0
          ),
          "profiler_capture_scope": (
              "after CUDA context/bootstrap through synchronized stage execution"
              if args.cuda_profiler_range
              else None
          ),
          "parameter_scope": (
              "full_model" if args.stage == "full" else "isolated_stage_only"
          ),
          "parameter_bytes": _tree_nbytes(params),
          "batch_bytes": _tree_nbytes(batch),
          "input_feature_shapes": {
              key: [int(x) for x in value.shape] for key, value in batch.items()
          },
          "extra_input_bytes": _tree_nbytes(extra),
          "output_bytes": _tree_nbytes(output),
          "output_shapes": _tree_shapes(output),
          "compiler_memory": compiler_memory,
          "timing_seconds": {
              "parameter_materialisation": param_seconds,
              "compile": compile_seconds,
              "host_to_device": transfer_seconds,
              "execute": executions[0],
              # every execution of the compiled program in this process: the first is cold, the rest warm
              "executions": list(executions),
          },
          "executions_requested": args.executions,
          "device_memory_stats": {
              "before_execution": memory_before,
              "after_execution": memory_after,
              # XLA's peak_bytes_in_use never resets, so each entry is the peak up to that execution
              "after_each_execution": list(after_each),
          },
          "runtime_process_hbm_mib": {
              "baseline": baseline_mib,
              "peak": peak_mib,
              "final": final_mib,
              "peak_minus_baseline": (
                  peak_mib - baseline_mib
                  if peak_mib is not None and baseline_mib is not None
                  else None
              ),
              "sampler_enabled": sampler is not None,
              "sample_count": len(sampler.samples) if sampler is not None else 0,
              "poll_interval_ms": args.poll_ms if sampler is not None else None,
          },
          "device": _device_description(device),
          "interpretation": (
              "For trunk/diffusion, compiler_memory is an isolated-stage XLA plan "
              "whose argument bytes include only that stage's parameter tree; it is "
              "not an absolute full-model phase peak. runtime_process_hbm_mib is "
              "whole-process NVML usage and includes allocator retention."
          ),
          "trace_dir": args.trace_dir,
          "trace_perfetto": args.trace_perfetto,
      }
      status = _status_payload(
          "fit",
          memory_after,
          coords_finite=(
              None if any(f is None for f in finite) else all(finite)
          ),
          compile_s=compile_seconds,
          execute_s=executions[0],
          compiler_memory=compiler_memory,
          progress=failure_context.get("progress"),
      )
      # the first execution is the cold one; a later one is warm (benchmark v2, decision D3)
      status["execute_seconds"] = list(executions)
      status["warm_execute_s"] = executions[1] if len(executions) > 1 else None
      status["executions_requested"] = args.executions
      first_peak = after_each[0].get("peak_bytes_in_use")
      status["first_execution_allocated_peak_gib"] = (
          first_peak / _GIB if first_peak is not None else None
      )
      result.update(_status_for_output_json(status))
      output_path = Path(args.output_json)
      _write_json(output_path, result)
      status_path = _status_path(args)
      _write_status(status_path, status)
      if done:
        print(json.dumps(result, indent=2, sort_keys=True))
        print(f"wrote {output_path}")
        print(f"wrote {status_path}")
      else:
        print(f"execution {len(executions)} of {args.executions}: "
              f"{executions[-1]:.3f} s; wrote {status_path}", flush=True)

    watcher = None
    try:
      for index in range(args.executions):
        trace_context = (
            jax.profiler.trace(
                args.trace_dir,
                create_perfetto_trace=args.trace_perfetto,
            )
            if args.trace_dir is not None and index == 0
            else contextlib.nullcontext()
        )
        # A later execution is warm.  Its failure keeps its own stage name, so
        # the record says which execution ran out of memory.
        stage = "execute" if index == 0 else f"execute {index + 1}"
        run_started = time.perf_counter()
        with (
            _classified_failures(args, stage, device, failure_context),
            trace_context,
        ):
          if index == 0:
            # The call blocks, so a thread records the progress (B1 of gate
            # part 8).
            watcher = ProgressWatcher(
                _status_path(args), lambda: _device_memory_stats(device),
                compile_seconds, compiler_memory,
                stop_after_s=args.stop_after_allocation)
            failure_context["progress"] = watcher.progress
            watcher.start()
          output = compiled(*device_args)
          _tree_block_until_ready(output)
          if watcher is not None:
            watcher.stop()
        # Record execution before profiler-context exit: cuProfilerStop may flush
        # trace data and that overhead is not model execution.
        executions.append(time.perf_counter() - run_started)
        memory_after = _device_memory_stats(device)
        after_each.append(memory_after)
        finite.append(_coords_finite(output))
        failure_context["timing_seconds"]["execute"] = executions[0]
        failure_context["timing_seconds"]["executions"] = list(executions)
        if index + 1 < args.executions:
          write_record(output, memory_after, done=False)
          del output    # free the outputs before the next execution
    finally:
      if watcher is not None:
        watcher.stop()
      if sampler is not None:
        sampler.stop()
  del profiler_bootstrap
  write_record(output, memory_after, done=True)


def validate_copy(args: argparse.Namespace) -> None:
  """Compare copied/scoped full forward against the stock official forward.

  Use this at small N, one sample, few diffusion steps, and zero recycles.  The
  same random parameter tree and RNG are supplied to both functions.  Matching
  outputs demonstrate that named scopes and phase gates did not alter the full
  computation.  Parameter reuse also checks the Haiku names and shapes.
  """
  if jax.default_backend() != "gpu":
    raise RuntimeError("validate requires a GPU")
  device = jax.local_devices(backend="gpu")[0]
  batch, _ = _load_batch(args)
  config = _make_config(args)
  stock = hk.transform(
      lambda b: af3_model.Model(config, name="diffuser")(b)
  )
  copied = hk.transform(
      lambda b: ProfileModel(config, name="diffuser")(b, stage="full")
  )
  # Tokamax attention is GPU-only.  Although eval_shape allocates no parameter
  # arrays, its abstract trace must run against the GPU backend.
  key = jax.random.PRNGKey(args.seed)
  stock_shapes = jax.eval_shape(stock.init, key, batch)
  copied_shapes = jax.eval_shape(copied.init, key, batch)
  stock_shape_desc = jax.tree.map(
      lambda x: (tuple(x.shape), str(x.dtype)), stock_shapes
  )
  copied_shape_desc = jax.tree.map(
      lambda x: (tuple(x.shape), str(x.dtype)), copied_shapes
  )
  if stock_shape_desc != copied_shape_desc:
    raise AssertionError("copied full forward changed Haiku parameter names/shapes")
  params = _materialise_random_params(stock_shapes, args.parameter_seed)
  params, key, batch = jax.device_put((params, key, batch), device)
  stock_apply = jax.jit(stock.apply, device=device)
  copied_apply = jax.jit(copied.apply, device=device)
  stock_output = _tree_block_until_ready(stock_apply(params, key, batch))
  copied_output = _tree_block_until_ready(copied_apply(params, key, batch))
  stock_leaves, stock_tree = jax.tree.flatten(stock_output)
  copied_leaves, copied_tree = jax.tree.flatten(copied_output)
  if stock_tree != copied_tree:
    raise AssertionError("copied full forward changed its output tree")
  max_abs = 0.0
  exact = True
  close = True
  for stock_leaf, copied_leaf in zip(stock_leaves, copied_leaves, strict=True):
    stock_np = np.asarray(stock_leaf)
    copied_np = np.asarray(copied_leaf)
    exact = exact and np.array_equal(stock_np, copied_np, equal_nan=True)
    if np.issubdtype(stock_np.dtype, np.number):
      close = close and np.allclose(
          stock_np, copied_np, rtol=1e-5, atol=1e-5, equal_nan=True
      )
      difference = np.abs(stock_np.astype(np.float64) - copied_np.astype(np.float64))
      if difference.size and not np.all(np.isnan(difference)):
        max_abs = max(max_abs, float(np.nanmax(difference)))
    else:
      close = close and np.array_equal(stock_np, copied_np)
  result = {
      "schema_version": 1,
      "stage": "validate",
      "af3_revision": args.af3_revision,
      "feature_profile": args.feature_profile,
      "seq_len": args.seq_len,
      "samples": args.samples,
      "diffusion_steps": args.steps,
      "num_recycles_config": args.recycles,
      "parameter_tree_equal": True,
      "output_tree_equal": True,
      "output_exact_equal": exact,
      "output_allclose": close,
      "max_abs_difference": max_abs,
  }
  if not close:
    raise AssertionError(
        f"copied full forward differs from stock; max abs difference {max_abs}"
    )
  output_path = Path(args.output_json)
  _write_json(output_path, result)
  print(json.dumps(result, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "stage", choices=("prepare", "validate", "trunk", "diffusion", "full")
  )
  parser.add_argument(
      "--batch-cache",
      required=True,
      help=(
          "the batch cache file, or a directory (or a path ending in /) in "
          "which the harness names it. An input other than note 1's must use "
          "the harness's name, so pass its directory. prepare into a "
          "directory also needs --status-json"
      ),
  )
  parser.add_argument(
      "--msa-depth",
      type=int,
      help=(
          "prepare: rows of a synthetic unpaired MSA for the synthetic chain, "
          "the query included; with --fold-input-json, the MSA crop instead. "
          "AF3 adds the query once more as a paired row, so for D > 1 the "
          "batch holds D + 1 rows in both profiles: the comparison crop is "
          "D + 1, and the official profile keeps its crop of 16384. Default: "
          "the query alone, or the stock crop for a JSON input. A profiling "
          "stage uses it only to find and check the cache"
      ),
  )
  parser.add_argument(
      "--templates",
      type=int,
      help=(
          "prepare: template slots (max_templates) of the comparison profile; "
          "an input without templates gets blank slots. Default 1, as in note "
          "1. The official profile keeps its 4"
      ),
  )
  parser.add_argument(
      "--fold-input-json",
      help=(
          "prepare: featurise this AF3 input JSON (one alphafold3-dialect job, "
          "with chains, ligands, unpairedMsaPath, pairedMsaPath, templates) "
          "instead of the synthetic chain. Relative paths resolve against the "
          "JSON's directory. --seed replaces its modelSeeds, and --seq-len, "
          "the padded length, must hold every token. A profiling stage uses "
          "it only to find and check the cache"
      ),
  )
  parser.add_argument("--output-json")
  parser.add_argument(
      "--status-json",
      help=(
          "probe status for the length-ceiling gate; default is "
          "status_<output-json stem>.json beside --output-json, or "
          "status_<cache stem>.json beside a --batch-cache file for prepare. "
          "Required for prepare into a --batch-cache directory. --output-json "
          "also carries these keys, with 'stage' renamed to 'failure_stage'"
      ),
  )
  parser.add_argument("--af3-revision", required=True)
  parser.add_argument("--seq-len", type=int, default=1024)
  parser.add_argument("--seed", type=int, default=1)
  parser.add_argument("--parameter-seed", type=int, default=20260921)
  parser.add_argument(
      "--model-dir",
      help="load DeepMind's released weights from this directory instead of random ones "
           "(full stage only)",
  )
  parser.add_argument("--samples", type=int, default=1)
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--recycles", type=int, default=2)
  parser.add_argument(
      "--feature-profile",
      choices=("official", "comparison", "fold_input"),
      default="official",
      help=(
          "official pads MSA/templates to 16384/4; comparison pads them to "
          "1/1, or to --msa-depth/--templates when given; fold_input reads a "
          "batch of prep_target.py featurise, a real complex at its bucket "
          "--seq-len (profiling stages only)"
      ),
  )
  parser.add_argument("--flash-attention", choices=("triton", "cudnn", "xla"), default="triton")
  parser.add_argument(
      "--config-overrides",
      help=(
          "a JSON object of memory settings to set on Model.Config before the "
          "model is built, keyed by path, for example "
          '\'{"global_config.pair_transition_shard_spec": [[2048, null], '
          "[3072, 1024], [null, 512]]}'. Allowed paths: "
          + ", ".join(sorted(_MEMORY_OVERRIDES))
          + ". The output JSON records them as given (config_overrides) and "
          "as the built config holds them (memory_config)"
      ),
  )
  parser.add_argument("--poll-ms", type=float, default=50.0)
  parser.add_argument(
      "--hbm-sampler",
      action=argparse.BooleanOptionalAction,
      default=True,
      help=(
          "poll process HBM with nvidia-smi during execution; disable this "
          "when diagnosing profiler interactions"
      ),
  )
  parser.add_argument(
      "--trace-dir",
      help="optional JAX trace directory; compilation happens before capture",
  )
  parser.add_argument(
      "--trace-perfetto",
      action="store_true",
      help="also export perfetto_trace.json.gz when --trace-dir is set",
  )
  parser.add_argument(
      "--cuda-profiler-range",
      action="store_true",
      help=(
          "wrap setup, compilation, transfers, and one synchronized execution "
          "in cuProfilerStart/Stop for nsys --capture-range=cudaProfilerApi"
      ),
  )
  parser.add_argument("--allow-non-h100", action="store_true")
  parser.add_argument(
      "--executions",
      type=int,
      default=1,
      help=(
          "profiling stages: run the compiled program this many times in one "
          "process. The first execution after compilation is the cold one, a "
          "later one is warm. The status file is written after each execution, "
          "with execute_s (the first) and warm_execute_s (the second)"
      ),
  )
  parser.add_argument(
      "--stop-after-allocation",
      type=float,
      default=None,
      metavar="S",
      help=(
          "profiling stages: a memory-only run (B2 of benchmark v2 gate part "
          "8). S seconds after the first execution's in-use reaches the "
          "compiled plan, write status allocated and exit 0"
      ),
  )
  parser.add_argument(
      "--host-margin-gib",
      type=float,
      default=None,
      metavar="G",
      help=(
          "profiling stages with TF_FORCE_UNIFIED_MEMORY=true: refuse the run, "
          "status refused and exit 5, when MemAvailable is below the pool cap "
          "less the card plus G GiB (B2 of benchmark v2 gate part 8)"
      ),
  )
  args = parser.parse_args()
  if args.stage != "prepare" and not args.output_json:
    parser.error("--output-json is required for a profiling stage")
  if (args.stage == "prepare" and args.status_json is None
      and _names_directory(args.batch_cache)):
    # Prepare's default status sits beside the cache file, and a directory
    # names no file until the input is read.  A status named after the
    # directory would move once the input is named, and every prepare into
    # that directory would share it.
    parser.error("prepare into a --batch-cache directory needs --status-json")
  for name in ("seq_len", "samples", "steps", "executions"):
    if getattr(args, name) < 1:
      parser.error(f"--{name.replace('_', '-')} must be positive")
  if args.recycles < 0:
    parser.error("--recycles must be nonnegative")
  if args.host_margin_gib is not None and args.host_margin_gib < 0:
    parser.error("--host-margin-gib must be nonnegative")
  if args.stop_after_allocation is not None:
    if args.stop_after_allocation <= 0:
      parser.error("--stop-after-allocation must be positive")
    if args.executions != 1:
      parser.error("--stop-after-allocation ends the first execution, so it "
                   "takes one execution")
  if args.msa_depth is not None and args.msa_depth < 1:
    parser.error("--msa-depth must be positive")
  if args.templates is not None and args.templates < 0:
    parser.error("--templates must be nonnegative")
  if args.feature_profile == "official":
    # The official profile is the stock featuriser, which takes no crop or
    # slot count (featurisation.py:47-56).
    stock_templates = _stock_padding()[1]
    if args.templates not in (None, stock_templates):
      parser.error(
          f"the official profile keeps {stock_templates} template slots; use "
          "--feature-profile comparison to set --templates"
      )
    if args.fold_input_json is not None and args.msa_depth is not None:
      parser.error(
          "the official profile keeps its MSA crop; use --feature-profile "
          "comparison to crop a JSON input's MSA with --msa-depth"
      )
  if args.feature_profile == "fold_input":
    if args.stage in ("prepare", "validate"):
      parser.error(
          "a fold_input batch comes from prep_target.py featurise; prepare and "
          "validate refuse it"
      )
    if (args.fold_input_json is not None or args.msa_depth is not None
        or args.templates is not None):
      parser.error(
          "a fold_input batch holds its own input; it takes no "
          "--fold-input-json, --msa-depth or --templates"
      )
  if args.poll_ms < 10:
    parser.error("--poll-ms must be at least 10")
  if args.trace_perfetto and args.trace_dir is None:
    parser.error("--trace-perfetto requires --trace-dir")
  if args.cuda_profiler_range and args.stage in ("prepare", "validate"):
    parser.error("--cuda-profiler-range is only valid for profiling stages")
  if args.model_dir is not None and args.stage != "full":
    parser.error("--model-dir holds the complete model, so it needs the full stage")
  if args.cuda_profiler_range and args.trace_dir is not None:
    parser.error("--cuda-profiler-range cannot be combined with --trace-dir")
  if args.config_overrides is not None:
    if args.stage == "prepare":
      parser.error("--config-overrides sets the model, which prepare does not build")
    try:
      overrides = json.loads(args.config_overrides)
    except ValueError as exc:
      parser.error(f"--config-overrides is not JSON: {exc}")
    if not isinstance(overrides, dict) or not overrides:
      parser.error("--config-overrides must be a non-empty JSON object")
    try:
      # a bad path or value is a usage error, found before any GPU work
      _apply_config_overrides(af3_model.Model.Config(), overrides)
    except (ValueError, AttributeError) as exc:
      parser.error(str(exc))
    args.config_overrides = overrides
  return args


# The progress record of benchmark v2 gate part 8 (B1), added 2026-10-15
# below the other functions.  After compilation the status file reads status
# "running", stage "compiled".  While the first execution blocks the main
# thread, a daemon thread reads the allocator's counters every 5 s and
# rewrites that record.  Its stage turns "executing" once the current in-use,
# bytes_in_use, reaches the compiled plan's estimated_peak_bytes less 1%.  The
# running peak is no trigger, as compilation alone can drive it near the plan.
# A time limit, a cancel or a kill then leaves a record that says whether the
# plan was in use.  Every status write goes through _write_status, so a
# watcher write never replaces a final record (fit, oom, error).

PROGRESS_POLL_S = 5.0
PLAN_IN_USE_FRACTION = 0.99
_STATUS_LOCK = threading.Lock()
_FINAL_STATUS: set[str] = set()   # the status paths that hold a final record


def _write_status(
    path: Path,
    payload: Mapping[str, Any],
    final: bool = True,
    replace_final: bool = True,
) -> bool:
  """Write one status record and say whether it was written.

  A progress record (final False) never follows a final one.  Nor does a final
  record with replace_final False, the "allocated" record of B2.
  """
  with _STATUS_LOCK:
    key = str(Path(path).resolve())
    if (not final or not replace_final) and key in _FINAL_STATUS:
      return False
    _write_json(Path(path), payload)
    if final:
      _FINAL_STATUS.add(key)
    return True


def _progress_record(plan: int | None) -> dict[str, Any]:
  # every key exists from the start, so a reader can copy it while it changes
  return {
      "stage": "compiled",
      "plan_bytes": plan,
      "plan_in_use": None if plan is None else False,
      "executing_since_s": None,
      "in_use_at_executing_bytes": None,
      "in_use_max_bytes": None,
      "polls": 0,
      "elapsed_s": 0.0,
      "poll_interval_s": None,
      "error": None,
  }


def _plan_bytes(compiler_memory: Mapping[str, int] | None) -> int | None:
  return (compiler_memory or {}).get("estimated_peak_bytes")


def _write_compiled_status(
    path: Path,
    compile_s: float,
    compiler_memory: Mapping[str, int] | None,
    memory_stats: Mapping[str, Any],
) -> None:
  """The record after compilation: status running, stage compiled."""
  _write_status(path, _status_payload(
      "running", memory_stats, stage="compiled", compile_s=compile_s,
      compiler_memory=compiler_memory,
      progress=_progress_record(_plan_bytes(compiler_memory))), final=False)


class ProgressWatcher:
  """Rewrite the running record from a daemon thread while the first execution runs."""

  def __init__(
      self,
      status_path: Path,
      memory_stats: Callable[[], Mapping[str, Any]],
      compile_s: float,
      compiler_memory: Mapping[str, int] | None,
      interval_s: float = PROGRESS_POLL_S,
      stop_after_s: float | None = None,
      exit_fn: Callable[[int], Any] = os._exit,
      clock: Callable[[], float] = time.perf_counter,
  ):
    self._path = Path(status_path)
    self._read = memory_stats
    self._compile_s = compile_s
    self._compiler_memory = compiler_memory
    self._interval = interval_s
    self._plan = _plan_bytes(compiler_memory)
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self._stop_after = stop_after_s
    self._exit = exit_fn
    self._clock = clock
    self._held = False
    self._origin = clock()
    self.progress = _progress_record(self._plan)
    self.progress["poll_interval_s"] = interval_s

  def poll(self) -> None:
    """Read the counters once and rewrite the running record."""
    try:
      stats = dict(self._read())
    except Exception as exc:   # the watcher must never end the run
      self.progress["error"] = repr(exc)
      return
    elapsed = self._clock() - self._origin
    in_use = stats.get("bytes_in_use")
    progress = self.progress
    progress["polls"] += 1
    progress["elapsed_s"] = round(elapsed, 1)
    if in_use is not None:
      progress["in_use_max_bytes"] = max(progress["in_use_max_bytes"] or 0, in_use)
      if (progress["stage"] == "compiled" and self._plan is not None
          and in_use >= PLAN_IN_USE_FRACTION * self._plan):
        progress.update(stage="executing", plan_in_use=True,
                        executing_since_s=round(elapsed, 1),
                        in_use_at_executing_bytes=in_use)
    if (self._stop_after is not None and not self._held
        and progress["executing_since_s"] is not None
        and elapsed - progress["executing_since_s"] >= self._stop_after):
      self._hold(stats, elapsed - progress["executing_since_s"])
      return
    _write_status(self._path, _status_payload(
        "running", stats, stage=progress["stage"], compile_s=self._compile_s,
        compiler_memory=self._compiler_memory, progress=progress), final=False)

  def _hold(self, stats: Mapping[str, Any], held: float) -> None:
    """B2: the plan was in use for S seconds; write allocated and end the process.

    sys.exit in this thread would end the thread only, as the main thread waits
    in the execution, so the process ends with os._exit(0).  A fold that ended
    first keeps its fit record, and the process then does not end here.
    """
    self._held = True
    status = _status_payload(
        "allocated", stats, stage="executing", compile_s=self._compile_s,
        compiler_memory=self._compiler_memory, progress=self.progress)
    status["held_s"] = round(held, 1)
    if not _write_status(self._path, status, replace_final=False):
      return
    print(json.dumps(status, indent=2, sort_keys=True))
    print(f"allocated: the plan was in use for {held:.0f} s; wrote "
          f"{self._path}", flush=True)
    sys.stderr.flush()
    self._exit(0)

  def start(self) -> None:
    def loop() -> None:
      while not self._stop.is_set():
        self.poll()
        self._stop.wait(self._interval)

    self._origin = self._clock()
    self._thread = threading.Thread(
        target=loop, name="progress-watcher", daemon=True)
    self._thread.start()

  def stop(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=10)


# The host check of gate part 8 (B2, added 2026-10-15).  Slurm does not
# reserve host memory on fuse, and unified memory backs XLA's pool beyond the
# card with host memory.  So a unified run with --host-margin-gib refuses to
# start when the node's MemAvailable is below the pool cap less the card plus
# the margin.  The cap is XLA's own bytes_limit, which exists once the
# allocator holds one buffer.  The card is the cap over
# XLA_CLIENT_MEM_FRACTION.  A refusal is status refused, class refused, stage
# prepare and exit 5: no run, and never a ceiling.

_MEMINFO = Path("/proc/meminfo")
_EXIT_REFUSED = 5


def _mem_available_bytes(path: Path) -> int | None:
  try:
    for line in Path(path).read_text().splitlines():
      if line.startswith("MemAvailable:"):
        return int(line.split()[1]) * 1024
  except (OSError, ValueError, IndexError):
    return None
  return None


def _host_check(
    margin_gib: float,
    memory_stats: Mapping[str, Any],
    meminfo: Path,
    environ: Mapping[str, str],
) -> str | None:
  """None when the host can back the pool, else the reason of the refusal."""
  cap = memory_stats.get("bytes_limit")
  if cap is None:
    return ("host memory: XLA reported no bytes_limit, so the pool cap is "
            "unknown and the run is refused")
  try:
    fraction = float(environ["XLA_CLIENT_MEM_FRACTION"])
  except (KeyError, ValueError):
    return ("host memory: no XLA_CLIENT_MEM_FRACTION, so the card behind the "
            "pool cap is unknown and the run is refused")
  card = cap / fraction
  need = cap - card + margin_gib * _GIB
  available = _mem_available_bytes(meminfo)
  if available is None:
    return f"host memory: no MemAvailable in {meminfo}, so the run is refused"
  if available >= need:
    return None
  return (f"host memory: MemAvailable {available / _GIB:.1f} GiB is below "
          f"the need of {need / _GIB:.1f} GiB, the pool cap "
          f"{cap / _GIB:.2f} GiB less the card {card / _GIB:.2f} GiB plus "
          f"{margin_gib:.0f} GiB")


def _check_host_memory(args: argparse.Namespace, device: Any) -> None:
  """Refuse a unified run that the host cannot back, with exit 5."""
  if (args.host_margin_gib is None
      or os.environ.get("TF_FORCE_UNIFIED_MEMORY") != "true"):
    return
  first = jax.device_put(np.zeros((), dtype=np.uint8), device)
  first.block_until_ready()
  stats = _device_memory_stats(device)
  del first
  reason = _host_check(args.host_margin_gib, stats, _MEMINFO, os.environ)
  if reason is None:
    available = _mem_available_bytes(_MEMINFO)
    print(f"host memory: MemAvailable {available / _GIB:.1f} GiB backs the "
          f"pool cap {stats['bytes_limit'] / _GIB:.2f} GiB", flush=True)
    return
  status = _status_payload("refused", stats, failure_class="refused",
                           stage="prepare", first_error_line=reason)
  status_path = _status_path(args)
  _write_status(status_path, status)
  print(json.dumps(status, indent=2, sort_keys=True))
  print(f"wrote {status_path}", flush=True)
  sys.exit(_EXIT_REFUSED)


def main() -> None:
  args = parse_args()
  # The official runner uses absl.app, so Tokamax normally sees an already
  # parsed FlagValues object.  This standalone harness uses argparse instead.
  # Parse only argv[0] to select Tokamax's defaults without asking Abseil to
  # interpret profiler-only options such as --batch-cache.
  if not absl_flags.FLAGS.is_parsed():
    absl_flags.FLAGS([sys.argv[0]])
  if args.stage == "validate":
    _resolve_input(args)
    validate_copy(args)
    return
  # A status left by an earlier process must not stand for this one.  Naming
  # the input does not move the status: a profiling stage derives it from
  # --output-json, and parse_args gives prepare a --status-json whenever
  # --batch-cache is a directory.  A failure to name the input, such as a
  # missing MSA file or a wrong cache name, is host-side setup.
  _status_path(args).unlink(missing_ok=True)
  if args.feature_profile == "fold_input":
    # prep_target.py named the file; _load_batch checks what it holds
    args.cache_name = None
    run_stage(args)
    return
  with _classified_failures(args, "prepare", None, {}):
    fold_input, input_info = _resolve_input(args)
  if args.stage == "prepare":
    with _classified_failures(args, "prepare", None, {}):
      prepare_batch(args, fold_input, input_info)
  else:
    # The profiling stage reads the input back from the cache.
    del fold_input
    run_stage(args)


if __name__ == "__main__":
  main()
