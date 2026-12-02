#!/usr/bin/env python3
"""OpenFold3's two memory pull requests, #318 and #321, each at its pinned head commit, and native OpenFold3 v0.5.0, the
release control of #321 (upstream OpenFold3, Apache 2.0).

The length driver starts this file in each profile's own environment (benchmarks/fuse/ceiling_probe.py, arms
OF3p2-pr318, OF3ob-pr321 and OF3ob-cueq). It runs the shared Tier 2 runner (tools/tier2_reference/runner.py), which writes the
status file. Gate part 9 sets it.

    pr.py --profile P --input-file Q.json --output-dir O --asset-manifest M --cache-root C --status-json S [--warmup]
    pr.py --profile P --key-check --asset-manifest M --cache-root C      # on the CPU, after the install
    pr.py --profile P --cpu-check --asset-manifest M --cache-root C --input-file Q [--record R]   # stop rules 1-2

--profile comes first. It names the pull request and so the environment, the checkpoint and the settings:

- pr318: PR #318 with the preview2 checkpoint, in its sweetspot. Its benchmark script sets ten variables
  (scripts/dev/benchmark_cold_inference.py:44-75,352-353 at #318's head) and, after the runner file, turns DeepSpeed's
  attention and the upstream Triton kernels off, cuEquivariance on and the offload cut-off to 512 tokens (:141-156).
  The wrapper writes these overrides into the runner YAML's custom settings, which apply after the presets
  (project_entry.py:100-105 of the of3_all_atom project at #318's head). It also sets the compact template
  features of :122-126. A template-free input then takes the coordinate branch of the template module too
  (latent/template_module.py:650-677 at #318's head), with its fused template embedder and the template pair stack.
- pr321: PR #321 with the OpenBind checkpoint, with its runner file examples/example_runner_yamls/cuequivariance.yml:1-11.
- v050: native OpenFold3 v0.5.0 with the OpenBind checkpoint and #321's runner settings, the control of decision 212.

The wrapper sets no chunk size. p2.py fixes 1024 (p2.py:61,79), a maximum in 0.4.3 and later, but #318's branch
treats its preset's value as a minimum that the tuner raises (model_setting_presets.yml:14-15 at #318's head).

It keeps the checks of p2.py: the clone at the pinned commit with no change (p2.py:113-124), the import guard
(:127-143), the checkpoint's keys (:92-102), the errors of the predict step raised again (:493-507), the input
(:28-30) and the structures. The key check loads the checkpoint through the model's own load hooks (load_keys), as
#318 renames the separate LayerNorm and linear keys onto its fused modules there. It adds these, each a stop rule of
gate part 9:

- Overrides (stop rule 2). Each forward reads its resolved memory settings, and a run whose settings are not the
  profile's stops: DeepSpeed's attention or the Triton triangle kernels on, cuEquivariance off, another chunk size or
  another offload. Every call of DeepSpeed's or Triton's Evoformer attention stops it too.
- Paths (stop rule 3). Each forward runs every required fused or capped path of its profile at least once (REQUIRED).
  The other paths are counted and recorded.
- The status file records the variables, the presets, the TF32 state, DeepSpeed's state, the head commit and the
  modules that were open at a failure (failure_module, for prediction P5).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import random
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
# Direct execution adds this directory first. Only the repository's own packages may come from the checkout.
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.openfold3_reference import p2  # noqa: E402
from tools.openfold3_reference.p2 import (  # noqa: E402
    VERSION_TENSOR,
    _git,
    check_output_dir,
    check_structures,
    compare_keys,
    coordinates,
    local_folders,
    restore,
    shapes_of,
    snapshot,
)

URL = "https://github.com/aqlaboratory/openfold-3.git"
OPENBIND_MANIFEST = "tools/openfold3_reference/assets_fuse_openfold3_openbind.json"
PREVIEW2_MANIFEST = "tools/bioir_reference/assets_fuse_openfold3_preview2.json"
FORBIDDEN = ("deepspeed.evoformer_attention", "triton.evoformer_attention")   # stop rule 2
KERNEL_SWITCHES = {"use_cueq_triangle_kernels": True, "use_deepspeed_evo_attention": False,
                   "use_triton_triangle_kernels": False}
VARIABLE_PREFIX = "OPENFOLD3_"

# #318's sweetspot (benchmark_cold_inference.py:44-75,352-353 at #318's head): OPTIMIZED_ENV with the pair-bias cache
# off and the trimul cap of 128
SWEETSPOT_VARIABLES = {
    "OPENFOLD3_FUSED_LN_LINEAR": "1", "OPENFOLD3_FUSED_SWIGLU_TRANSITION": "1", "OPENFOLD3_FUSED_TRI_ATTN_V1": "1",
    "OPENFOLD3_TRI_ATTN_CHUNK_CAP": "128", "OPENFOLD3_FUSED_TRIMUL": "1", "OPENFOLD3_TRIMUL_CHUNK_CAP": "128",
    "OPENFOLD3_FUSED_DIFFUSION_ATTN": "1", "OPENFOLD3_DIFFUSION_PAIR_BIAS_CACHE": "0",
    "OPENFOLD3_FUSED_TEMPLATE_EMBED": "1", "OPENFOLD3_INPLACE_OPM": "1",
}

# The counted call sites: (module, attribute, key, how). "count" counts each call under key. "taken" also counts under
# key.taken the calls that returned a result and not None (the fused path ran, not its fallback). "true" counts each
# call under key.calls and the calls that returned True under key.
# Each wrapper replaces the module global that the call site reads at the call, as p2.Kernels does (p2.py:218-258).
SITES_318 = (
    # layers/triangular_attention.py:142-152: the cap-blocked fused triangle attention, None when ineligible
    ("openfold3.core.model.layers.triangular_attention", "fused_tri_attn_v1_forward", "fused.tri_attn", "taken"),
    # latent/base_blocks.py:358-379,406 and layers/triangular_multiplicative_update.py:1130: the fused trimul
    ("openfold3.core.model.latent.base_blocks", "fused_trimul_update", "fused.trimul", "taken"),
    ("openfold3.core.model.layers.triangular_multiplicative_update", "fused_trimul_update", "fused.trimul", "taken"),
    # layers/transition.py:278-288,312: the fused SwiGLU transition, which falls back inside unless _eligible
    # (primitives/fused_swiglu_transition.py:62-70,93)
    ("openfold3.core.model.layers.transition", "fused_swiglu_transition", "fused.swiglu_transition", "count"),
    ("openfold3.core.model.primitives.fused_swiglu_transition", "_eligible", "fused.swiglu_transition.eligible",
     "true"),
    # primitives/attention.py:57-60,509-518: the streamed diffusion attention
    ("openfold3.core.model.primitives.attention", "flash_diffusion_attn", "fused.diffusion_attention", "count"),
    # latent/base_blocks.py:180-187: the in-place outer product mean of the MSA module, recorded only
    ("openfold3.core.model.latent.base_blocks", "is_inplace_opm_enabled", "fused.inplace_opm.enabled", "true"),
    # feature_embedders/input_embedders.py:238-243 imports the relative-position kernel at the call, recorded only
    ("openfold3.core.kernels.triton.fused_relpos_embed", "fused_relpos_embed_add_", "fused.relpos_embed", "count"),
    # The fused template embedder, recorded only. latent/template_module.py:40-42,650-660 calls it for the compact
    # coordinate features that the profile sets, and feature_embedders/template_embedders.py:32-35,192-202 for the
    # distogram features
    ("openfold3.core.model.latent.template_module", "fused_template_coordinate_pair_embedder_inference",
     "fused.template_pair_embedder", "count"),
    ("openfold3.core.model.feature_embedders.template_embedders", "fused_template_pair_embedder_inference",
     "fused.template_pair_embedder", "count"),
    # primitives/fused_template_pair_embedder.py:64-66,344-364: its Triton projection, not the reference fallback
    ("openfold3.core.model.primitives.fused_template_pair_embedder", "template_coordinate_projection_add_",
     "fused.template_pair_embedder.triton", "count"),
)
SITES_321 = (
    # latent/pairformer.py:390-391: the caps of the pairformer stack, after its chunk tuner
    ("openfold3.core.model.latent.pairformer", "apply_triangle_attn_chunk_cap", "cap.triangle_attention", "count"),
    ("openfold3.core.model.latent.pairformer", "apply_transition_chunk_cap", "cap.transition", "count"),
    # latent/base_stacks.py:151-152 (the MSA module), recorded under the same keys
    ("openfold3.core.model.latent.base_stacks", "apply_triangle_attn_chunk_cap", "cap.triangle_attention", "count"),
    ("openfold3.core.model.latent.base_stacks", "apply_transition_chunk_cap", "cap.transition", "count"),
    # latent/base_blocks.py:319-331: the trimul cap runs only when cuEquivariance is off, so it is recorded only
    ("openfold3.core.model.latent.base_blocks", "trimul_chunk_cap", "cap.triangle_multiplication", "count"),
    ("openfold3.core.model.layers.triangular_multiplicative_update", "trimul_chunk_cap",
     "cap.triangle_multiplication", "count"),
    # layers/diffusion_conditioning.py:256: the row chunks of the diffusion conditioning, recorded only
    ("openfold3.core.model.layers.diffusion_conditioning", "apply_transition_chunk_cap", "cap.diffusion_conditioning",
     "count"),
)

PROFILES: dict[str, dict[str, Any]] = {
    "pr318": dict(
        program="openfold3-pr318", arm="OF3p2-pr318", pull_request=318, label="PR #318",
        title="Add fused kernels for fast, low-memory inference",
        head="f5e8e016ee11be12ca04d83dd39da45441f099e9", ref="refs/pull/318/head", url=URL,
        environment="/mnt/fuse4_data/tae/venvs/openfold3-pr318-f5e8e016",
        checkpoint="of3-p2-155k.pt", manifest=PREVIEW2_MANIFEST, configuration="sweetspot",
        presets=("predict", "low_mem"), variables=SWEETSPOT_VARIABLES,
        # benchmark_cold_inference.py:141-149 at #318's head: the offload of every real target
        eval_overrides={"offload_inference": {"token_cutoff": 512}},
        # benchmark_cold_inference.py:122-126 at #318's head
        dataset_overrides={"template": {"use_coordinate_pair_features": True}},
        # model_setting_presets.yml:14-15,21-32 at #318's head, with the overrides above
        resolved={"chunk_size": 4, "offload_inference.token_cutoff": 512, "offload_inference.msa_module": True,
                  "offload_inference.confidence_heads": True, "per_sample_token_cutoff": 0},
        # The paths that a protein-only input of 1024 tokens or more reaches with the sweetspot's variables, as
        # docs/source/kernels.md:42-56 at #318's head lists them: triangle attention (fused_tri_attn.py:51-58,
        # 110-124 for the model's shapes), triangle multiplication (fused_trimul.py:44-50,91-105), the pair
        # transitions, whose rows N x N pass _MIN_M (fused_swiglu_transition.py:51,62-70), and the diffusion
        # attention, which the guide turns on for every multi-sample run (kernels.md:52). The LayerNorm-linear, the
        # outer product mean and the relative positions depend on each layer's shapes, so they are recorded only.
        required=("fused.tri_attn.taken", "fused.trimul.taken", "fused.swiglu_transition.eligible",
                  "fused.diffusion_attention"),
        sites=SITES_318, ln_linear=True,
        load_hook="_warn_on_missing_version_tensor_in_load_statedict",   # experiment_runner.py:684,736
    ),
    "pr321": dict(
        program="openfold3-pr321", arm="OF3ob-pr321", pull_request=321, label="PR #321",
        title="Reduce inference peak memory with chunking and fine-grained lifecycle control",
        head="5f9f58c4ac80faa2b2b7d1d1086e35dcbb809b6b", ref="refs/pull/321/head", url=URL,
        environment="/mnt/fuse4_data/tae/venvs/openfold3-pr321-5f9f58c4",
        checkpoint="of3-ob-2025-06-30-174k.pt", manifest=OPENBIND_MANIFEST, configuration="low_mem",
        presets=("predict", "low_mem"), variables={}, eval_overrides={}, dataset_overrides={},
        # model_setting_presets.yml:18,23-39 at #321's head
        resolved={"chunk_size": 1024, "chunk_caps.triangle_attention": 128,
                  "chunk_caps.triangle_multiplicative": 128, "chunk_caps.transition": 128,
                  "release_trunk_pair": True, "offload_inference.token_cutoff": 0,
                  "offload_inference.template_module": True, "offload_inference.msa_module": True,
                  "offload_inference.confidence_heads": True, "per_sample_token_cutoff": 0},
        # cuEquivariance keeps triangle multiplication, as a cap never overrides it (latent/base_blocks.py:319-324 at
        # #321's head), and the pairformer applies both caps after its tuner on every forward (pairformer.py:370-391)
        required=("cueq.triangle_attention.accelerated", "cueq.triangle_multiplication.accelerated",
                  "cap.triangle_attention", "cap.transition"),
        sites=SITES_321, ln_linear=False,
        load_hook="_load_state_dict_with_version_validation",   # experiment_runner.py:765,809
    ),
    # Native OpenFold3 v0.5.0, the release control of #321 (owner decision 212, read-back item 4 of gate part 9). It
    # runs #321's runner settings, which equal v0.5.0's own runner file (examples/example_runner_yamls/
    # cuequivariance.yml:1-11 at the tag), on v0.5.0's presets, from the environment of
    # benchmarks/programs/openfold3/install_release.sh
    "v050": dict(
        program="openfold3-ob-0.5.0", arm="OF3ob-cueq", pull_request=None, label="native OpenFold3 v0.5.0",
        title="release v0.5.0", head="c4771653c5d0a3ebb0b3af71b05efd64bc44ee86", ref="refs/tags/v0.5.0", url=URL,
        release=True, environment="/mnt/fuse4_data/tae/venvs/openfold3-0.5.0",
        checkpoint="of3-ob-2025-06-30-174k.pt", manifest=OPENBIND_MANIFEST, configuration="low_mem",
        presets=("predict", "low_mem"), variables={}, eval_overrides={}, dataset_overrides={},
        # model_setting_presets.yml:10-35 at the tag: no chunk caps and no early release of the trunk pair grid
        resolved={"chunk_size": 1024, "offload_inference.token_cutoff": 0,
                  "offload_inference.template_module": True, "offload_inference.msa_module": True,
                  "offload_inference.confidence_heads": True, "per_sample_token_cutoff": 0},
        required=("cueq.triangle_attention.accelerated", "cueq.triangle_multiplication.accelerated"),
        sites=(), ln_linear=False,
        load_hook="_load_state_dict_with_version_validation",   # experiment_runner.py:750,794 at the tag
    ),
}
PROGRAMS = {profile["program"]: name for name, profile in PROFILES.items()}
PACKAGES = (*p2.PACKAGES, "ml-collections")


def profile_of(program: str) -> dict[str, Any]:
    if program not in PROGRAMS:
        raise ValueError(f"No profile of tools/openfold3_reference/pr.py runs {program}")
    return {**PROFILES[PROGRAMS[program]], "name": PROGRAMS[program]}


def runner_settings(args: Any) -> dict[str, Any]:
    """The runner YAML of `run_openfold predict` for the profile of args.program, with this run's counts.

    The kernels' switches and the presets are those of each PR's runner file
    (examples/example_runner_yamls/cuequivariance.yml at its head), with DeepSpeed off as #318's script sets it. The
    counts are those of the control (p2.py:76-83), which equal the defaults at both heads. No key sets a chunk size.
    """
    profile = profile_of(args.program)
    settings = {
        "experiment_settings": {"mode": "predict", "seeds": [args.seed], "use_msa_server": False,
                                "use_templates": False, "skip_existing": False},
        "model_update": {"presets": list(profile["presets"]), "custom": {
            "settings": {"memory": {"eval": {**KERNEL_SWITCHES, **profile["eval_overrides"]}}},
            "architecture": {"shared": {"num_recycles": args.recycles, "diffusion": {
                "no_full_rollout_samples": args.samples, "no_full_rollout_steps": args.steps}}}}},
        # In this process, so that the pin of Biotite's chemical component file holds while the features are built
        "data_module_args": {"num_workers": 0},
        "pl_trainer_args": {"accelerator": "gpu", "devices": 1, "precision": "32-true"},
        "output_writer_settings": {"structure_format": "cif", "write_full_confidence_scores": False},
    }
    if profile["dataset_overrides"]:
        settings["dataset_config_kwargs"] = json.loads(json.dumps(profile["dataset_overrides"]))
    return settings


def apply_variables(profile: dict[str, Any], environ: Any = None) -> dict[str, str]:
    """Remove every OPENFOLD3_ variable, then set the profile's. Before the import, as #318 reads some at a layer's
    construction (layers/diffusion_conditioning.py:98, layers/sequence_local_atom_attention.py:200 at its head)."""
    environ = os.environ if environ is None else environ
    for key in [key for key in environ if key.startswith(VARIABLE_PREFIX)]:
        del environ[key]
    environ.update(profile["variables"])
    return dict(profile["variables"])


def clone_identity(profile: dict[str, Any], prefix: str | Path | None = None) -> dict[str, Any]:
    """The environment's clone of OpenFold3: at the PR's pinned head commit, with no change (as p2.py:113-124). The
    release profile takes release.py's check, which also reads the tag."""
    if profile.get("release"):
        from tools.openfold3_reference import release

        return {**release.clone_identity(prefix), "pull_request": None, "ref": profile["ref"]}
    clone = Path(prefix or sys.prefix) / "src" / "openfold-3"
    if not (clone / ".git").exists():
        raise FileNotFoundError(f"No clone of OpenFold3 {profile['label']} at {clone}. "
                                "benchmarks/programs/openfold3/install_pr.sh makes it")
    head = _git(clone, "rev-parse", "HEAD")
    if head != profile["head"]:
        raise RuntimeError(f"{clone} is at {head}, not {profile['label']}'s pinned head {profile['head']}")
    if _git(clone, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{clone} holds modified files")
    return {"pull_request": profile["pull_request"], "ref": profile["ref"], "url": profile["url"],
            "model": profile["checkpoint"], "commit": head, "path": str(clone)}


def import_openfold3(source: dict[str, Any]) -> Any:
    """Import OpenFold3 from the clone, and refuse any other copy (p2.py:127-143). The release's import also checks
    the installed version 0.5.0 (release.py:74-93)."""
    if source.get("release"):
        from tools.openfold3_reference import release

        return release.import_openfold3(source)
    loaded = sys.modules.get("openfold3")
    if loaded is not None and getattr(loaded, "__file__", None) is None:
        raise RuntimeError(f"openfold3 was imported as a namespace package from {list(loaded.__path__)}")
    if source["path"] not in sys.path:
        sys.path.insert(0, source["path"])
    import openfold3

    origin = getattr(openfold3, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(Path(source["path"]).resolve()):
        raise RuntimeError(f"OpenFold3 imported outside its pinned clone {source['path']}: {origin}")
    return openfold3


def verify_profile_assets(profile: dict[str, Any], manifest: str | Path) -> dict[str, Any]:
    """The profile's checkpoint and the shared chemical component file, by name, size and SHA-256.

    #318 reads the control's preview2 manifest through BioIR's check, which refuses OpenBind
    (tools/bioir_reference/assets.py:87-89). The OpenBind profiles check the SHA-256 and size of
    tools/openfold3_reference/release.py:37-38, and the chemical component file of the preview2 arms.
    """
    from tools.bioir_reference.assets import OPENFOLD3_P2_SHA256, _record, verify_assets

    if profile["checkpoint"] == "of3-p2-155k.pt":
        return verify_assets("bioir-openfold3-preview2", manifest)
    from tools.openfold3_reference import release

    data = json.loads(Path(manifest).read_text())
    checkpoint = data.get("checkpoint", {})
    if Path(checkpoint.get("path", "")).name != profile["checkpoint"]:
        raise ValueError(f"{profile['label']} reads {profile['checkpoint']}, not "
                         f"{Path(checkpoint.get('path', '')).name or 'no checkpoint'}")
    if checkpoint.get("publisher") != "OpenFold/OpenFold3":
        raise PermissionError("Checkpoint provenance must name its publisher: OpenFold/OpenFold3")
    if checkpoint.get("bytes") != release.CHECKPOINT_BYTES:
        raise ValueError(f"The manifest gives {checkpoint.get('bytes')} bytes, not {release.CHECKPOINT_BYTES}")
    if Path(data.get("ccd", {}).get("path", "")).name != "components.bcif":
        raise ValueError("The OpenFold3 arms read one chemical component file, components.bcif")
    checked = {"checkpoint": _record("checkpoint", checkpoint, release.CHECKPOINT_SHA256)}
    if checked["checkpoint"]["bytes"] != release.CHECKPOINT_BYTES:
        raise ValueError(f"{checked['checkpoint']['path']} is not {release.CHECKPOINT_BYTES} bytes")
    checked["ccd"] = _record("ccd", data["ccd"], OPENFOLD3_P2_SHA256["ccd"])
    return checked


def nested(mapping: dict[str, Any], dotted: str) -> Any:
    value: Any = mapping
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return "absent"
        value = value[part]
    return value


def check_resolved(profile: dict[str, Any], memory_eval: dict[str, Any]) -> dict[str, Any]:
    """Stop rule 2: the resolved eval memory settings are the profile's, with DeepSpeed off and no other chunk size."""
    wanted = {**KERNEL_SWITCHES, **profile["resolved"]}
    wrong = {key: nested(memory_eval, key) for key, value in wanted.items() if nested(memory_eval, key) != value}
    if wrong:
        raise RuntimeError(f"{profile['label']}'s resolved memory settings differ from its "
                           f"{profile['configuration']} (stop rule 2 of gate part 9): {wrong}, wanted "
                           f"{ {key: wanted[key] for key in wrong} }")
    return {key: nested(memory_eval, key) for key in wanted}


def precision_state(torch: Any) -> dict[str, Any]:
    return dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
                matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))


def deepspeed_state() -> dict[str, Any]:
    """Whether the environment holds DeepSpeed. The calls of its attention are counted per forward (FORBIDDEN)."""
    installed = importlib.util.find_spec("deepspeed") is not None
    version = None
    if installed:
        try:
            version = importlib.metadata.version("deepspeed")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
    return dict(installed=installed, version=version, evo_attention_enabled=False)


def versions() -> dict[str, Any]:
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


class Counters(p2.Kernels):
    """p2's counts (cuEquivariance, its fallbacks, DeepSpeed, Triton, the chunk tuner) and the profile's paths."""

    def __init__(self, profile: dict[str, Any]) -> None:
        super().__init__()
        self.profile = profile
        self.values: dict[str, list] = {}

    def patches(self, stack: ExitStack) -> None:
        super().patches(stack)
        for module_name, attribute, key, how in self.profile["sites"]:
            module = importlib.import_module(module_name)
            original = getattr(module, attribute, None)
            if original is None:
                # A missing kernel (an import that failed) stays None, so the model's own guards still see it. A
                # required path then fails the forward's check
                continue
            stack.enter_context(patch.object(module, attribute, self.site(original, key, how)))
        if self.profile.get("ln_linear"):
            fused = importlib.import_module("openfold3.core.model.primitives.fused_ln_linear")
            forward = fused.FusedLNLinear.forward
            stack.enter_context(patch.object(fused.FusedLNLinear, "forward", self.method(forward, "fused.ln_linear")))

    def site(self, original: Any, key: str, how: str) -> Any:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            output = original(*args, **kwargs)
            self.bump(f"{key}.calls" if how == "true" else key)
            if how == "true" and output is True:
                self.bump(key)
            if how == "taken" and output is not None:
                self.bump(f"{key}.taken")
            if key.startswith("cap.") and len(self.values.setdefault(key, [])) < 8:
                self.values[key].append(dict(args=[a for a in args if isinstance(a, int)], result=output))
            return output
        return invoke

    def method(self, original: Any, key: str) -> Any:
        def invoke(module: Any, *args: Any, **kwargs: Any) -> Any:
            self.bump(key)
            return original(module, *args, **kwargs)
        return invoke

    def tuned(self, original: Any) -> Any:
        """p2's record of each tuner search, for either arity: (fn, args, min, max) at #318's head
        (core/utils/chunk_utils.py:418,497-502) and (fn, args, max) at #321's (:427)."""
        signature = inspect.signature(original)

        def tune(*values: Any, **keywords: Any) -> int:
            bound = signature.bind(*values, **keywords)
            fn = bound.arguments["fn"]
            trials = []

            def trial(*inner: Any, chunk_size: int, **named: Any) -> Any:
                try:
                    output = fn(*inner, chunk_size=chunk_size, **named)
                except RuntimeError as error:
                    trials.append(dict(chunk_size=chunk_size, caught=f"{type(error).__name__}: "
                                                                      f"{(str(error).splitlines() or [''])[0][:200]}"))
                    raise
                trials.append(dict(chunk_size=chunk_size, caught=None))
                return output
            bound.arguments["fn"] = trial
            chosen = original(*bound.args, **bound.kwargs)
            self.chunk_tuning.append(dict(min_chunk_size=bound.arguments.get("min_chunk_size"),
                                          max_chunk_size=bound.arguments.get("max_chunk_size"), chosen=chosen,
                                          trials=trials))
            return chosen
        return tune

    def check(self, before: dict[str, int]) -> dict[str, int]:
        """The counts of one forward. Refuse a forward with a forbidden kernel (stop rule 2) or without every required
        path (stop rule 3)."""
        delta = {key: count - before.get(key, 0) for key, count in self.counts.items() if count != before.get(key, 0)}
        forbidden = [key for key in FORBIDDEN if delta.get(key, 0) > 0]
        if forbidden:
            raise RuntimeError(f"{self.profile['label']}'s forward ran {', '.join(forbidden)} (stop rule 2 "
                               "of gate part 9)")
        absent = [key for key in self.profile["required"] if delta.get(key, 0) < 1]
        if absent:
            raise RuntimeError(f"{self.profile['label']}'s forward ran no {', '.join(absent)} (stop rule 3 "
                               "of gate part 9)")
        return delta


class ModuleTrace:
    """The model's modules to depth 2 that are open, by forward hooks. A failure leaves its modules open, so the
    stack at a failure names the module that failed (prediction P5). A module that ends closes every module that
    opened after it, which a caught tuner trial leaves open."""

    def __init__(self, depth: int = 2) -> None:
        self.depth = depth
        self.open: list[str] = []
        self.failure: list[str] | None = None
        self.handles: list[Any] = []

    def attach(self, model: Any) -> None:
        if self.handles:
            return
        for name, module in model.named_modules():
            if name and name.count(".") < self.depth:
                self.handles.append(module.register_forward_pre_hook(self.enter(name)))
                self.handles.append(module.register_forward_hook(self.leave(name)))

    def enter(self, name: str) -> Any:
        def hook(module: Any, args: Any) -> None:
            self.open.append(name)
        return hook

    def leave(self, name: str) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            if name in self.open:
                del self.open[len(self.open) - 1 - self.open[::-1].index(name):]
        return hook

    def fail(self) -> None:
        self.failure = list(self.open)

    def record(self) -> dict[str, Any]:
        return dict(failure_module=self.failure[0] if self.failure else None, failure_stack=self.failure)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def setup(args: Any, profile: dict[str, Any]) -> dict[str, Any]:
    """The steps before OpenFold3 reads anything: the variables, the folders, the assets, the input and the clone."""
    from tools.bioir_reference.adapter import pin_ccd
    from tools.bioir_reference.features import request_from_query_json

    variables = apply_variables(profile)
    folders = local_folders(args.cache_root)
    assets = verify_profile_assets(profile, args.asset_manifest)
    _, input_record = request_from_query_json(args.input_file)     # the checks of BioIR OpenFold3
    source = clone_identity(profile)
    ccd = pin_ccd(assets["ccd"]["path"])        # before OpenFold3 reads any residue
    openfold3 = import_openfold3(source)
    return dict(variables=variables, folders=folders, assets=assets, input_record=input_record, source=source,
                ccd=ccd, openfold3_file=openfold3.__file__)


def execute(args: Any, measurement: Any) -> dict[str, Any]:
    """Run `run_openfold predict` once, with the measured forwards, and return the status fields of the run."""
    import numpy as np

    from tools.bioir_reference.adapter import openfold3_atom_identity, save_raw
    from tools.tier2_reference.runner import device_identity

    profile = profile_of(args.program)
    torch = measurement.torch
    output_dir = check_output_dir(args.output_dir)
    ready = setup(args, profile)
    device = device_identity(torch)
    measurement.metadata.update(
        profile=profile["name"], pull_request=profile["pull_request"], head_commit=profile["head"],
        configuration=profile["configuration"], variables=ready["variables"], presets=list(profile["presets"]),
        native_source=ready["source"], converted_input=ready["input_record"], assets=ready["assets"],
        local_folders=ready["folders"], deepspeed=deepspeed_state(),
        openfold3_version=importlib.metadata.version("openfold3"), **device)
    run = Run(args, profile, measurement, ready["ccd"], output_dir)
    raw: dict[str, Any] = {}

    def forward(self: Any, batch: dict) -> Any:
        run.checks(self, batch)
        raw["identity"] = openfold3_atom_identity(batch)        # before the forward, which changes the batch
        raw["atom_mask"] = batch["atom_mask"].detach().float().cpu().numpy()
        devices: dict = {}
        saved = snapshot(batch, devices) if args.warmup else None
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        passes = [0]

        def prepare() -> None:
            # The forward pops a field and changes tensors of the batch (OpenFold3 0.4.3's model.py:667-670)
            if passes[0]:
                batch.clear()
                batch.update(restore(saved, devices))
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
            passes[0] += 1

        result = measurement.run(lambda: run.forward(self, batch), lambda value: coordinates(value, args.samples),
                                 prepare=prepare)
        raw["samples"] = coordinates(result, args.samples).detach().float().cpu().numpy()
        return result

    run.cli(forward)
    runtime = run.runtime
    runtime["after_forward_allocated_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if measurement.error is not None:
        raise RuntimeError(f"the native forward failed: {measurement.error['first_error_line']}")
    run.raise_caught()
    structures = check_structures(output_dir, args.samples, runtime["atom_count"])
    raw_path = output_dir / "coords_raw.npz"
    save_raw(raw_path, raw["samples"], raw["atom_mask"], raw["identity"])
    return {**measurement.metadata, "versions": {**versions(), "torch_cuda": torch.version.cuda},
            "structures": structures, "raw_coordinates": str(raw_path), "weights": ready["assets"]["checkpoint"]["path"],
            "weights_sha256": ready["assets"]["checkpoint"]["sha256"], "gpu_dispatch_verified": True}


class Run:
    """The CLI run of one profile with its patches: the key check at the checkpoint load, the predict step's caught
    errors, the resolved settings and the counts of each forward, and the open modules at a failure."""

    def __init__(self, args: Any, profile: dict[str, Any], measurement: Any, ccd: dict[str, Any],
                 output_dir: Path, accelerator: str = "gpu") -> None:
        self.args, self.profile, self.measurement, self.ccd = args, profile, measurement, ccd
        self.output_dir, self.accelerator = output_dir, accelerator
        self.counters = Counters(profile)
        self.trace = ModuleTrace()
        self.state: dict[str, Any] = dict(calls=0, errors=[], forwards=[])
        self.runtime: dict[str, Any] = {}
        measurement.metadata.update(runtime=self.runtime, kernel_counts=self.counters.counts,
                                    kernel_forwards=self.state["forwards"], kernel_inputs=self.counters.inputs,
                                    chunk_tuning=self.counters.chunk_tuning, cap_values=self.counters.values,
                                    **self.trace.record())

    def checks(self, model: Any, batch: dict) -> None:
        """The checks of the one predict step, before its forward: one query, the seed, the input, the counts, and
        the resolved settings (stop rule 2)."""
        import torch

        from tools.bioir_reference.adapter import openfold3_input_checks

        args = self.args
        self.state["calls"] += 1
        if self.state["calls"] != 1 or len(batch["query_id"]) != 1:
            raise RuntimeError("The wrapper runs exactly one query and one predict step")
        if list(batch["seed"]) != [args.seed]:
            raise RuntimeError(f"The predict step seeded {batch['seed']}, not {[args.seed]}")
        memory_eval = model.config.settings.memory.eval.to_dict()
        self.runtime.update(openfold3_input_checks(batch, self.ccd), trainer_precision=str(model.trainer.precision),
                            grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
                            autocast_enabled=torch.is_autocast_enabled("cuda"),
                            parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
                            num_recycles=int(model.config.architecture.shared.num_recycles),
                            samples=int(model.config.architecture.shared.diffusion.no_full_rollout_samples),
                            steps=int(model.config.architecture.shared.diffusion.no_full_rollout_steps),
                            memory_eval=memory_eval, token_count=int(batch["token_mask"].sum().item()),
                            atom_count=int(batch["atom_mask"].sum().item()), **precision_state(torch))
        self.runtime["resolved"] = check_resolved(self.profile, memory_eval)
        if self.runtime["grad_enabled"] or (self.runtime["num_recycles"], self.runtime["samples"],
                                            self.runtime["steps"]) != (args.recycles, args.samples, args.steps):
            raise RuntimeError(f"The resolved settings differ from the request: {self.runtime}")

    def forward(self, model: Any, batch: dict) -> Any:
        """One measured forward, with its counts and the open modules at a failure."""
        self.trace.attach(model.model)
        self.trace.open.clear()
        before = dict(self.counters.counts)
        try:
            result = self.original_forward(model, batch)
        except BaseException:
            self.trace.fail()
            self.measurement.metadata.update(self.trace.record())
            raise
        self.state["forwards"].append(self.counters.check(before))
        return result

    def cli(self, forward: Any) -> None:
        """`run_openfold predict` in this process, with every patch of the profile."""
        import yaml
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
        from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
        from openfold3.run_openfold import cli

        settings = runner_settings(self.args)
        settings["pl_trainer_args"]["accelerator"] = self.accelerator
        runner_yaml = self.output_dir.parent / f"{self.output_dir.name}_runner.yml"
        runner_yaml.write_text(yaml.safe_dump(settings, sort_keys=False))
        assets = self.measurement.metadata["assets"]
        argv = ["predict", "--query-json", str(Path(self.args.input_file).resolve()),
                "--inference-ckpt-path", assets["checkpoint"]["path"], "--runner-yaml", str(runner_yaml),
                "--use-msa-server", "false", "--use-templates", "false", "--output-dir", str(self.output_dir)]
        self.measurement.metadata.update(argv=argv, runner_yaml=settings)
        metadata, state = self.measurement.metadata, self.state
        original_load = getattr(InferenceExperimentRunner, self.profile["load_hook"])
        original_log = OpenFold3AllAtom._log_predict_exception
        self.original_forward = OpenFold3AllAtom.forward
        profile = self.profile

        def load_state_dict(runner: Any, state_dict: dict) -> Any:
            metadata["raw_checkpoint_keys"] = compare_keys(shapes_of(runner.lightning_module.state_dict()),
                                                           shapes_of(state_dict))
            # The runner's own load is the checked load, so cli_wall_s holds one load of the checkpoint
            keys = load_keys(runner.lightning_module, state_dict, lambda: original_load(runner, state_dict))
            metadata["checkpoint_keys"] = keys
            if not keys["ok"]:
                raise RuntimeError(f"The checkpoint does not match {profile['label']}'s model (stop rule 1 "
                                   f"of gate part 9): {keys}")

        def log_exception(model: Any, error: BaseException, query_id: Any) -> None:
            # The class and the first line only: the exception holds frames, and they hold GPU tensors
            import torch

            state["errors"].append(dict(type=type(error).__name__, oom=isinstance(error, torch.OutOfMemoryError),
                                        line=(str(error).splitlines() or [""])[0][:1000]))
            return original_log(model, error, query_id)

        start = time.perf_counter()
        try:
            with ExitStack() as stack:
                self.counters.patches(stack)
                stack.enter_context(patch.object(InferenceExperimentRunner, profile["load_hook"], load_state_dict))
                stack.enter_context(patch.object(OpenFold3AllAtom, "_log_predict_exception", log_exception))
                stack.enter_context(patch.object(OpenFold3AllAtom, "forward", forward))
                cli.main(args=argv, prog_name="run_openfold", standalone_mode=False)
        finally:
            self.trace.remove()
        self.runtime["cli_wall_s"] = round(time.perf_counter() - start, 3)
        if "checkpoint_keys" not in metadata:
            raise RuntimeError("The CLI loaded the checkpoint without the key check")

    def raise_caught(self, expected: type | None = None) -> None:
        """Raise the first error that the predict step caught (p2.py:504-507), unless it is the expected one."""
        import torch

        errors = [error for error in self.state["errors"] if expected is None or error["type"] != expected.__name__]
        if errors:
            error = errors[0]
            raise (torch.OutOfMemoryError if error["oom"] else RuntimeError)(
                f"The predict step caught and replaced an error: {error['type']}: {error['line']}")
        if self.state["calls"] != 1:
            raise RuntimeError("The CLI skipped the prediction")


def load_keys(module: Any, state_dict: dict, load: Any = None) -> dict[str, Any]:
    """Stop rule 1 through the model's own load: module.load_state_dict runs every load hook of the model, as #318's
    remap of the separate LayerNorm and linear keys onto its fused module (primitives/fused_ln_linear.py:137-169 at
    #318's head). Torch collects the missing and unexpected keys for any strict value, and it raises for a shape
    mismatch at any strict value. The rule is the runner's own: only the version tensor may be missing
    (experiment_runner.py:684-698 at #318's head). The load copies the checkpoint into the module. load replaces
    module.load_state_dict(state_dict, strict=False), for example with the runner's own load, and the keys of its
    last call on module count."""
    keys: dict[str, list[str]] = {}

    def record(_: Any, incompatible: Any) -> None:
        # The root's hook runs last, after its children (torch.nn.Module.load_state_dict), with the whole lists
        keys.update(missing=sorted(incompatible.missing_keys), unexpected=sorted(incompatible.unexpected_keys))

    handle = module.register_load_state_dict_post_hook(record)
    errors: list[str] = []
    try:
        if load is None:
            module.load_state_dict(state_dict, strict=False)
        else:
            load()
    except RuntimeError as error:
        lines = str(error).splitlines()
        errors = [line.strip() for line in lines[1:] if line.strip()] or [(lines or [type(error).__name__])[0]]
    finally:
        handle.remove()
    missing, unexpected = keys.get("missing", []), keys.get("unexpected", [])
    shapes = sorted(match.group(1) for line in errors if (match := re.match(r"size mismatch for (\S+):", line)))
    ok = bool(keys) and set(missing) <= {VERSION_TENSOR} and not unexpected and not errors
    return dict(ok=ok, model_keys=len(module.state_dict()), checkpoint_keys=len(state_dict), missing=missing[:20],
                unexpected=unexpected[:20], shape_mismatch=shapes[:20], errors=errors[:20])


def key_check(profile_name: str, asset_manifest: str | Path, cache_root: str | Path) -> dict[str, Any]:
    """Stop rule 1 on the CPU, as the install's last step: build the PR's model with its variables and load the
    checkpoint through the model's own load hooks (load_keys). The raw key lists of p2.py:536-560 stay as information."""
    profile = {**PROFILES[profile_name], "name": profile_name}
    variables = apply_variables(profile)
    folders = local_folders(cache_root)
    assets = verify_profile_assets(profile, asset_manifest)
    source = clone_identity(profile)
    openfold3 = import_openfold3(source)
    from openfold3.core.utils.checkpoint_loading_utils import get_state_dict_from_checkpoint, load_checkpoint
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig

    output = Path(folders["TMPDIR"]) / "key_check"
    args = type("Args", (), dict(program=profile["program"], seed=1, recycles=3, samples=5, steps=200))()
    config = InferenceExperimentConfig(inference_ckpt_path=Path(assets["checkpoint"]["path"]), **runner_settings(args))
    runner = InferenceExperimentRunner(config, num_diffusion_samples=None, num_model_seeds=None, use_msa_server=False,
                                       use_templates=False, output_dir=output)
    resolved = check_resolved(profile, runner.model_config.settings.memory.eval.to_dict())
    state_dict, _ = get_state_dict_from_checkpoint(load_checkpoint(Path(assets["checkpoint"]["path"])),
                                                   init_from_ema_weights=True)
    # The raw key lists, information only: a load hook may rename the checkpoint's keys
    raw = compare_keys(shapes_of(runner.lightning_module.state_dict()), shapes_of(state_dict))
    keys = load_keys(runner.lightning_module, state_dict)
    return dict(status="ok" if keys["ok"] else "mismatch", profile=profile_name, checkpoint_keys=keys, raw_keys=raw,
                fused_ln_linear=getattr(runner.lightning_module.model, "_use_fused_ln_linear", "absent"),
                resolved=resolved, variables=variables, source=source, openfold3_file=openfold3.__file__,
                openfold3_version=importlib.metadata.version("openfold3"), assets=assets, versions=versions())


class FeaturesChecked(Exception):
    """The CPU check's end of the predict step, after the input checks and before any forward."""


def cpu_check(profile_name: str, args: Any) -> dict[str, Any]:
    """Stop rules 1 and 2 on the CPU: the full CLI run with the profile's patches, up to the first forward.

    It loads the checkpoint through the profile's load hook (the key check), resolves the run's memory settings and
    checks them, and builds the features of the input in this process: its token count, the 2 alignment rows and
    the pinned chemical component file. The forward then raises FeaturesChecked, which the predict step catches.
    """
    profile = {**PROFILES[profile_name], "name": profile_name}
    args.program = profile["program"]
    args.output_dir = Path(args.cache_root) / "cpu_check" / "output"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"{args.output_dir} must be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    measurement = type("CpuMeasurement", (), dict(metadata={}, error=None))()
    ready = setup(args, profile)
    measurement.metadata.update(profile=profile_name, pull_request=profile["pull_request"],
                                head_commit=profile["head"], variables=ready["variables"],
                                native_source=ready["source"], assets=ready["assets"],
                                converted_input=ready["input_record"], deepspeed=deepspeed_state(),
                                openfold3_version=importlib.metadata.version("openfold3"))
    run = Run(args, profile, measurement, ready["ccd"], args.output_dir, accelerator="cpu")

    def forward(self: Any, batch: dict) -> Any:
        run.checks(self, batch)
        raise FeaturesChecked("the CPU check ends before the forward")

    run.cli(forward)
    run.raise_caught(FeaturesChecked)
    runtime = run.runtime
    if runtime.get("token_count") != ready["input_record"]["tokens"]:
        raise RuntimeError(f"The features hold {runtime.get('token_count')} tokens, not the input's "
                           f"{ready['input_record']['tokens']}")
    return dict(status="ok", **{key: value for key, value in measurement.metadata.items()
                                if key not in ("kernel_counts", "kernel_forwards", "kernel_inputs")},
                versions=versions())


def program_from_argv(argv: list[str]) -> str:
    """Pop the leading --profile NAME from argv, so the shared runner's parser never sees it (as
    tools/bioir_reference/gpu.py:25-33 pops --program)."""
    if argv[1:2] != ["--profile"] or len(argv) < 3 or argv[2] not in PROFILES:
        raise SystemExit(f"usage: pr.py --profile {'|'.join(PROFILES)} RUNNER-FLAGS")
    name = argv[2]
    del argv[1:3]
    return name


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    name = program_from_argv(argv)
    if argv[1:2] in (["--key-check"], ["--cpu-check"]):
        import argparse

        parser = argparse.ArgumentParser(description="the CPU checks of a PR's environment (stop rules 1 and 2)")
        parser.add_argument(argv[1], action="store_true")
        parser.add_argument("--asset-manifest", type=Path, required=True)
        parser.add_argument("--cache-root", type=Path, required=True)
        if argv[1] == "--cpu-check":
            parser.add_argument("--input-file", type=Path, required=True)
            parser.add_argument("--record", type=Path, default=Path(sys.prefix) / "cpu_check.json")
        args = parser.parse_args(argv[1:])
        if argv[1] == "--key-check":
            result = key_check(name, args.asset_manifest, args.cache_root)
        else:
            args.seed, args.recycles, args.samples, args.steps, args.warmup = 1, 3, 5, 200, False
            result = cpu_check(name, args)
            args.record.write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["status"] == "ok" else 1
    from tools.tier2_reference.runner import main as runner_main

    return runner_main(PROFILES[name]["program"])


if __name__ == "__main__":
    raise SystemExit(main())
