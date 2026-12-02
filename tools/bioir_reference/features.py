"""Reuse BioIR's native parser, tokenizer, generators and collators, without an engine."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bionemo_ir.configs import BaseConfig

from tools.tier2_reference.inputs import AF3_AMINO_ACIDS, verify_input


def request_from_query(sequence: str, a3m: str, input_id: str = "query") -> dict[str, Any]:
    """Scope this initial adapter to the Tier 1 single-protein, query-only profile."""
    if not sequence or any(character not in AF3_AMINO_ACIDS for character in sequence):
        raise ValueError("The query must contain standard protein residues")
    lines = [line.strip() for line in a3m.splitlines() if line.strip()]
    if len(lines) != 2 or not lines[0].startswith(">") or lines[1] != sequence:
        raise ValueError("Require one unchanged query alignment, without templates")
    return {"input_id": input_id, "polymers": [{
        "polymer_type": "protein", "chain_id": ["A"], "sequence": sequence,
        "msas": [{"content": a3m, "path": None, "format": "a3m"}],
        "paired_msas": [], "templates": [],
    }]}


def request_from_native(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use the existing source-pinned native input ledger, never invent a new query."""
    record = verify_input(path, "boltz2")
    value = json.loads(Path(path).read_text())  # Existing converter writes JSON-compatible YAML.
    if set(value) != {"version", "sequences"} or value["version"] != 1 or len(value["sequences"]) != 1:
        raise ValueError("Expected the verified Tier 1 query-only native input")
    entry = value["sequences"][0]
    if set(entry) != {"protein"} or set(entry["protein"]) != {"id", "sequence", "msa"}:
        raise ValueError("Unsupported native input profile")
    protein = entry["protein"]
    if protein["id"] != "A" or Path(protein["msa"]).resolve() != Path(record["msa_file"]).resolve():
        raise ValueError("Native chain or MSA path differs from its ledger")
    sequence = protein["sequence"]
    if len(sequence) != record["tokens"] or record.get("alignment") != "query-only" or record.get("templates") != 0:
        raise ValueError("Native input is not the verified query-only profile")
    if hashlib.sha256(sequence.encode()).hexdigest() != record.get("sequence_sha256"):
        raise ValueError("Native sequence differs from its verified ledger")
    return request_from_query(sequence, Path(record["msa_file"]).read_text(), f"n{len(sequence)}"), record


def raw_config(model_key: str) -> BaseConfig:
    """Raw config only. get_pretrained_config queries CUDA and is not a CPU smoke."""
    if model_key == "boltz-2":
        from bionemo_ir.models.boltz2.config import PRETRAINED_CONFIG_REGISTRY

        return PRETRAINED_CONFIG_REGISTRY[model_key]()
    if model_key == "openfold3":
        from bionemo_ir.models.openfold3.config import OpenFold3Config

        return OpenFold3Config()
    raise ValueError(f"Unsupported BioIR model key: {model_key}")


def prepare_features(
    request: dict[str, Any], model_key: str, metadata: dict[str, Any], config: BaseConfig, seed: int,
) -> dict[str, Any]:
    """Run only the three native CPU stages. No build_processor, engine, Ray or model.

    benchmarks-models/bioir/bionemo_ir/pipeline/processor/engine_proc.py:180-261
    benchmarks-models/bioir/bionemo_ir/pipeline/stages/tokenizer_stage.py:45-79
    benchmarks-models/bioir/bionemo_ir/pipeline/stages/feature_generator_stage.py:64-100
    """
    from bionemo_ir.pipeline.stages.feature_generator_stage import FeatureGeneratorUDF
    from bionemo_ir.pipeline.stages.parser_stage import ParserUDF
    from bionemo_ir.pipeline.stages.tokenizer_stage import TokenizerUDF
    from bionemo_ir.registry import get_feature_factory, get_tokenizer

    tokenizer = get_tokenizer(model_key)
    factory = get_feature_factory(model_key)
    generators = {}
    for name, spec in tokenizer.context_generator_specs.items():
        generator = spec.generator(config=config, metadata=metadata)
        generator.required_kwargs = spec.required_kwargs
        generators[name] = generator
    transforms = [spec.transform(config=config, **spec.kwargs) for spec in tokenizer.transform_specs]
    features = []
    for spec in factory.feature_generator_specs:
        generator = spec.functor(config=config, metadata=metadata, **spec.kwargs)
        generator.name = spec.name
        features.append(generator)
    collators = []
    for spec in factory.feature_collator_specs:
        collator = spec.functor(config=config, metadata=metadata, **spec.kwargs)
        collator.name = spec.name
        collators.append(collator)
    common = dict(compute_by_rows=True, drop_keys=[], expected_input_keys=[], update_row=True)
    parser = ParserUDF(**common)
    tokenizer_udf = TokenizerUDF(**common, context_generators=generators,
                                 context_merger_func=tokenizer.context_merger_func, transform_funcs=transforms,
                                 pre_init=factory.pre_init, init_context={"random_seed": seed})
    feature_udf = FeatureGeneratorUDF(**common, feature_generators=features, feature_collators=collators,
                                    features_merger_func=factory.features_merger_func,
                                    pre_init=factory.pre_init, init_context={"random_seed": seed})

    async def stages():
        row = {"record": request, "__record_id": request["input_id"], "random_seed": seed}
        row.update(await parser.udf_for_item(row))
        row.update(await tokenizer_udf.udf_for_item(row))
        return await feature_udf.udf_for_item(row)

    return asyncio.run(stages())


def request_from_query_json(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read the OpenFold3 query JSON that the native OpenFold3 control also reads, and check it against its ledger.

    tools/tier2_reference/inputs.py (convert_openfold3) writes one protein chain A with one main alignment file,
    colabfold_main.a3m, and no paired alignment or template. BioIR gets the same sequence and the same alignment.
    """
    record = verify_input(path, "openfold3-p2")
    value = json.loads(Path(path).read_text())
    if set(value) != {"queries"} or len(value["queries"]) != 1:
        raise ValueError("Expected the verified Tier 1 query-only OpenFold3 input")
    (query,) = value["queries"].values()
    if set(query) != {"chains", "use_msas", "use_main_msas", "use_paired_msas"} or len(query["chains"]) != 1 or (
            query["use_msas"], query["use_main_msas"], query["use_paired_msas"]) != (True, True, False):
        raise ValueError("Unsupported OpenFold3 input profile")
    chain = query["chains"][0]
    if set(chain) != {"molecule_type", "chain_ids", "sequence", "main_msa_file_paths"} or (
            chain["molecule_type"], chain["chain_ids"]) != ("protein", ["A"]):
        raise ValueError("Unsupported OpenFold3 chain profile")
    if [Path(item).resolve() for item in chain["main_msa_file_paths"]] != [Path(record["msa_file"]).resolve()]:
        raise ValueError("OpenFold3 alignment path differs from its ledger")
    sequence = chain["sequence"]
    if len(sequence) != record["tokens"] or record.get("alignment") != "query-only" or record.get("templates") != 0:
        raise ValueError("OpenFold3 input is not the verified query-only profile")
    if hashlib.sha256(sequence.encode()).hexdigest() != record.get("sequence_sha256"):
        raise ValueError("OpenFold3 sequence differs from its verified ledger")
    return request_from_query(sequence, Path(record["msa_file"]).read_text(), f"n{len(sequence)}"), record
