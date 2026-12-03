"""CPU tests of each model's offload items (``src/models/<model>/offload_rules.py``): the lists that each model runs
and the lists that it refuses, AF3's logits, MSA, operand and template sum rules among them, and a load by path that imports no torch, as a
front end without torch loads the rules."""

import subprocess
import sys

import pytest

from src.models.af3.offload_rules import RULES as AF3
from src.models.boltz2.offload_rules import RULES as BOLTZ2
from src.models.openfold3.offload_rules import RULES as OPENFOLD3
from src.runtime.legacy.offload_list import OffloadError, Rules, parse, reader_name, run_id
from tests.conftest import REPO

AFTER = "pair:diffusion+confidence"
EVERY = "pair:trunk+diffusion+confidence"
OPERAND = "operand:trunk+confidence"
SUM = "template-sum:trunk"
MODELS = {"af3": AF3, "boltz2": BOLTZ2, "openfold3": OPENFOLD3}

# (model, mode, list, settings) that run: each model's items once in store mode, and AF3's auto and setting rows
LEGAL = [
    ("af3", "store", "none", {}),
    *[(model, "store", text, {}) for model in MODELS for text in (AFTER, EVERY)],
    *[(model, "store", "pair:diffusion", {}) for model in ("af3", "boltz2")],
    ("af3", "auto", "pair:diffusion", {}),
    ("af3", "recompute", "none", {"sampler_bands": "on"}),
    ("af3", "store", "pair:diffusion", {"sampler_bands": "on"}),
    ("af3", "store", EVERY, {"template_output": "whole", "prefetch": 0}),
    ("af3", "recompute", EVERY, {"chain": "none", "prefetch": 3}),
    # decision 8 a: the logits with a pinned pair item, in store mode
    ("af3", "store", f"{AFTER},logits:diffusion", {}),
    ("af3", "store", f"{EVERY},logits:diffusion", {}),
    ("af3", "store", f"{EVERY},logits:diffusion", {"chain": "none"}),
    # the MSA in host memory during its pair updates, beside the pair in host memory in the trunk
    ("af3", "recompute", f"{EVERY},msa:trunk", {}),
    ("af3", "store", f"{EVERY},logits:diffusion,msa:trunk", {"chain": "none"}),
    # operand b in host memory in the tile schedule, beside the pair in host memory in the trunk, with chain none
    ("af3", "store", f"{EVERY},{OPERAND}", {"chain": "none"}),
    ("af3", "recompute", f"{EVERY},msa:trunk,{OPERAND}", {"chain": "none", "prefetch": 2}),
    ("af3", "store", f"{EVERY},logits:diffusion,msa:trunk,{OPERAND}", {"chain": "none"}),
    # the template sum in host memory, beside the pair in host memory in the trunk, with the output product in bands
    ("af3", "store", f"{EVERY},{SUM}", {}),
    ("af3", "recompute", f"{EVERY},msa:trunk,{SUM}", {"template_output": "bands", "prefetch": 0}),
    ("af3", "store", f"{EVERY},logits:diffusion,msa:trunk,{OPERAND},{SUM}", {"chain": "none"}),   # gate 25's end state
]

# (model, mode, list, settings, the rule's words) that each model refuses
REFUSED = [
    ("af3", "store", "pair:trunk", {}, "not one that this model runs"),
    ("af3", "store", "pair:trunk+diffusion", {}, "not one that this model runs"),
    ("af3", "store", "pair:confidence", {}, "not one that this model runs"),
    ("af3", "store", "msa:trunk", {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", f"{AFTER},msa:trunk", {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", "pair:diffusion,msa:trunk", {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "auto", f"{EVERY},msa:trunk", {}, "--mode auto has no memory table"),
    # the operand item needs the pair in the trunk (rule 11), an explicit --chain none (rule 12) and no auto (rule 5)
    ("af3", "store", OPERAND, {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", f"{AFTER},{OPERAND}", {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", f"{EVERY},{OPERAND}", {}, "needs --chain none"),
    ("af3", "recompute", f"{EVERY},msa:trunk,{OPERAND}", {"chain": "all"}, "needs --chain none"),
    ("af3", "auto", f"{EVERY},{OPERAND}", {}, "--mode auto has no memory table"),
    ("af3", "store", "operand:trunk", {}, "not one that this model runs"),
    *[(model, "store", f"{EVERY},{OPERAND}", {"chain": "none"}, "not one that this model runs")
      for model in ("boltz2", "openfold3")],
    # the template sum needs the pair in the trunk (rule 11), the output product in bands (rule 12) and no auto (rule 5)
    ("af3", "store", SUM, {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", f"{AFTER},{SUM}", {}, "needs pair:trunk\\+diffusion\\+confidence"),
    ("af3", "store", f"{EVERY},{SUM}", {"template_output": "whole"}, "needs --template-output bands"),
    ("af3", "auto", f"{EVERY},{SUM}", {}, "--mode auto has no memory table"),
    ("af3", "store", "template-sum:diffusion", {}, "not one that this model runs"),
    *[(model, "store", f"{EVERY},{SUM}", {}, "not one that this model runs")
      for model in ("boltz2", "openfold3")],
    *[(model, "store", f"{EVERY},msa:trunk", {}, "not one that this model runs")
      for model in ("boltz2", "openfold3")],
    ("af3", "auto", AFTER, {}, "--mode auto has no memory table"),
    ("af3", "auto", "none", {"sampler_bands": "on"}, "--mode auto has no memory table"),
    ("af3", "store", AFTER, {"sampler_bands": "on"}, "takes no --sampler-bands"),
    ("af3", "store", AFTER, {"chain": "none"}, "needs a pair item with the trunk"),
    ("af3", "store", "pair:diffusion", {"template_output": "whole"}, "needs a pair item with the trunk"),
    ("af3", "recompute", "none", {"prefetch": 0}, "needs a pair item with the trunk"),
    # decision 8 a: the logits need a pinned pair item (rule 11), store mode (rule 6) and no auto (rule 5)
    ("af3", "store", "logits:diffusion", {}, "needs pair:diffusion\\+confidence or pair:trunk"),
    ("af3", "store", "logits:diffusion", {"sampler_bands": "on"}, "needs pair:diffusion\\+confidence or pair:trunk"),
    ("af3", "store", "pair:diffusion,logits:diffusion", {}, "needs pair:diffusion\\+confidence or pair:trunk"),
    ("af3", "store", "pair:diffusion,logits:diffusion", {"sampler_bands": "on"},
     "needs pair:diffusion\\+confidence or pair:trunk"),
    ("af3", "recompute", f"{AFTER},logits:diffusion", {}, "--mode recompute refuses"),
    ("af3", "recompute", f"{EVERY},logits:diffusion", {}, "--mode recompute refuses"),
    ("af3", "auto", f"{AFTER},logits:diffusion", {}, "--mode auto has no memory table"),
    ("af3", "auto", f"{EVERY},logits:diffusion", {}, "--mode auto has no memory table"),
    ("boltz2", "store", "pair:trunk", {}, "not one that this model runs"),
    ("boltz2", "store", "logits:diffusion", {}, "not one that this model runs"),
    ("boltz2", "store", "none", {"sampler_bands": "on"}, "this model has no --sampler-bands"),
    ("boltz2", "store", EVERY, {"template_output": "whole"}, "this model has no --template-output"),
    ("boltz2", "store", EVERY, {"prefetch": 0}, "this model has no --prefetch"),
    *[("openfold3", "store", text, {}, "not one that this model runs")
      for text in ("pair:diffusion", "logits:diffusion")],
]


@pytest.mark.parametrize(("model", "mode", "text", "settings"), LEGAL)
def test_each_model_runs_its_lists(model, mode, text, settings):
    offload = parse(text, MODELS[model], mode=mode, **settings)
    assert offload.text == text and offload.chain == settings.get("chain", "all" if text.startswith(EVERY) else None)


@pytest.mark.parametrize(("model", "mode", "text", "settings", "match"), REFUSED)
def test_each_model_refuses_the_lists_it_cannot_run(model, mode, text, settings, match):
    with pytest.raises(OffloadError, match=match):
        parse(text, MODELS[model], mode=mode, **settings)


def test_the_msa_item_sorts_last_and_names_itself_in_the_id_and_the_words():
    offload = parse(f"msa:trunk,logits:diffusion,{EVERY}", AF3, mode="store", chain="none")
    assert offload.text == f"{EVERY},logits:diffusion,msa:trunk" and offload.phases("msa") == ("trunk",)
    assert run_id("", "store", offload) == "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-chainnone"
    assert reader_name("store", offload).endswith(" + MSA in host memory in the trunk phase + no chained passes")


def test_the_operand_and_template_sum_items_sort_last_and_name_themselves_in_the_id_and_the_words():
    offload = parse(f"{OPERAND},msa:trunk,{EVERY}", AF3, mode="store", chain="none")
    assert offload.text == f"{EVERY},msa:trunk,{OPERAND}" and offload.phases("operand") == ("trunk", "confidence")
    assert run_id("", "store", offload) == "S-offload-pair-trunk-diffusion-confidence-msa-trunk-operand-trunk-confidence-chainnone"
    assert reader_name("store", offload).endswith(" + operand b in host memory in the trunk and confidence phases + no "
                                                  "chained passes")
    offload = parse(f"{SUM},{OPERAND},{EVERY}", AF3, mode="store", chain="none")
    assert offload.text == f"{EVERY},{OPERAND},{SUM}" and offload.phases("template-sum") == ("trunk",)
    assert run_id("", "store", offload).endswith("-operand-trunk-confidence-template-sum-trunk-chainnone")
    assert " + template sum in host memory in the trunk phase + " in reader_name("store", offload)


def test_the_pinned_pair_items_run_the_sampler_in_bands_in_af3_only():
    for text in (AFTER, EVERY):
        assert parse(text, AF3, mode="store").sampler_bands
        assert not parse(text, BOLTZ2, mode="store").sampler_bands
    assert not parse("pair:diffusion", AF3, mode="store").sampler_bands


def test_the_rules_load_by_path_without_torch():
    """One process loads each model's rules file by path, as a front end without torch does."""
    paths = {model: str(REPO / "src/models" / model / "offload_rules.py") for model in MODELS}
    code = ("import importlib.util, sys\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            f"for model, path in {paths!r}.items():\n"
            "    spec = importlib.util.spec_from_file_location(f'offload_rules_{model}', path)\n"
            "    module = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(module)\n"
            "    print(model, sorted(module.RULES.items))\n"
            "assert 'torch' not in sys.modules, 'torch'\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [f"{model} {sorted(rules.items)}" for model, rules in MODELS.items()]
    assert all(isinstance(rules, Rules) for rules in MODELS.values())
