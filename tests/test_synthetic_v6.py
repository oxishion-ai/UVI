"""Tests du générateur synthétique v6 (transfert longueur/composition).

Couvre : quotas (12 000, graine 20261224, quotas de paires toujours
pairs), génération vérifiée par exécution de toutes les catégories,
consignes longues multi-étapes, paires minimales en consigne longue
(groupes de 2 atomiques), état préservé, DEF/CALL exact, rejet par
empreintes (évaluation PR #3 et pool existant), déterminisme,
séparation des familles, split par groupe, manifeste.
"""
import hashlib
import json
import re
from collections import defaultdict

import pytest

from shion_data import synthetic, synthetic_v6


def _code_of(record):
    assistant = record["messages"][2]["content"]
    assert assistant.count("```uvi") == 1
    return assistant.split("```uvi\n", 1)[1].rsplit("\n```", 1)[0] + "\n"


def _prompt_of(record):
    return record["messages"][1]["content"]


def _groups(records):
    groups = defaultdict(list)
    for record in records:
        if record["contrast_group"]:
            groups[record["contrast_group"]].append(record)
    return groups


@pytest.fixture(scope="module")
def dataset():
    records, stats = synthetic_v6.generate_dataset(
        quotas=synthetic_v6.scaled_quotas(700))
    return records, stats


def test_quotas_and_scaled_quotas():
    assert synthetic_v6.DEFAULT_COUNT == 12000
    assert synthetic_v6.DEFAULT_SEED == 20261224
    assert sum(synthetic_v6.QUOTAS.values()) == 12000
    assert synthetic_v6.QUOTAS["long_state_composed"] == 3000
    assert synthetic_v6.QUOTAS["long_def_call_composed"] == 3000
    assert synthetic_v6.QUOTAS["long_minimal_pair"] == 1800
    for total in (10, 100, 700, 4500, 6000, 12000):
        quotas = synthetic_v6.scaled_quotas(total)
        assert sum(quotas.values()) == total
        for category in synthetic_v6.PAIR_CATEGORIES:
            assert quotas[category] % 2 == 0
    with pytest.raises(ValueError):
        synthetic_v6.scaled_quotas(0)


def test_generation_verified_all_categories(dataset):
    records, stats = dataset
    assert stats["accepted"] == 700
    assert stats["rejected_verification"] == 0
    assert set(stats["by_category"]) == set(synthetic_v6.QUOTAS)
    # 18 sous-catégories : 4 état + 4 def/call + 4 boucle + 3 liste
    # + 3 paires longues.
    assert len(stats["by_subcategory"]) == 18
    for record in records:
        assert record["generator_version"] == "v6"
        assert record["generator_family"].startswith("train-v6/")
        code = _code_of(record)
        assert code.startswith("@UVI\n@SYNTAX INDENT\n")
        assert record["prompt_sha256"] == synthetic.prompt_digest(
            _prompt_of(record))
        assert record["code_sha256"] == synthetic.code_digest(code)


def test_long_composed_prompts(dataset):
    records, stats = dataset
    lengths = stats["prompt_length"]
    # Consignes longues : médiane très au-dessus des ~96 car. de la v5.
    assert lengths["chars_median"] >= 280
    assert lengths["chars_min"] >= 170
    assert lengths["chars_max"] <= 1100
    for record in records:
        prompt = _prompt_of(record)
        assert 170 <= len(prompt) <= 1100
        # Format proche éval : rappel de grammaire / bloc demandé.
        assert "```uvi" in prompt


def test_long_minimal_pairs_grouped(dataset):
    records, _stats = dataset
    pair_records = [r for r in records
                    if r["category"] == "long_minimal_pair"]
    groups = _groups(pair_records)
    assert pair_records
    assert len(pair_records) == 2 * len(groups)
    for group in groups.values():
        assert len(group) == 2
        assert group[0]["contrast_group"].startswith("cg6-")
        assert _prompt_of(group[0]) != _prompt_of(group[1])
        assert _code_of(group[0]) != _code_of(group[1])
        assert group[0]["subcategory"] == group[1]["subcategory"]


def test_state_preserved_and_def_call(dataset):
    records, _stats = dataset
    for record in records:
        code = _code_of(record)
        for line in record["preserve_lines"]:
            assert line in code.splitlines()
        for name in record["untouched_names"]:
            assigns = re.findall(r"(?m)^\s*%s\s*=" % re.escape(name),
                                 code)
            assert len(assigns) == 1
        if record["category"] == "long_def_call_composed":
            defs = synthetic_v6.def_names(code)
            calls = synthetic_v6.call_names(code)
            assert defs and calls and set(calls) <= set(defs)


def test_group_aware_split_keeps_pairs_together(dataset):
    records, _stats = dataset
    train, val = synthetic_v6.group_aware_split(records)
    assert len(train) + len(val) == len(records)
    train_groups = {r["contrast_group"] for r in train
                    if r["contrast_group"]}
    val_groups = {r["contrast_group"] for r in val
                  if r["contrast_group"]}
    assert not train_groups & val_groups


def test_eval_and_exclusion_rejection():
    records, _stats = synthetic_v6.generate_dataset(
        quotas={"long_minimal_pair": 20})
    victim = records[0]
    records2, stats2 = synthetic_v6.generate_dataset(
        quotas={"long_minimal_pair": 20},
        eval_prompt_hashes={victim["prompt_sha256"]})
    assert stats2["accepted"] == 20
    assert stats2["rejected_eval_overlap_prompt"] >= 2
    assert victim["prompt_sha256"] not in {
        r["prompt_sha256"] for r in records2}
    records3, stats3 = synthetic_v6.generate_dataset(
        quotas={"long_state_composed": 30},
        exclude_code_hashes={victim["code_sha256"]})
    assert stats3["accepted"] == 30


def test_determinism_and_family_separation():
    a, _ = synthetic_v6.generate_dataset(
        quotas=synthetic_v6.scaled_quotas(120))
    b, _ = synthetic_v6.generate_dataset(
        quotas=synthetic_v6.scaled_quotas(120))
    assert [r["prompt_sha256"] for r in a] == \
        [r["prompt_sha256"] for r in b]
    assert not set(synthetic_v6.TRAIN_GENERATOR_FAMILIES) & set(
        synthetic_v6.EVAL_GENERATOR_FAMILIES_EXCLUDED)


def test_manifest(dataset):
    records, stats = dataset
    manifest = synthetic_v6.build_manifest(
        stats, synthetic_v6.DEFAULT_SEED, "0" * 64,
        {"prompt_overlap": 0, "expected_output_overlap": 0})
    assert manifest["generator_version"] == "v6"
    assert manifest["example_count"] == 700
    assert manifest["subcategory_count"] == 18
    assert "deprecated/do-not-train" in manifest["provenance"]
    json.dumps(manifest)
    payload = "\n".join(json.dumps(r, ensure_ascii=False)
                        for r in records[:3])
    assert hashlib.sha256(payload.encode()).hexdigest()
