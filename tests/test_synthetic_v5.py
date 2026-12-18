"""Tests du générateur synthétique v5 (copie exacte).

Couvre : quotas (12 000, graine 20261223, quotas de paires toujours
pairs), génération vérifiée par exécution de toutes les catégories,
consignes courtes/variées, paires minimales (exactement un nombre ou
un nom/chaîne/étiquette diffère, groupes de 2 atomiques), écho d'état
(lignes préservées, témoins intouchés), DEF/CALL exact, TAB.PUSH,
bornes de boucle, rejet par empreintes (évaluation PR #3 et pool
existant), déterminisme, séparation des familles, split par groupe,
manifeste/JSONL/CLI.
"""
import hashlib
import json
import os
import re
from collections import defaultdict

import pytest

from shion_data import synthetic, synthetic_v5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    records, stats = synthetic_v5.generate_dataset(
        quotas=synthetic_v5.scaled_quotas(700))
    return records, stats


def test_quotas_and_scaled_quotas():
    assert synthetic_v5.DEFAULT_COUNT == 12000
    assert synthetic_v5.DEFAULT_SEED == 20261223
    assert sum(synthetic_v5.QUOTAS.values()) == 12000
    # L'attaque v5 : paires minimales d'abord, puis écho d'état.
    assert synthetic_v5.QUOTAS["minimal_pair_number"] == 2400
    assert synthetic_v5.QUOTAS["minimal_pair_name"] == 1800
    assert synthetic_v5.QUOTAS["state_echo"] == 2100
    for total in (14, 70, 700, 4500, 6000, 12000):
        quotas = synthetic_v5.scaled_quotas(total)
        assert sum(quotas.values()) == total
        assert set(quotas) == set(synthetic_v5.QUOTAS)
        for category in synthetic_v5.PAIR_CATEGORIES:
            assert quotas[category] % 2 == 0, (total, category)
    assert synthetic_v5.scaled_quotas(12000) == synthetic_v5.QUOTAS
    with pytest.raises(ValueError):
        synthetic_v5.scaled_quotas(0)
    with pytest.raises(ValueError):
        synthetic_v5.generate_dataset(quotas={"categorie_inconnue": 1})


def test_small_generation_all_categories_verified(dataset):
    records, stats = dataset
    assert stats["accepted"] == 700
    assert stats["rejected_verification"] == 0
    assert stats["verification_rejects_by_subcategory"] == {}
    assert set(stats["by_category"]) == set(synthetic_v5.QUOTAS)
    # 37 sous-catégories : 6 paires-nombre + 7 paires-nom + 5 écho
    # + 5 valeur-d'abord + 5 def/call + 4 liste + 5 boucle.
    assert len(stats["by_subcategory"]) == 37
    assert sum(len(b) for b in synthetic_v5._BUILDERS.values()) == 37
    assert len({r["id"] for r in records}) == len(records)
    assert len({r["prompt_sha256"] for r in records}) == len(records)
    assert len({r["code_sha256"] for r in records}) == len(records)
    for record in records:
        assert record["id"].startswith("uvi-train-v7-v5-")
        assert record["generator_version"] == "v5"
        assert record["grammar"] == "uvi-v7-indent"
        assert record["generator_family"].startswith("train-v5/")
        assert "synthetic_v5" in record["source"]
        assert record["license"].startswith("GPL-3.0")
        assert record["copy_focus"]
        code = _code_of(record)
        assert code.startswith("@UVI\n@SYNTAX INDENT\n")
        # Valeurs à copier : présentes dans la consigne et le code
        # ou la sortie (contrôlé aussi par la vérification).
        prompt = _prompt_of(record)
        output = "\n".join(record["expected_output"])
        for value in record["copied_values"]:
            assert value in prompt
            assert value in code or value in output


def test_short_varied_prompt_stats(dataset):
    _records, stats = dataset
    lengths = stats["prompt_length"]
    assert lengths["chars_median"] <= 120
    assert lengths["chars_max"] <= 320
    assert lengths["share_single_line"] >= 0.95
    assert len(stats["by_register"]) >= 4
    assert set(stats["by_formulation"]) == {
        "minimal_pair", "state_echo", "value_first",
        "def_call_exact", "list_append_exact", "loop_bounds_exact"}


def test_minimal_pairs_exactly_one_element_differs(dataset):
    records, stats = dataset
    groups = _groups(records)
    assert len(groups) == stats["contrast_groups"] > 0
    pair_records = [r for r in records
                    if r["category"] in synthetic_v5.PAIR_CATEGORIES]
    # Toutes les paires sont groupées, aucun singleton de paire.
    assert len(pair_records) == 2 * len(groups)
    for group in groups.values():
        assert len(group) == 2
        assert group[0]["contrast_group"].startswith("cg5-")
        assert len({r["category"] for r in group}) == 1
        assert len({r["subcategory"] for r in group}) == 1
        assert len({r["skeleton"] for r in group}) == 1
        assert sorted(r["variant"] for r in group) == [0, 1]
        assert all(r["group_size"] == 2 for r in group)
        prompts = [_prompt_of(r) for r in group]
        assert prompts[0] != prompts[1]
        # Régurgiter la variante sœur donne une trace fausse.
        assert group[0]["code_sha256"] != group[1]["code_sha256"]
        assert group[0]["expected_output"] != \
            group[1]["expected_output"]
        params = [r["variant_params"] for r in group]
        differing = {key for key in params[0]
                     if params[0][key] != params[1][key]}
        if group[0]["category"] == "minimal_pair_number":
            # Même surface hors chiffres ; un seul nombre diffère
            # (éventuellement répété dans la consigne, ex. argument).
            stripped = [re.sub(r"\d+", "#", p) for p in prompts]
            assert stripped[0] == stripped[1]
            tokens = [re.findall(r"\d+", p) for p in prompts]
            assert len(tokens[0]) == len(tokens[1])
            changes = {(a, b) for a, b in zip(*tokens) if a != b}
            assert len(changes) == 1
            assert len(differing) == 1
        else:
            # Nombres identiques ; un seul paramètre nom/chaîne
            # diffère.
            tokens = [re.findall(r"\d+", p) for p in prompts]
            assert tokens[0] == tokens[1]
            assert len(differing) == 1, (group[0]["subcategory"],
                                         differing)


def test_state_echo_def_call_list_loop(dataset):
    records, _stats = dataset
    for record in records:
        code = _code_of(record)
        if record["category"] == "state_echo":
            for line in record["preserve_lines"]:
                assert line in code.splitlines()
            for name in record["untouched_names"]:
                assert len(re.findall(
                    r"(?m)^\s*%s\s*=" % re.escape(name), code)) == 1
        elif record["category"] == "def_call_exact":
            defs = synthetic_v5.def_names(code)
            calls = synthetic_v5.call_names(code)
            assert defs and calls
            assert set(calls) <= set(defs)
            assert record["variant_params"]["function"] in defs
            assert record["variant_params"]["function"] in \
                _prompt_of(record)
        elif record["category"] == "list_append_exact":
            assert "TAB.PUSH" in code
            assert "TAB " in code
        elif record["category"] == "loop_bounds_exact":
            params = record["variant_params"]
            for key in ("start", "step"):
                assert str(params[key]) in code
            if "end" in params:
                assert str(params["end"]) in code
            if "count" in params:
                assert "%% %d" % params["count"] in code \
                    or "% %d" % params["count"] in code


def test_group_aware_split_keeps_pairs_together(dataset):
    records, _stats = dataset
    train, val = synthetic_v5.group_aware_split(records, seed=3)
    assert len(train) + len(val) == len(records)
    train_groups = {r["contrast_group"] for r in train
                    if r["contrast_group"]}
    val_groups = {r["contrast_group"] for r in val
                  if r["contrast_group"]}
    assert not train_groups & val_groups
    assert not {r["id"] for r in train} & {r["id"] for r in val}


def test_determinism_same_seed_same_records():
    quotas = synthetic_v5.scaled_quotas(140)
    first, _ = synthetic_v5.generate_dataset(seed=42, quotas=quotas)
    second, _ = synthetic_v5.generate_dataset(seed=42, quotas=quotas)
    assert [r["prompt_sha256"] for r in first] == \
        [r["prompt_sha256"] for r in second]
    third, _ = synthetic_v5.generate_dataset(seed=43, quotas=quotas)
    assert [r["prompt_sha256"] for r in first] != \
        [r["prompt_sha256"] for r in third]


def test_fake_eval_and_excluded_hashes_rejected_atomically():
    quotas = {"minimal_pair_number": 20}
    records, _ = synthetic_v5.generate_dataset(seed=7, quotas=quotas)
    victim = records[0]
    group = [r for r in records
             if r["contrast_group"] == victim["contrast_group"]]
    assert len(group) == 2
    # Empreinte d'éval = consigne d'une variante : la paire entière
    # est rejetée, le quota est quand même rempli par d'autres paires.
    kept, stats = synthetic_v5.generate_dataset(
        seed=7, quotas=quotas,
        eval_prompt_hashes={victim["prompt_sha256"]})
    assert stats["accepted"] == 20
    assert stats["rejected_eval_overlap_prompt"] >= 2
    assert not {r["prompt_sha256"] for r in kept} & \
        {r["prompt_sha256"] for r in group}
    # Même chose côté pool existant à exclure (code).
    kept2, stats2 = synthetic_v5.generate_dataset(
        seed=7, quotas=quotas,
        exclude_code_hashes={victim["code_sha256"]})
    assert stats2["accepted"] == 20
    assert stats2["rejected_excluded_overlap"] >= 2
    assert not {r["code_sha256"] for r in kept2} & \
        {r["code_sha256"] for r in group}
    # Et côté trace attendue d'éval.
    kept3, stats3 = synthetic_v5.generate_dataset(
        seed=7, quotas=quotas,
        eval_output_hashes={victim["expected_output_sha256"]})
    assert stats3["accepted"] == 20
    assert stats3["rejected_eval_overlap_output"] >= 2
    assert victim["expected_output_sha256"] not in \
        {r["expected_output_sha256"] for r in kept3}


def test_real_eval_digests_disjoint_pinned_committed():
    # Source partagée avec les lanceurs v4/v5 : les empreintes
    # publiques commitées et épinglées (octets canoniques du sidecar,
    # 200 tâches), jamais un checkout voisin. Aucun skip sur copie
    # fraîche : load_eval_digests échoue fermé si le fichier est
    # absent, tronqué ou différent de l'épingle (revue Ylan PR #10).
    path = os.path.join(ROOT, "shion_data", "data",
                        "eval_digests.json")
    prompt_hashes, output_hashes, count = \
        synthetic_v5.load_eval_digests(path)
    assert count == synthetic.PINNED_EVAL_TASK_COUNT == 200
    assert len(prompt_hashes) == 200 and output_hashes
    records, stats = synthetic_v5.generate_dataset(
        quotas=synthetic_v5.scaled_quotas(350),
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    assert stats["accepted"] == 350
    assert synthetic_v5.overlap_counts(
        records, prompt_hashes, output_hashes) == {
            "prompt_overlap": 0, "expected_output_overlap": 0}


def test_write_jsonl_manifest_and_cli(tmp_path, capsys):
    rc = synthetic_v5.main(["--count", "140",
                            "--out-dir", str(tmp_path)])
    assert rc == 0
    capsys.readouterr()
    jsonl = tmp_path / "data" / "train_v7_v5.jsonl"
    manifest_path = tmp_path / "data" / "train_v7_v5_manifest.json"
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 140
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["example_count"] == 140
    assert manifest["generator"] == "shion_data/synthetic_v5.py"
    assert manifest["training_only"] is True
    assert manifest["file_sha256"] == hashlib.sha256(
        jsonl.read_bytes()).hexdigest()
    assert "corpus" in manifest["provenance"]


def test_generator_family_separation_from_eval(dataset):
    records, _stats = dataset
    families = {r["generator_family"].split("/")[1] for r in records}
    assert families == set(synthetic_v5.QUOTAS)
    assert not families & set(
        synthetic_v5.EVAL_GENERATOR_FAMILIES_EXCLUDED)
    assert all(f.startswith("train-v5/")
               for f in synthetic_v5.TRAIN_GENERATOR_FAMILIES)
