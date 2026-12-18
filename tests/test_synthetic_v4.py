"""Tests du générateur synthétique v4 (consignes courtes/variées).

Couvre : quotas (18 000, graine 20261222), génération vérifiée par
exécution de toutes les catégories, statistiques de longueur des
consignes (courtes, une ligne, registres variés), groupes
anti-régurgitation (même surface, un élément change), rejet par
empreintes (évaluation PR #3 et pool existant à exclure),
déterminisme, séparation des familles de générateurs, split par
groupe, manifeste/JSONL/CLI.
"""
import hashlib
import json
import os
import re
import statistics
from collections import defaultdict

import pytest

from shion_data import synthetic, synthetic_v3, synthetic_v4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _code_of(record):
    assistant = record["messages"][2]["content"]
    assert assistant.count("```uvi") == 1
    return assistant.split("```uvi\n", 1)[1].rsplit("\n```", 1)[0] + "\n"


def _prompt_of(record):
    return record["messages"][1]["content"]


@pytest.fixture(scope="module")
def dataset():
    records, stats = synthetic_v4.generate_dataset(
        quotas=synthetic_v4.scaled_quotas(700))
    return records, stats


def test_quotas_and_scaled_quotas():
    assert synthetic_v4.DEFAULT_COUNT == 18000
    assert synthetic_v4.DEFAULT_SEED == 20261222
    assert sum(synthetic_v4.QUOTAS.values()) == 18000
    # L'attaque v4 : court + anti-régurgitation d'abord.
    assert synthetic_v4.QUOTAS["terse_prompts"] == 3600
    assert synthetic_v4.QUOTAS["anti_regurgitation_contrastive"] == 3600
    assert synthetic_v4.QUOTAS["paraphrase_varied"] == 2700
    assert synthetic_v4.QUOTAS["instruction_first_copying"] == 2700
    for total in (7, 70, 700, 2000, 18000, 24000):
        quotas = synthetic_v4.scaled_quotas(total)
        assert sum(quotas.values()) == total
        assert set(quotas) == set(synthetic_v4.QUOTAS)
    assert synthetic_v4.scaled_quotas(18000) == synthetic_v4.QUOTAS
    with pytest.raises(ValueError):
        synthetic_v4.scaled_quotas(0)
    with pytest.raises(ValueError):
        synthetic_v4.generate_dataset(quotas={"categorie_inconnue": 1})


def test_small_generation_all_categories_verified(dataset):
    records, stats = dataset
    assert stats["accepted"] == 700
    assert stats["rejected_verification"] == 0
    assert stats["verification_rejects_by_subcategory"] == {}
    assert set(stats["by_category"]) == set(synthetic_v4.QUOTAS)
    # 46 sous-catégories : 8 terse + 6 paraphrase + 6 instruction-first
    # + 6 minimal + 8 anti-régurgitation + 6 état/composé + 6 def/call.
    assert len(stats["by_subcategory"]) == 46
    assert sum(len(b) for b in synthetic_v4._BUILDERS.values()) == 46
    assert len({r["id"] for r in records}) == len(records)
    assert len({r["prompt_sha256"] for r in records}) == len(records)
    assert len({r["code_sha256"] for r in records}) == len(records)
    for record in records:
        assert record["id"].startswith("uvi-train-v7-v4-")
        assert record["generator_version"] == "v4"
        assert record["grammar"] == "uvi-v7-indent"
        assert "synthetic_v4" in record["source"]
        assert record["license"].startswith("GPL-3.0")
        assert record["generator_family"].startswith("train-v4/")
        # Même format de messages que v3.
        assert [m["role"] for m in record["messages"]] == [
            "system", "user", "assistant"]
        assert record["messages"][0]["content"] == \
            synthetic.SYSTEM_PROMPT
        prompt = _prompt_of(record)
        assert record["prompt_sha256"] == synthetic.prompt_digest(prompt)
        assert record["prompt_chars"] == len(prompt)
        assert record["prompt_words"] == len(prompt.split())
        assert record["prompt_lines"] == prompt.count("\n") + 1
        assert record["formulation"] and record["register"]
        assert record["expected_output_sha256"] == \
            synthetic.output_digest(record["expected_output"])
        code = _code_of(record)
        assert code.startswith("@UVI\n@SYNTAX INDENT\n")
        assert record["code_sha256"] == synthetic.code_digest(code)
        # Copie exacte / distracteurs, comme en v3.
        output = "\n".join(record["expected_output"])
        for value in record["copied_values"]:
            assert value in prompt, (record["subcategory"], value)
            assert value in code or value in output, \
                (record["subcategory"], value)
        for value in record["forbidden_values"]:
            if value.isdigit():
                assert not re.search(r"(?<!\d)%s(?!\d)" % value, code)
            else:
                assert value not in code
        # Tout CALL vise un DEF du même programme.
        assert set(synthetic_v4.call_names(code)) <= set(
            synthetic_v4.def_names(code)), record["subcategory"]
    # Contrôle indépendant par exécution sur un échantillon (la
    # génération a déjà vérifié chaque exemple : tree-walker + VM).
    for record in records[::35]:
        verified = synthetic.verify_code(_code_of(record),
                                         record["expected_output"])
        assert verified["parse"] and verified["run"]
        assert verified["vm_agree"] and verified["output_match"]


def test_short_prompt_length_stats(dataset):
    records, stats = dataset
    length = stats["prompt_length"]
    assert length == synthetic_v4.prompt_length_stats(records)
    # v3 : médiane ~340 caractères. v4 vise beaucoup plus court.
    assert length["chars_median"] <= 130
    assert length["share_chars_le_120"] >= 0.5
    assert length["share_chars_le_170"] >= 0.8
    assert length["share_single_line"] >= 0.9
    # Catégorie terse : une ligne, courte, sans suffixe de format.
    terse = [r for r in records if r["category"] == "terse_prompts"]
    assert terse
    assert all(r["prompt_lines"] == 1 for r in terse)
    assert all(r["prompt_chars"] <= 170 for r in terse)
    assert statistics.median(r["prompt_chars"] for r in terse) <= 90
    assert not any("bloc ```uvi" in _prompt_of(r) for r in terse)
    # Registres et formulations variés, présents dans les métadonnées.
    assert {"terse", "fragment", "question", "informal", "formal",
            "neutral", "spec_list"} <= set(stats["by_register"])
    assert set(stats["by_formulation"]) == {
        "terse", "paraphrase", "instruction_first", "minimal_trace",
        "contrastive_surface", "state_composed", "def_call_short"}
    # Les paraphrases couvrent plusieurs registres à elles seules.
    para_registers = {r["register"] for r in records
                      if r["category"] == "paraphrase_varied"}
    assert {"informal", "formal", "spec_list", "question"} <= \
        para_registers
    # Programmes minimaux : corps court, trace exacte non vide.
    for record in records:
        if record["category"] == "minimal_exact_trace":
            body = _code_of(record).splitlines()[2:]
            assert 2 <= len(body) <= 7, record["subcategory"]
            assert record["expected_output"]


def _groups(records):
    groups = defaultdict(list)
    for record in records:
        if record["contrast_group"]:
            groups[record["contrast_group"]].append(record)
    return groups


def test_anti_regurgitation_groups_same_surface(dataset):
    records, stats = dataset
    groups = _groups(records)
    assert len(groups) == stats["contrast_groups"] > 0
    for group in groups.values():
        assert all(r["category"] == "anti_regurgitation_contrastive"
                   for r in group)
        assert all(r["contrast_group"].startswith("cg4-")
                   for r in group)
        assert 2 <= len(group) <= 3
        assert len({r["skeleton"] for r in group}) == 1
        assert len({r["subcategory"] for r in group}) == 1
        assert sorted(r["variant"] for r in group) == \
            list(range(len(group)))
        assert all(r["group_size"] == len(group) for r in group)
        # Régurgiter une variante sœur donne une trace fausse.
        assert len({r["prompt_sha256"] for r in group}) == len(group)
        assert len({r["code_sha256"] for r in group}) == len(group)
        assert len({tuple(r["expected_output"]) for r in group}) == \
            len(group)
        params = [json.dumps(r["variant_params"], sort_keys=True)
                  for r in group]
        assert len(set(params)) == len(group)

    by_sub = defaultdict(list)
    for group in groups.values():
        by_sub[group[0]["subcategory"]].append(group)
    assert len(by_sub) == 8

    # Même surface, valeur qui franchit le seuil.
    for group in by_sub["same_shape_value_flip"]:
        params = [r["variant_params"] for r in group]
        assert len({p["threshold"] for p in params}) == 1
        values = [p["value"] for p in params]
        assert min(values) < params[0]["threshold"] <= max(values)

    # Même surface, seul l'opérateur change.
    for group in by_sub["same_shape_operator"]:
        params = [r["variant_params"] for r in group]
        assert len({(p["a"], p["b"]) for p in params}) == 1
        assert {p["operator"] for p in params} == {"+", "*", "-"}

    # Étiquettes échangées, nombres identiques.
    for group in by_sub["same_shape_label_swap"]:
        params = [r["variant_params"] for r in group]
        assert len({p["value"] for p in params}) == 1
        assert params[0]["label_oui"] == params[1]["label_non"]
        assert params[0]["label_non"] == params[1]["label_oui"]

    # Cible de mise à jour : même état, cible différente, témoins
    # intouchés affectés une seule fois.
    for group in by_sub["same_shape_update_target"]:
        params = [r["variant_params"] for r in group]
        assert len({tuple(p["initial"]) for p in params}) == 1
        assert len({p["target"] for p in params}) == len(group)
        for record in group:
            code = _code_of(record)
            for name in record["untouched_names"]:
                assert len(re.findall(
                    r"(?m)^\s*%s\s*=" % re.escape(name), code)) == 1

    # Direction de boucle : monte/descend, mêmes nombres.
    for group in by_sub["same_shape_loop_direction"]:
        params = [r["variant_params"] for r in group]
        assert {p["direction"] for p in params} == {"monte", "descend"}
        assert len({(p["start"], p["step"], p["count"])
                    for p in params}) == 1

    # Nom de fonction : formule et argument identiques.
    for group in by_sub["same_shape_function_name"]:
        params = [r["variant_params"] for r in group]
        assert len({p["function"] for p in params}) == len(group)
        assert len({(p["k"], p["c"], p["arg"]) for p in params}) == 1
        for record in group:
            fn = record["variant_params"]["function"]
            assert synthetic_v4.def_names(_code_of(record)) == [fn]
            assert synthetic_v4.call_names(_code_of(record)) == [fn]

    # Ordre du tableau inversé : mêmes valeurs, premier/dernier
    # échangés.
    for group in by_sub["same_shape_array_order"]:
        first, second = (r["variant_params"]["values"] for r in group)
        assert second == list(reversed(first))


def test_def_call_short_and_state_preservation(dataset):
    records, _stats = dataset
    for record in records:
        if record["category"] == "def_call_short":
            code = _code_of(record)
            defs = synthetic_v4.def_names(code)
            calls = synthetic_v4.call_names(code)
            assert defs and calls
            assert set(calls) <= set(defs)
            assert record["prompt_lines"] == 1
            if record["subcategory"] == "short_two_functions":
                assert len(set(defs)) == 2
                assert set(calls) == set(defs)
            if record["subcategory"] == "short_recursive":
                assert len(set(defs)) == 1
                assert len(calls) == 3
        if record["category"] == "state_and_composed":
            code = _code_of(record)
            assert record["preserve_lines"], record["subcategory"]
            for line in record["preserve_lines"]:
                assert line in code.splitlines()
            for name in record["untouched_names"]:
                assert len(re.findall(
                    r"(?m)^\s*%s\s*=" % re.escape(name), code)) == 1


def test_group_aware_split_keeps_groups_together(dataset):
    records, _stats = dataset
    train, val = synthetic_v4.group_aware_split(records, 0.2, seed=7)
    assert len(train) + len(val) == len(records)
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    train_groups = {r["contrast_group"] for r in train
                    if r["contrast_group"]}
    val_groups = {r["contrast_group"] for r in val
                  if r["contrast_group"]}
    assert train_groups and val_groups
    assert not train_groups & val_groups
    assert abs(len(val) - round(len(records) * 0.2)) <= 2
    train2, val2 = synthetic_v4.group_aware_split(records, 0.2, seed=7)
    assert [r["id"] for r in val] == [r["id"] for r in val2]
    assert synthetic_v4.group_aware_split(records, 0.0)[1] == []
    with pytest.raises(ValueError):
        synthetic_v4.group_aware_split(records, 1.0)
    # Compatible pool combiné v3+v4 : ids de groupe sans collision.
    v3_records, _ = synthetic_v3.generate_dataset(
        quotas={"contrastive": 30})
    mixed = records + v3_records
    train, val = synthetic_v4.group_aware_split(mixed, 0.2, seed=3)
    assert len(train) + len(val) == len(mixed)
    assert not ({r["contrast_group"] for r in train
                 if r["contrast_group"]}
                & {r["contrast_group"] for r in val
                   if r["contrast_group"]})


def test_determinism_same_seed_same_records():
    quotas = synthetic_v4.scaled_quotas(140)

    def digest(seed):
        records, _ = synthetic_v4.generate_dataset(seed=seed,
                                                   quotas=quotas)
        payload = "\n".join(json.dumps(r, ensure_ascii=False,
                                       sort_keys=True) for r in records)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    assert digest(4242) == digest(4242)
    assert digest(4242) != digest(4243)


def test_fake_eval_and_excluded_hashes_rejected_atomically():
    quotas = {"anti_regurgitation_contrastive": 30, "terse_prompts": 10}
    records, _ = synthetic_v4.generate_dataset(seed=11, quotas=quotas)
    grouped = [r for r in records if r["contrast_group"]]
    assert grouped
    banned_prompts = {grouped[0]["prompt_sha256"]}
    banned_outputs = {records[-1]["expected_output_sha256"]}
    records2, stats = synthetic_v4.generate_dataset(
        seed=11, quotas=quotas, eval_prompt_hashes=banned_prompts,
        eval_output_hashes=banned_outputs)
    # Le groupe entier de la variante bannie est rejeté.
    assert stats["rejected_eval_overlap_prompt"] >= 2
    assert stats["rejected_eval_overlap_output"] >= 1
    assert synthetic_v4.overlap_counts(
        records2, banned_prompts, banned_outputs) == {
            "prompt_overlap": 0, "expected_output_overlap": 0}
    assert stats["accepted"] == sum(quotas.values())

    # Pool existant (ex. v3) : empreintes consigne/code exclues.
    excluded_prompts = {r["prompt_sha256"] for r in records}
    excluded_codes = {r["code_sha256"] for r in records}
    records3, stats3 = synthetic_v4.generate_dataset(
        seed=11, quotas=quotas,
        exclude_prompt_hashes=excluded_prompts,
        exclude_code_hashes=excluded_codes)
    # Au moins toute la première catégorie régénérée à l'identique
    # est rejetée (le flux RNG des suivantes diverge ensuite).
    assert stats3["rejected_excluded_overlap"] >= quotas[
        "anti_regurgitation_contrastive"]
    assert stats3["accepted"] == sum(quotas.values())
    assert not {r["prompt_sha256"] for r in records3} & excluded_prompts
    assert not {r["code_sha256"] for r in records3} & excluded_codes


def test_real_eval_digests_disjoint():
    # Source partagée avec le lanceur v4 : les empreintes publiques
    # commitées et épinglées (SHA du tasks_public.jsonl de la PR #3),
    # jamais un checkout voisin. Aucun skip sur copie fraîche :
    # load_eval_digests échoue fermé si le fichier est absent,
    # tronqué ou différent de l'épingle.
    path = os.path.join(ROOT, "shion_data", "data", "eval_digests.json")
    # Empreintes uniquement : jamais de gabarit ni de contenu.
    prompt_hashes, output_hashes, count = \
        synthetic_v4.load_eval_digests(path)
    assert count == synthetic.PINNED_EVAL_TASK_COUNT
    assert prompt_hashes and output_hashes
    records, stats = synthetic_v4.generate_dataset(
        quotas=synthetic_v4.scaled_quotas(280),
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    assert stats["accepted"] == 280
    assert stats["rejected_verification"] == 0
    assert synthetic_v4.overlap_counts(
        records, prompt_hashes, output_hashes) == {
            "prompt_overlap": 0, "expected_output_overlap": 0}


def test_write_jsonl_manifest_and_cli(dataset, tmp_path, capsys):
    records, stats = dataset
    path = tmp_path / "data" / "train_v7_v4.jsonl"
    file_sha = synthetic_v4.write_jsonl(records, path)
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == file_sha
    lines = [json.loads(line) for line in
             payload.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == len(records)
    manifest = synthetic_v4.build_manifest(
        stats, synthetic_v4.DEFAULT_SEED, file_sha,
        {"prompt_overlap": 0, "expected_output_overlap": 0})
    assert manifest["generator_version"] == "v4"
    assert manifest["example_count"] == 700
    assert manifest["seed"] == 20261222
    assert manifest["file_sha256"] == file_sha
    assert manifest["contrast_groups"] == stats["contrast_groups"]
    assert manifest["default_quotas"] == synthetic_v4.QUOTAS
    assert manifest["prompt_length"]["chars_median"] <= 130
    assert "terse_prompts" in manifest["category_rationale"]
    assert manifest["eval_disjointness"]["prompt_overlap"] == 0

    # CLI : petit compte, pool exclu = le JSONL ci-dessus.
    out_dir = tmp_path / "out"
    rc = synthetic_v4.main([
        "--count", "70", "--out-dir", str(out_dir),
        "--exclude-jsonl", str(path)])
    assert rc == 0
    capsys.readouterr()
    cli_records = [json.loads(line) for line in
                   (out_dir / "data" / "train_v7_v4.jsonl")
                   .read_text(encoding="utf-8").splitlines() if line]
    assert len(cli_records) == 70
    assert not {r["prompt_sha256"] for r in cli_records} & \
        {r["prompt_sha256"] for r in records}
    cli_manifest = json.loads(
        (out_dir / "data" / "train_v7_v4_manifest.json")
        .read_text(encoding="utf-8"))
    assert cli_manifest["example_count"] == 70
    assert cli_manifest["excluded_pools"]["files"] == {
        "train_v7_v4.jsonl": 700}


def test_generator_family_separation_from_eval(dataset):
    records, stats = dataset
    assert not set(synthetic_v4.QUOTAS) & set(
        synthetic_v4.EVAL_GENERATOR_FAMILIES_EXCLUDED)
    assert all(family.startswith("train-v4/")
               for family in synthetic_v4.TRAIN_GENERATOR_FAMILIES)
    assert {r["category"] for r in records} <= set(synthetic_v4.QUOTAS)
    assert all(r["generator_family"].startswith("train-v4/")
               for r in records)
    # Familles disjointes aussi des catégories v3 (nouveaux gabarits).
    assert not set(synthetic_v4.QUOTAS) & set(synthetic_v3.QUOTAS)
    manifest = synthetic_v4.build_manifest(stats, 20261222, "x" * 64,
                                           None)
    separation = manifest["generator_family_separation"]
    assert separation["train_families"] == list(
        synthetic_v4.TRAIN_GENERATOR_FAMILIES)
    assert "state_conservation" in separation["eval_families_excluded"]
    assert "historical corpus" in manifest["provenance"]
