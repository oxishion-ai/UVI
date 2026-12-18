"""Tests du générateur synthétique v3 (conditionnement par la consigne).

Couvre : génération vérifiée par exécution de toutes les catégories,
groupes contrastifs (même squelette, une dimension change), copie de
valeurs et distracteurs, cohérence DEF/CALL, conservation d'état
(lignes préservées, variables intouchées), disjonction par empreintes
vis-à-vis de l'évaluation PR #3 (fausses empreintes + empreintes
publiques épinglées commitées, contrôle obligatoire), split par
groupe, déterminisme, manifeste/JSONL.
"""
import hashlib
import json
import os
import re
from collections import defaultdict

import pytest

from shion_data import synthetic, synthetic_v3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _code_of(record):
    assistant = record["messages"][2]["content"]
    assert assistant.count("```uvi") == 1
    return assistant.split("```uvi\n", 1)[1].rsplit("\n```", 1)[0] + "\n"


@pytest.fixture(scope="module")
def dataset():
    records, stats = synthetic_v3.generate_dataset(
        quotas=synthetic_v3.scaled_quotas(480))
    return records, stats


def test_quotas_and_scaled_quotas():
    assert synthetic_v3.DEFAULT_COUNT == 24000
    assert synthetic_v3.DEFAULT_SEED == 20261221
    assert sum(synthetic_v3.QUOTAS.values()) == 24000
    # Diagnostics volontairement faible (5 %) : génération fidèle d'abord.
    assert synthetic_v3.QUOTAS["diagnostics_repair"] == 1200
    assert synthetic_v3.QUOTAS["contrastive"] == 6000
    assert synthetic_v3.QUOTAS["state_preservation_drills"] == 4800
    for total in (6, 60, 480, 600, 24000, 30000):
        quotas = synthetic_v3.scaled_quotas(total)
        assert sum(quotas.values()) == total
        assert set(quotas) == set(synthetic_v3.QUOTAS)
    assert synthetic_v3.scaled_quotas(24000) == synthetic_v3.QUOTAS
    with pytest.raises(ValueError):
        synthetic_v3.scaled_quotas(0)
    with pytest.raises(ValueError):
        synthetic_v3.generate_dataset(quotas={"categorie_inconnue": 1})


def test_small_generation_all_categories_verified(dataset):
    records, stats = dataset
    assert stats["accepted"] == 480
    assert stats["rejected_verification"] == 0
    assert stats["verification_rejects_by_subcategory"] == {}
    assert set(stats["by_category"]) == set(synthetic_v3.QUOTAS)
    # 46 sous-catégories : 8 par catégorie de conditionnement, 6 en
    # diagnostics.
    assert len(stats["by_subcategory"]) == 46
    assert sum(len(b) for b in synthetic_v3._BUILDERS.values()) == 46
    assert len({r["id"] for r in records}) == len(records)
    assert len({r["prompt_sha256"] for r in records}) == len(records)
    assert len({r["code_sha256"] for r in records}) == len(records)
    for record in records:
        assert record["generator_version"] == "v3"
        assert record["grammar"] == "uvi-v7-indent"
        assert "synthetic_v3" in record["source"]
        assert record["license"].startswith("GPL-3.0")
        assert [m["role"] for m in record["messages"]] == [
            "system", "user", "assistant"]
        assert record["prompt_sha256"] == synthetic.prompt_digest(
            record["messages"][1]["content"])
        assert record["expected_output_sha256"] == \
            synthetic.output_digest(record["expected_output"])
        code = _code_of(record)
        assert code.startswith("@UVI\n@SYNTAX INDENT\n")
        assert record["code_sha256"] == synthetic.code_digest(code)
    # Contrôle indépendant par exécution sur un échantillon (la
    # génération a déjà vérifié chaque exemple : tree-walker + VM).
    for record in records[::40]:
        verified = synthetic.verify_code(_code_of(record),
                                         record["expected_output"])
        assert verified["parse"] and verified["run"]
        assert verified["vm_agree"] and verified["output_match"]


def _groups(records):
    groups = defaultdict(list)
    for record in records:
        if record["contrast_group"]:
            groups[record["contrast_group"]].append(record)
    return groups


def test_contrast_groups_same_skeleton_one_dimension(dataset):
    records, stats = dataset
    groups = _groups(records)
    assert len(groups) == stats["contrast_groups"] > 0
    for group in groups.values():
        assert 2 <= len(group) <= 3
        assert len({r["skeleton"] for r in group}) == 1
        assert len({r["subcategory"] for r in group}) == 1
        assert sorted(r["variant"] for r in group) == \
            list(range(len(group)))
        assert all(r["group_size"] == len(group) for r in group)
        # Les variantes diffèrent vraiment : consigne, code, sortie,
        # paramètres.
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

    # Valeur qui franchit le seuil : tout le reste est identique.
    for group in by_sub["threshold_value_flip"]:
        params = [r["variant_params"] for r in group]
        assert len({p["var"] for p in params}) == 1
        assert len({p["threshold"] for p in params}) == 1
        assert len({p["label_oui"] for p in params}) == 1
        values = [p["value"] for p in params]
        seuil = params[0]["threshold"]
        assert min(values) < seuil <= max(values)

    # Étiquettes échangées : mêmes nombres, branches inversées.
    for group in by_sub["label_swap"]:
        params = [r["variant_params"] for r in group]
        assert len({p["value"] for p in params}) == 1
        assert params[0]["label_oui"] == params[1]["label_non"]
        assert params[0]["label_non"] == params[1]["label_oui"]

    # Nom de fonction : formule et argument identiques, nom différent.
    for group in by_sub["function_name_change"]:
        params = [r["variant_params"] for r in group]
        assert len({p["function"] for p in params}) == len(group)
        assert len({(p["k"], p["c"], p["arg"]) for p in params}) == 1
        for record in group:
            fn = record["variant_params"]["function"]
            assert synthetic_v3.def_names(_code_of(record)) == [fn]
            assert synthetic_v3.call_names(_code_of(record)) == [fn]

    # Cible de mise à jour : même état initial, cible différente.
    for group in by_sub["update_target_change"]:
        params = [r["variant_params"] for r in group]
        assert len({tuple(p["initial"]) for p in params}) == 1
        assert len({p["target"] for p in params}) == len(group)
        assert len({p["delta"] for p in params}) == 1


def test_value_copying_and_distractors(dataset):
    records, _stats = dataset
    checked_forbidden = 0
    for record in records:
        instruction = record["messages"][1]["content"]
        code = _code_of(record)
        output = "\n".join(record["expected_output"])
        for value in record["copied_values"]:
            assert value in instruction, (record["subcategory"], value)
            assert value in code or value in output, \
                (record["subcategory"], value)
        for value in record["forbidden_values"]:
            checked_forbidden += 1
            if value.isdigit():
                assert not re.search(r"(?<!\d)%s(?!\d)" % value, code)
            else:
                assert value not in code
    assert checked_forbidden > 0


def test_def_call_names_match(dataset):
    records, _stats = dataset
    for record in records:
        code = _code_of(record)
        defs = synthetic_v3.def_names(code)
        calls = synthetic_v3.call_names(code)
        assert set(calls) <= set(defs), record["subcategory"]
        if record["category"] == "def_call_consistency":
            assert defs and calls
        if record["subcategory"] == "two_functions_interleaved":
            assert len(set(defs)) == 2
            assert set(calls) == set(defs)
        if record["subcategory"] == "recursive_name":
            # Appel récursif + deux appels externes, même nom partout.
            assert len(set(defs)) == 1
            assert len(calls) == 3
            assert set(calls) == set(defs)


def test_state_preservation_drills_preserve_lines_and_untouched(dataset):
    records, _stats = dataset
    state = [r for r in records
             if r["category"] == "state_preservation_drills"]
    assert state
    for record in state:
        code = _code_of(record)
        code_lines = code.splitlines()
        assert record["preserve_lines"], record["subcategory"]
        for line in record["preserve_lines"]:
            assert line in code_lines, (record["subcategory"], line)
            # L'état initial est aussi donné dans la consigne.
            assert line in record["messages"][1]["content"]
        for name in record["untouched_names"]:
            assigns = re.findall(r"(?m)^\s*%s\s*=" % re.escape(name),
                                 code)
            assert len(assigns) == 1, (record["subcategory"], name)


def test_group_aware_split_keeps_groups_together(dataset):
    records, _stats = dataset
    train, val = synthetic_v3.group_aware_split(records, 0.2, seed=7)
    assert len(train) + len(val) == len(records)
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    train_groups = {r["contrast_group"] for r in train
                    if r["contrast_group"]}
    val_groups = {r["contrast_group"] for r in val
                  if r["contrast_group"]}
    assert train_groups and val_groups
    assert not train_groups & val_groups
    # Taille visée à un groupe près.
    assert abs(len(val) - round(len(records) * 0.2)) <= 2
    train2, val2 = synthetic_v3.group_aware_split(records, 0.2, seed=7)
    assert [r["id"] for r in val] == [r["id"] for r in val2]
    assert synthetic_v3.group_aware_split(records, 0.0)[1] == []
    with pytest.raises(ValueError):
        synthetic_v3.group_aware_split(records, 1.0)


def test_determinism_same_seed_same_records():
    quotas = synthetic_v3.scaled_quotas(120)

    def digest(seed):
        records, _ = synthetic_v3.generate_dataset(seed=seed,
                                                   quotas=quotas)
        payload = "\n".join(json.dumps(r, ensure_ascii=False,
                                       sort_keys=True) for r in records)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    assert digest(4242) == digest(4242)
    assert digest(4242) != digest(4243)


def test_fake_eval_hashes_rejected_atomically():
    quotas = {"contrastive": 30, "value_copying": 10}
    records, _ = synthetic_v3.generate_dataset(seed=11, quotas=quotas)
    grouped = [r for r in records if r["contrast_group"]]
    assert grouped
    banned_prompts = {grouped[0]["prompt_sha256"]}
    banned_outputs = {records[-1]["expected_output_sha256"]}
    records2, stats = synthetic_v3.generate_dataset(
        seed=11, quotas=quotas, eval_prompt_hashes=banned_prompts,
        eval_output_hashes=banned_outputs)
    # Le groupe entier de la variante bannie est rejeté, pas seulement
    # la variante.
    assert stats["rejected_eval_overlap_prompt"] >= 2
    assert stats["rejected_eval_overlap_output"] >= 1
    assert synthetic_v3.overlap_counts(
        records2, banned_prompts, banned_outputs) == {
            "prompt_overlap": 0, "expected_output_overlap": 0}
    assert stats["accepted"] == sum(quotas.values())


def test_real_eval_digests_disjoint_pinned_mandatory():
    # Contrôle obligatoire en CI (revue Ylan PR #8) : empreintes
    # publiques commitées du jeu figé PR #3, épinglées par
    # assert_pinned_eval_source -- aucun checkout voisin requis,
    # aucun test ignoré sur copie fraîche. Empreintes uniquement :
    # le contenu des tâches n'est jamais lu comme gabarit ni comme
    # donnée d'entraînement.
    path = os.path.join(ROOT, "shion_data", "data", "eval_digests.json")
    assert os.path.exists(path), path
    synthetic.assert_pinned_eval_source(path)
    prompt_hashes, output_hashes, count = \
        synthetic_v3.load_eval_digests(path)
    assert count == 200 and len(prompt_hashes) == 200 and output_hashes
    records, stats = synthetic_v3.generate_dataset(
        quotas=synthetic_v3.scaled_quotas(240),
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    assert stats["accepted"] == 240
    assert stats["rejected_verification"] == 0
    assert synthetic_v3.overlap_counts(
        records, prompt_hashes, output_hashes) == {
            "prompt_overlap": 0, "expected_output_overlap": 0}


def test_write_jsonl_and_manifest(dataset, tmp_path):
    records, stats = dataset
    path = tmp_path / "data" / "train_v7_v3.jsonl"
    file_sha = synthetic_v3.write_jsonl(records, path)
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == file_sha
    lines = [json.loads(line) for line in
             payload.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == len(records)
    manifest = synthetic_v3.build_manifest(
        stats, synthetic_v3.DEFAULT_SEED, file_sha,
        {"prompt_overlap": 0, "expected_output_overlap": 0})
    assert manifest["generator_version"] == "v3"
    assert manifest["example_count"] == 480
    assert manifest["seed"] == 20261221
    assert manifest["file_sha256"] == file_sha
    assert manifest["contrast_groups"] == stats["contrast_groups"]
    assert manifest["default_quotas"] == synthetic_v3.QUOTAS
    assert "diagnostics_repair" in manifest["category_rationale"]
    assert manifest["eval_disjointness"]["prompt_overlap"] == 0


def test_generator_family_separation_from_eval(dataset):
    records, stats = dataset
    assert not set(synthetic_v3.TRAIN_GENERATOR_FAMILIES) & set(
        synthetic_v3.EVAL_GENERATOR_FAMILIES_EXCLUDED)
    assert {r["category"] for r in records} <= set(
        synthetic_v3.TRAIN_GENERATOR_FAMILIES)
    assert all(r["generator_family"].startswith("train-v3/")
               for r in records)
    manifest = synthetic_v3.build_manifest(stats, 20261221, "x" * 64, None)
    separation = manifest["generator_family_separation"]
    assert separation["train_families"] == list(
        synthetic_v3.TRAIN_GENERATOR_FAMILIES)
    assert "state_conservation" in separation["eval_families_excluded"]


def test_published_v3_dataset_matches_manifest():
    # Régénération obligatoire avant pytest (revue Ylan PR #8, même
    # règle que v2) : pas d'ignoré sur copie fraîche, le JSONL v3
    # régénéré doit être installé par check_regeneration.
    data = os.path.join(ROOT, "shion_data", "data")
    manifest_path = os.path.join(data, "train_v7_v3_manifest.json")
    dataset_path = os.path.join(data, "train_v7_v3.jsonl")
    assert os.path.exists(manifest_path), manifest_path
    assert os.path.exists(dataset_path), (
        "JSONL synthétique v3 absent : lancer d'abord "
        "`python3 -m shion_data.check_regeneration` "
        "(régénération obligatoire avant pytest)")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    digest = hashlib.sha256()
    count = 0
    with open(dataset_path, "rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                count += 1
    assert count == manifest["example_count"] == 24000
    assert digest.hexdigest() == manifest["file_sha256"]
