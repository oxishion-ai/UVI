import re

import pytest

from shion_data.qwen_micro_comparison_evaluator import (
    BACKENDS, backend_settings, format_prompt, imposed_signature,
    load_panel, main, merge_separate_reports, run_backend,
    run_comparison, score)
from shion_data.synthetic import SYSTEM_PROMPT


def _records():
    records, _anchor = load_panel()
    return records


def _reference(record):
    return record["messages"][2]["content"]


def test_fake_path_24_plus_24_prompts_and_settings():
    records = _records()
    seen = {label: [] for label in BACKENDS}

    def make(label):
        def fake(prompt, settings):
            seen[label].append((prompt, settings))
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        return fake

    results = run_comparison(
        records, {label: make(label) for label in BACKENDS})
    for label in BACKENDS:
        assert results[label]["generations"] == 24
        assert len(seen[label]) == 24
        assert [r["id"] for r in results[label]["rows"]] == \
            [r["id"] for r in records]
        assert all(s == backend_settings(label)
                   for _p, s in seen[label])
        assert results[label]["aggregate"]["triple_intersection"] == 0
        assert results[label]["aggregate"]["full_compliance"] == 0
    # Micro : consigne seule ; Qwen : SYSTEM_PROMPT + consigne.
    assert seen["micro_v5"][0][0] == \
        records[0]["messages"][1]["content"]
    assert seen["qwen2_5_coder_7b"][0][0].startswith(SYSTEM_PROMPT)
    assert records[0]["messages"][1]["content"] in \
        seen["qwen2_5_coder_7b"][0][0]
    assert format_prompt("micro_v5", records[0]) != \
        format_prompt("qwen2_5_coder_7b", records[0])
    paired = results["paired_micro_to_qwen"]["total"]
    assert paired["triple_intersection"]["n"] == 24
    assert paired["full_compliance"]["n"] == 24


def test_reference_passes_all_controls_24():
    for record in _records():
        row = score(record, _reference(record))
        assert row["parse"] and row["run"]
        assert row["vm_faithful_dev"]
        assert row["structural_compliance"]
        assert row["structural_scoped_imposed"]
        assert row["imposed_name_compliance"]
        assert row["signature_compliance"]
        assert row["semantic_check_passed"]
        assert row["triple_intersection"]
        assert row["full_compliance"]


def test_renamed_coherent_function_fails_name_and_signature_only():
    record = _records()[0]
    name, _params = imposed_signature(record)
    candidate = _reference(record).replace(name, "AutreNom")
    row = score(record, candidate)
    assert not row["imposed_name_compliance"]
    assert not row["signature_compliance"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]
    # Logique, structure et appel hors exemples restent mesurés
    # séparément sur la fonction réellement définie.
    assert row["structural_compliance"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]


def test_wrong_parameter_name_fails_signature_and_full():
    record = _records()[0]
    _name, params = imposed_signature(record)
    candidate = re.sub(r"\b%s\b" % re.escape(params[0]),
                       params[0] + "_bis", _reference(record))
    row = score(record, candidate)
    assert row["imposed_name_compliance"]
    assert not row["signature_compliance"]
    assert row["structural_compliance"]
    assert row["structural_scoped_imposed"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]
    # Ylan 6426139000/6426155594 : le paramètre renommé
    # conserve le triple diagnostic original, pas le critère
    # principal full_compliance (signature incluse).
    assert row["triple_intersection"]
    assert not row["full_compliance"]


def test_loop_in_auxiliary_fails_scoped_structure_and_full():
    record = _records()[0]
    name, params = imposed_signature(record)
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    args = ", ".join(params)
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF Auxiliaire(%s) ->\n"
        "    total = %s\n"
        "    %%%% total < %s ->\n"
        "        total = total + %s\n"
        "    _retour = total\n"
        "DEF %s(%s) ->\n"
        "    CALL Auxiliaire(%s) -> _retour\n"
        "%s\n```"
        % (args, params[0], params[2], params[1],
           name, args, args, calls))
    row = score(record, candidate)
    # Logique, nom, signature et appel hors exemples corrects,
    # structure présente quelque part dans le programme...
    assert row["parse"] and row["run"]
    assert row["vm_faithful_dev"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert row["structural_compliance"]
    # ...mais la boucle est dans l'auxiliaire, pas dans la
    # fonction imposée : scopée et full_compliance faux, le
    # triple diagnostic original reste vrai.
    assert not row["structural_scoped_imposed"]
    assert row["triple_intersection"]
    assert not row["full_compliance"]


def test_missing_structure_fails_structure_despite_correct_logic():
    record = next(r for r in _records()
                  if r["category"] == "def_nested_named")
    name, params = imposed_signature(record)
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    _retour = %s * %s * %s\n%s\n```"
        % (name, ", ".join(params), params[0], params[1],
           params[2], calls))
    row = score(record, candidate)
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]
    assert not row["structural_compliance"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_memorized_nominal_outputs_fail_extra_call():
    record = _records()[0]
    name, params = imposed_signature(record)
    calls = [line for line in _reference(record).splitlines()
             if line.startswith(("CALL ", "! "))]
    args = [re.search(r"\(([^)]*)\)", line).group(1)
            .split(",")[0].strip()
            for line in calls if line.startswith("CALL ")]
    expected = record["expected_output"]
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    total = %s\n"
        "    %%%% total < %s ->\n"
        "        total = total + %s\n"
        "    ~ %s == %s ->\n"
        "        _retour = %s\n"
        "    || ->\n"
        "        ~ %s == %s ->\n"
        "            _retour = %s\n"
        "        || ->\n"
        "            _retour = 0\n"
        "%s\n```"
        % (name, ", ".join(params), params[0], params[2],
           params[1], params[0], args[0], expected[0],
           params[0], args[1], expected[1], "\n".join(calls)))
    row = score(record, candidate)
    assert row["parse"] and row["run"]
    assert row["structural_compliance"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    # Trace nominale mémorisée, appel hors exemples faux.
    assert not row["semantic_check_passed"]
    assert not row["vm_faithful_dev"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_backend_exception_counts_once_no_retry():
    records = _records()
    calls = {label: 0 for label in BACKENDS}

    def make(label):
        def backend(prompt, settings):
            calls[label] += 1
            raise RuntimeError("timeout simulé")
        return backend

    results = run_comparison(
        records, {label: make(label) for label in BACKENDS})
    assert calls == {"micro_v5": 24, "qwen2_5_coder_7b": 24}
    for label in BACKENDS:
        assert results[label]["aggregate"]["parse"] == 0


def test_real_mode_refused_without_amendment():
    with pytest.raises(SystemExit, match="mode réel refusé"):
        main([])


def test_condition_separate_from_loop_fails_structure_and_full():
    # Ylan 6426155594 : condition et boucle séparées dans le
    # bon DEF, logique correcte (incrément booléen dans la
    # boucle, condition ~ hors boucle) : condition_in_loop
    # exigée, structure/scopée/full faux malgré VM/nom/
    # signature vrais.
    record = next(r for r in _records()
                  if r["category"] == "def_condition_loop_named")
    name, params = imposed_signature(record)
    gain = int(re.search(r"ajoute (\d+), sinon",
                         record["messages"][1]["content"]).group(1))
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    total = %s\n"
        "    ~ total >= %s ->\n"
        "        marqueur = 1\n"
        "    || ->\n"
        "        marqueur = 0\n"
        "    %% %s ->\n"
        "        total = total + 1 + (total >= %s) * %d\n"
        "    _retour = total\n"
        "%s\n```"
        % (name, ", ".join(params), params[0], params[2],
           params[1], params[2], gain - 1, calls))
    row = score(record, candidate)
    assert row["parse"] and row["run"]
    assert row["vm_faithful_dev"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert not row["structural_compliance"]
    assert not row["structural_scoped_imposed"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_separate_reports_merge_and_infra_distinguished():
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]

    def fake(prompt, settings):
        return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"

    reports = []
    for label in BACKENDS:
        report = run_backend(records, label, fake)
        report["manifest_sha256"] = sha
        reports.append(report)
    merged = merge_separate_reports(records, sha, reports)
    assert merged["comparable"] is True
    assert merged["paired_micro_to_qwen"]["total"][
        "full_compliance"]["n"] == 24
    # Manifeste divergent, texte brut ou réglages divergents :
    # refus fail-closed.
    import copy
    bad = copy.deepcopy(reports)
    bad[0]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifeste divergent"):
        merge_separate_reports(records, sha, bad)
    bad = copy.deepcopy(reports)
    bad[1]["rows"][0]["raw_output"] = "texte"
    with pytest.raises(ValueError, match="non conforme"):
        merge_separate_reports(records, sha, bad)
    bad = copy.deepcopy(reports)
    bad[0]["settings"] = dict(bad[0]["settings"], seed=42)
    with pytest.raises(ValueError, match="réglages divergents"):
        merge_separate_reports(records, sha, bad)
    # Panne d'infrastructure : distinguée, non comparable.
    def boom(prompt, settings):
        raise RuntimeError("runtime absent")

    infra = run_backend(records, "micro_v5", boom)
    infra["manifest_sha256"] = sha
    assert infra["aggregate"]["infra_failure"] == 24
    merged = merge_separate_reports(
        records, sha, [infra, reports[1]])
    assert merged["comparable"] is False
