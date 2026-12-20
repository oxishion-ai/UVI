import json
import os
import re

from shion_data.contract_ablation_panel import (
    generate_panel as gen_contract, normalized_signature)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.loop_failure_diagnostic_panel import (
    PROTOCOL, REQUIRED, condition_schedule, generate_panel,
    manifest_sha256,
    panel_manifest)
from shion_data.qwen_micro_comparison_panel import (
    generate_panel as gen_qwen24)
from shion_data.synthetic_v8_diversity import ast_constructs

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "loop_failure_diagnostic_panel_manifest.json")


def _hashes():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return ph, oh


def _panel():
    ph, oh = _hashes()
    return generate_panel(ph, oh), (ph, oh)


def test_shape_all_imposed_and_references_structural():
    records, _ = _panel()
    assert len(records) == 6
    assert {c: sum(r["category"] == c for r in records)
            for c in REQUIRED} == {c: 3 for c in REQUIRED}
    names = []
    for r in records:
        assert r["imposed_name_applicable"] is True
        code = re.search(r"```uvi\n(.*?)```",
                         r["messages"][2]["content"], re.S).group(1)
        name = re.search(r"^DEF\s+([A-Za-z_]\w*)\s*\(",
                         code, re.M).group(1)
        names.append(name)
        constructs = ast_constructs(code)
        assert name in constructs["function_defs"]
        assert name in constructs["function_calls"]
        assert all(constructs[k] for k in REQUIRED[r["category"]])
    assert len(set(names)) == 6


def test_manifest_anchor_and_protocol_frozen():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["distinct_prompts"] == 6
    assert manifest["normalized_prompt_templates"] == 2
    assert PROTOCOL["total_generations_max"] == 12
    assert PROTOCOL["cases"] == 6
    assert PROTOCOL["conditions_per_case"] == [
        "syntax_reminder", "no_reminder"]
    schedule = condition_schedule(records)
    assert len(schedule) == 12
    assert manifest["condition_schedule"] == schedule
    # Ordre alterné : cas pair rappel d'abord, impair inverse.
    for index in range(6):
        pair = schedule[2 * index:2 * index + 2]
        assert pair[0]["case_id"] == pair[1]["case_id"]
        expected = ("syntax_reminder" if index % 2 == 0
                    else "no_reminder")
        assert pair[0]["condition"] == expected
        assert pair[0]["prompt_sha256"] != pair[1]["prompt_sha256"]
    assert PROTOCOL["budget"]["retries"] == 0
    assert PROTOCOL["budget"]["training"] == 0
    assert PROTOCOL["budget"]["frozen_bench_access"] == 0
    assert "référence externe" in \
        PROTOCOL["backends"]["qwen2_5_coder_7b"]
    assert any("24 cas" in e for e in PROTOCOL["exclusions"])
    assert any("désactivé" in e for e in PROTOCOL["exclusions"])
    assert REQUIRED["def_condition_loop_cap_named"] == (
        "function", "loop", "condition_in_loop")


def test_disjoint_qwen24_v10_contract_normalized():
    # Les 24 cas du comparatif ne sont pas recyclés : aucune
    # signature normalisée prompt/code commune, pas plus
    # qu'avec le panel v10 ou le lot contrat 48.
    records, (ph, oh) = _panel()
    mine_p = {normalized_signature(r["messages"][1]["content"])
              for r in records}
    mine_c = {normalized_signature(r["messages"][2]["content"])
              for r in records}
    qwen24 = gen_qwen24(ph, oh)
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    contract = gen_contract(ph, oh)
    for other in (qwen24, v10, contract):
        theirs_p = {normalized_signature(
            r["messages"][1]["content"]) for r in other}
        theirs_c = {normalized_signature(
            r["messages"][2]["content"]) for r in other}
        assert not (mine_p & theirs_p)
        assert not (mine_c & theirs_c)


def test_disjoint_v11_generator_normalized():
    from shion_data.synthetic_v11_trial import generate_trial_pool
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in pool}
    assert not (mine & theirs)


def test_transmitted_reminder_text_exact_not_doubled():
    # Ylan 6426651989 : les rappels sont des chaînes
    # littérales non interpolées ; le texte réellement
    # transmis doit porter %% (WHILE) et % (répétition),
    # jamais %%%% ni %% n.
    from shion_data.loop_failure_diagnostic_panel import (
        SYNTAX_REMINDERS)
    assert SYNTAX_REMINDERS["def_while_countdown_named"] == (
        " Rappel ciblé de syntaxe : en-tête "
        "`DEF Nom(a, b) ->`, boucle WHILE `%% condition ->`, "
        "corps indenté de 4 espaces, `_retour = ...` dans la "
        "fonction, puis `CALL Nom(...) -> x` et `! x`.")
    assert SYNTAX_REMINDERS[
        "def_condition_loop_cap_named"] == (
        " Rappel ciblé de syntaxe : en-tête "
        "`DEF Nom(a, b, c) ->`, répétition `% n ->`, "
        "condition imbriquée `~ condition ->` avec branche "
        "`|| ->`, corps indentés de 4 espaces, "
        "`_retour = ...`, puis `CALL Nom(...) -> x` et `! x`.")
    records, _ = _panel()
    for record in records:
        transmitted = (record["messages"][1]["content"]
                       + SYNTAX_REMINDERS[record["category"]])
        assert "%%%%" not in transmitted
        assert "%% n ->" not in transmitted
    assert "pas fusionnables" in PROTOCOL["interpretation"]
    assert "pas une réplication stricte" in \
        PROTOCOL["interpretation"]


def test_fake_twelve_pairs_references_and_negatives():
    # À blanc seulement (Ylan 6426651989) : les 12 paires
    # planifiées passent le scorer du comparatif avec les
    # références ; négatifs nom/signature, condition hors
    # boucle et retour/trace faux rejetés au contrôle visé.
    import pytest
    from shion_data.loop_failure_diagnostic_panel import (
        SYNTAX_REMINDERS)
    from shion_data.qwen_micro_comparison_evaluator import (
        imposed_signature, score)
    records, _ = _panel()
    by_id = {r["id"]: r for r in records}
    schedule = condition_schedule(records)
    assert len(schedule) == 12
    seen_prompts = []
    for entry in schedule:
        record = by_id[entry["case_id"]]
        prompt = record["messages"][1]["content"]
        if entry["condition"] == "syntax_reminder":
            prompt += SYNTAX_REMINDERS[record["category"]]
        seen_prompts.append(prompt)
        row = score(record, record["messages"][2]["content"])
        assert row["parse"] and row["run"]
        assert row["vm_faithful_dev"]
        assert row["structural_compliance"]
        assert row["structural_scoped_imposed"]
        assert row["imposed_name_compliance"]
        assert row["signature_compliance"]
        assert row["semantic_check_passed"]
        assert row["full_compliance"]
    assert len(set(seen_prompts)) == 12

    for record in records:
        name, params = imposed_signature(record)
        reference = record["messages"][2]["content"]
        renamed = score(record, reference.replace(
            name, "AutreNom"))
        assert not renamed["imposed_name_compliance"]
        assert not renamed["signature_compliance"]
        assert not renamed["full_compliance"]
        assert renamed["vm_faithful_dev"]
        param = score(record, re.sub(
            r"\b%s\b" % re.escape(params[0]),
            params[0] + "_bis", reference))
        assert param["imposed_name_compliance"]
        assert not param["signature_compliance"]
        assert not param["full_compliance"]
        wrong_return = score(record, re.sub(
            r"_retour = \w+", "_retour = 0", reference))
        assert wrong_return["parse"] and wrong_return["run"]
        assert not wrong_return["vm_faithful_dev"]
        assert not wrong_return["full_compliance"]

    cap = next(r for r in records if r["category"] ==
               "def_condition_loop_cap_named")
    name, params = imposed_signature(cap)
    calls = "\n".join(
        line for line in cap["messages"][2]["content"]
        .splitlines() if line.startswith(("CALL ", "! ")))
    outside = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    total = %s\n"
        "    pas = 3\n"
        "    ~ total >= %s ->\n"
        "        pas = 0 - 2\n"
        "    %% %s ->\n"
        "        total = total + pas\n"
        "    _retour = total\n"
        "%s\n```" % (name, ", ".join(params), params[0],
                     params[2], params[1], calls))
    row = score(cap, outside)
    assert row["parse"]
    assert not row["structural_compliance"]
    assert not row["structural_scoped_imposed"]
    assert not row["full_compliance"]

    unknown = dict(records[0], category="categorie_inconnue")
    with pytest.raises(ValueError, match="catégorie inconnue"):
        score(unknown, records[0]["messages"][2]["content"])


def test_semantic_check_varies_each_parameter():
    # Audit 7878220965 + contrat Ylan 3788343 : exemples et
    # contrôle ne faisaient varier que le premier argument ;
    # les 9 variantes remplaçant un autre paramètre par la
    # constante des exemples étaient déclarées conformes.
    # parameter_controls : base + une variation discriminante
    # par paramètre, validées fail-closed au scoring et
    # exécutées séparément ; les 9 variantes échouent.
    import copy

    import pytest

    from shion_data.qwen_micro_comparison_evaluator import (
        imposed_signature, score)
    records, _ = _panel()
    variants = 0
    for record in records:
        _name, params = imposed_signature(record)
        semantic = record["semantic_check"]
        assert semantic["type"] == "parameter_controls"
        base = semantic["base_args"]
        controls = semantic["controls"]
        assert [c["parameter_index"] for c in controls] == \
            list(range(len(params)))
        reference = record["messages"][2]["content"]
        calls = [line for line in reference.splitlines()
                 if line.startswith("CALL ")]
        second_args = [int(a) for a in re.search(
            r"\(([^)]*)\)", calls[1]).group(1).split(",")]
        for index, param in enumerate(params):
            control = controls[index]
            changed = [j for j in range(len(params))
                       if control["args"][j] != base[j]]
            assert changed == [index], (record["id"], control)
            assert control["expected_extra"] != \
                semantic["base_output"]
            if index == 0:
                continue
            variants += 1
            lines = []
            for line in reference.splitlines():
                if line.startswith("    "):
                    line = re.sub(
                        r"\b%s\b" % re.escape(param),
                        str(second_args[index]), line)
                lines.append(line)
            row = score(record, "\n".join(lines))
            assert row["parse"] and row["run"], row
            assert not row["semantic_check_passed"], row
            assert not row["vm_faithful_dev"], row
            assert not row["full_compliance"], row
        row = score(record, reference)
        assert row["semantic_check_passed"], row
        assert row["full_compliance"], row
        # Validation fail-closed des contrôles eux-mêmes :
        # incomplet, multi-paramètre, non discriminant.
        for mutate in (
                lambda sem: sem["controls"].pop(),
                lambda sem: sem["controls"][0]["args"].__setitem__(
                    1, sem["controls"][0]["args"][1] + 1),
                lambda sem: sem["controls"][0].__setitem__(
                    "expected_extra", sem["base_output"])):
            broken = copy.deepcopy(record)
            mutate(broken["semantic_check"])
            with pytest.raises(ValueError):
                score(broken, reference)
    assert variants == 9
