import json
import os
import re

from shion_data.contract_ablation_panel import (
    generate_panel as gen_contract, normalized_signature)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.loop_failure_diagnostic_panel import (
    generate_panel as gen_loops)
from shion_data.qwen_micro_comparison_panel import (
    generate_panel as gen_qwen24)
from shion_data.triplet_diagnostic_panel import (
    generate_panel as gen_triplet)
from shion_data.while_lock_diagnostic_panel import (
    CATEGORIES, GROUPED_REMINDER, INVARIANT_REMINDER,
    PROTOCOL, condition_schedule, generate_panel,
    manifest_sha256, panel_manifest, while_diagnostic)

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "while_lock_diagnostic_panel_manifest.json")


def _panel():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return generate_panel(ph, oh), (ph, oh)


def _code(record):
    return re.search(r"```uvi\n(.*?)```",
                     record["messages"][2]["content"],
                     re.S).group(1)


def test_shape_manifest_schedule_frozen():
    records, _ = _panel()
    assert len(records) == 12
    assert {c: sum(r["category"] == c for r in records)
            for c in CATEGORIES} == {c: 3 for c in CATEGORIES}
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["distinct_prompts"] == 12
    assert manifest["normalized_prompt_templates"] == 4
    assert manifest["normalized_code_templates"] == 4
    schedule = condition_schedule(records)
    assert len(schedule) == 24
    assert manifest["condition_schedule"] == schedule
    for index in range(12):
        pair = schedule[2 * index:2 * index + 2]
        assert pair[0]["case_id"] == pair[1]["case_id"]
        assert {p["condition"] for p in pair} == {
            "grouped_reminder", "grouped_plus_invariant"}
        expected = ("grouped_reminder" if index % 2 == 0
                    else "grouped_plus_invariant")
        assert pair[0]["condition"] == expected
    assert PROTOCOL["generations_max"] == 24
    assert PROTOCOL["budget"]["training"] == 0
    assert any("24 cas initiaux" in e
               for e in PROTOCOL["exclusions"])
    assert any("12 cas triplet" in e
               for e in PROTOCOL["exclusions"])
    assert "%%%%" not in GROUPED_REMINDER
    assert "%% condition" in GROUPED_REMINDER
    assert INVARIANT_REMINDER.startswith(GROUPED_REMINDER)


def test_disjoint_all_previous_lots_normalized():
    records, (ph, oh) = _panel()
    mine_p = {normalized_signature(r["messages"][1]["content"])
              for r in records}
    mine_c = {normalized_signature(r["messages"][2]["content"])
              for r in records}
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    others = [gen_qwen24(ph, oh), gen_loops(ph, oh),
              gen_triplet(ph, oh), gen_contract(ph, oh), v10]
    for other in others:
        assert not (mine_p & {normalized_signature(
            r["messages"][1]["content"]) for r in other})
        assert not (mine_c & {normalized_signature(
            r["messages"][2]["content"]) for r in other})


def test_disjoint_v11_generator_normalized():
    from shion_data.synthetic_v11_trial import generate_trial_pool
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in pool}
    assert not (mine & theirs)


def test_references_compliant_and_first_gap_negatives():
    from shion_data.qwen_micro_comparison_evaluator import score
    records, _ = _panel()
    for record in records:
        row = score(record, record["messages"][2]["content"])
        assert row["parse"] and row["run"]
        assert row["vm_faithful_dev"]
        assert row["structural_scoped_imposed"]
        assert row["full_compliance"]
        diag = while_diagnostic(record, _code(record))
        assert diag["while_in_imposed_def"]
        assert diag["condition_var_updated_in_body"]
        assert diag["first_gap_class"] == "form_ok"

    boundary = records[0]
    code = _code(boundary)
    wrong_op = code.replace("reste >= pas", "reste > pas")
    assert while_diagnostic(
        boundary, wrong_op)["first_gap_class"] == \
        "condition_wrong"
    assert not score(boundary, "```uvi\n" + wrong_op + "```")[
        "full_compliance"]
    no_update = code.replace(
        "        reste = reste - pas\n", "")
    assert while_diagnostic(
        boundary, no_update)["first_gap_class"] == \
        "condition_var_not_updated"
    no_acc = code.replace(
        "        tours = tours + 1\n", "")
    assert while_diagnostic(
        boundary, no_acc)["first_gap_class"] == \
        "accumulator_wrong"
    wrong_return = code.replace(
        "_retour = tours", "_retour = reste")
    assert while_diagnostic(
        boundary, wrong_return)["first_gap_class"] == \
        "return_wrong"
    assert while_diagnostic(
        boundary, "pas du code")["first_gap_class"] == \
        "not_parsed"


_COND = {
    "while_boundary_steps_named":
        ("reste >= pas", "reste > pas", "pas <= reste"),
    "while_threshold_crossing_named":
        ("total < cible", "total <= cible", "cible > total"),
    "while_growth_steps_named":
        ("valeur < cible", "valeur <= cible", "cible > valeur"),
    "while_remainder_named":
        ("reste >= pas", "reste > pas", "pas <= reste"),
}


def test_bound_mutants_rejected_inverted_operands_ok():
    from shion_data.qwen_micro_comparison_evaluator import score
    records, _ = _panel()
    for record in records:
        code = _code(record)
        good, mutant, inverted = _COND[record["category"]]
        assert good in code
        bad = code.replace(good, mutant)
        assert not score(record, "```uvi\n" + bad + "```")[
            "full_compliance"], record["id"]
        assert while_diagnostic(record, bad)[
            "first_gap_class"] == "condition_wrong"
        inv = code.replace(good, inverted)
        assert score(record, "```uvi\n" + inv + "```")[
            "full_compliance"], record["id"]
        assert while_diagnostic(record, inv)[
            "first_gap_class"] == "form_ok", record["id"]


def test_no_false_form_ok():
    records, _ = _panel()
    by_cat = {}
    for record in records:
        by_cat.setdefault(record["category"], record)
    # mauvais opérande de seuil
    rec = by_cat["while_threshold_crossing_named"]
    code = _code(rec).replace("total < cible", "total < pas")
    assert while_diagnostic(rec, code)[
        "first_gap_class"] == "condition_wrong"
    # mise à jour neutre de la variable de condition
    rec = by_cat["while_boundary_steps_named"]
    code = _code(rec).replace(
        "reste = reste - pas", "reste = reste - 0")
    diag = while_diagnostic(rec, code)
    assert diag["condition_var_updated_in_body"]
    assert not diag["condition_progression_candidate"]
    assert diag["first_gap_class"] == "condition_var_not_updated"
    # accumulateur neutre, séparément
    code = _code(rec).replace(
        "tours = tours + 1", "tours = tours + 0")
    diag = while_diagnostic(rec, code)
    assert diag["accumulator_updated_in_body"]
    assert not diag["accumulator_progression_candidate"]
    assert diag["first_gap_class"] == "accumulator_wrong"
    # retour avant la boucle seulement
    code = _code(rec).replace("    _retour = tours\n", "")
    code = code.replace("    tours = 0\n",
                        "    tours = 0\n    _retour = tours\n")
    diag = while_diagnostic(rec, code)
    assert not diag["return_after_loop"]
    assert diag["first_gap_class"] == "return_wrong"


def test_zero_turn_probe_rejects_preexecuted_body():
    # Ylan 6431807684 : condition fausse au départ par
    # exercice ; pré-exécuter le corps une fois avant le
    # WHILE doit échouer 12/12, références conservées.
    from shion_data.qwen_micro_comparison_evaluator import score
    records, _ = _panel()
    for record in records:
        zero = record["semantic_check"]["zero_turn"]
        assert len(zero["args"]) == len(
            record["semantic_check"]["base_args"])
        code = _code(record)
        assert score(record, "```uvi\n" + code + "```")[
            "full_compliance"], record["id"]
        lines = code.splitlines(keepends=True)
        loop_at = next(i for i, l in enumerate(lines)
                       if l.startswith("    %%"))
        body = []
        for line in lines[loop_at + 1:]:
            if line.startswith("        "):
                body.append(line[4:])
            else:
                break
        assert body, record["id"]
        mutant = "".join(lines[:loop_at] + body
                         + lines[loop_at:])
        row = score(record, "```uvi\n" + mutant + "```")
        assert not row["full_compliance"], record["id"]
        assert not row["semantic_check_passed"], record["id"]


def test_contradictory_writes_close_candidate():
    # Ylan 6431807684 : écriture annulée ensuite !=
    # progression ; indice candidat fermé, jamais démontré.
    records, _ = _panel()
    by_cat = {}
    for record in records:
        by_cat.setdefault(record["category"], record)
    rec = by_cat["while_boundary_steps_named"]
    code = _code(rec).replace(
        "        tours = tours + 1\n",
        "        tours = tours + 1\n"
        "        tours = tours - 1\n")
    diag = while_diagnostic(rec, code)
    assert diag["accumulator_contradictory_write"]
    assert not diag["accumulator_progression_candidate"]
    assert diag["first_gap_class"] == "accumulator_wrong"
    code = _code(rec).replace(
        "        reste = reste - pas\n",
        "        reste = reste - pas\n"
        "        reste = reste + pas\n")
    diag = while_diagnostic(rec, code)
    assert diag["condition_contradictory_write"]
    assert not diag["condition_progression_candidate"]
    assert diag["first_gap_class"] == \
        "condition_var_not_updated"
    assert "condition_progression_demonstrated" not in diag
    assert "accumulator_progression_demonstrated" not in diag


def test_one_turn_probe_rejects_conditional_double_body():
    # Ylan 6431960870 : ~ condition + deux copies du corps
    # avant le WHILE, correct a zero tour, doit echouer
    # 12/12 grace a l'appel a exactement un tour (les
    # doublements echouent des un controle parametre).
    from shion_data.qwen_micro_comparison_evaluator import (
        score, semantic_failed_probe)
    records, _ = _panel()
    for record in records:
        assert "one_turn" in record["semantic_check"]
        code = _code(record)
        assert semantic_failed_probe(record, code) is None
        lines = code.splitlines(keepends=True)
        loop_at = next(i for i, l in enumerate(lines)
                       if l.startswith("    %%"))
        cond = lines[loop_at].strip()[2:-2].strip()
        body = []
        for line in lines[loop_at + 1:]:
            if line.startswith("        "):
                body.append(line)
            else:
                break
        mutant = "".join(
            lines[:loop_at] + ["    ~ %s ->\n" % cond]
            + body + body + lines[loop_at:])
        row = score(record, "```uvi\n" + mutant + "```")
        assert not row["full_compliance"], record["id"]
        failed = semantic_failed_probe(record, mutant)
        assert failed is not None, record["id"]
        if record["category"] != "while_growth_steps_named":
            assert failed == "one_turn", record["id"]


def test_vm_disagreement_classes_distinct_by_injection():
    # Ylan 6431960870 : tree-walker propre + VM arretee
    # INVALID_OPERATION != deux executions terminees aux
    # sorties differentes ; codes separes, aucun message.
    import shion_data.synthetic as synthetic
    from shion_data.dev_evaluator import response_diagnostic
    records, _ = _panel()
    record = records[0]
    text = record["messages"][2]["content"]
    real = synthetic.verify_code
    base = {"parse": True, "run": True, "vm_agree": False,
            "output_match": True, "diagnostics": []}
    try:
        synthetic.verify_code = lambda code, expected: dict(
            base, vm_trapped="INVALID_OPERATION: detail")
        stopped = response_diagnostic(record, text)
        synthetic.verify_code = lambda code, expected: dict(
            base, vm_trapped=None)
        diverged = response_diagnostic(record, text)
    finally:
        synthetic.verify_code = real
    assert stopped["vm_behavior_class"] == "vm_execution_stop"
    assert stopped["vm_error_code"] == "INVALID_OPERATION"
    assert stopped["tree_walker_error_code"] is None
    assert diverged["vm_behavior_class"] == \
        "vm_output_disagreement"
    assert diverged["vm_error_code"] is None
