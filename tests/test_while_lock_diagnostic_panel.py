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
