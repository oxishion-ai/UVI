import json
import os
import re

from shion_data.contract_ablation_panel import (
    generate_panel as gen_contract, normalized_signature)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.loop_failure_diagnostic_panel import (
    generate_panel as gen_loopdiag)
from shion_data.qwen_micro_comparison_panel import (
    generate_panel as gen_qwen24)
from shion_data.triplet_diagnostic_panel import (
    CATEGORIES, PROTOCOL, condition_schedule, generate_panel,
    manifest_sha256, panel_manifest)

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "triplet_diagnostic_panel_manifest.json")


def _hashes():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return ph, oh


def _panel():
    ph, oh = _hashes()
    return generate_panel(ph, oh), (ph, oh)


def _code(record):
    return re.search(r"```uvi\n(.*?)```",
                     record["messages"][2]["content"],
                     re.S).group(1)


def test_shape_and_component_isolation():
    records, _ = _panel()
    assert len(records) == 12
    assert {c: sum(r["category"] == c for r in records)
            for c in CATEGORIES} == {c: 3 for c in CATEGORIES}
    for r in records:
        code = _code(r)
        assert "%%" not in code and "~" not in code
        if r["category"] == "assignment_only":
            assert "DEF " not in code
            assert "CALL " not in code
            assert "_retour" not in code
            assert r["imposed_name_applicable"] is False
        else:
            assert re.search(r"^DEF\s+\w+\(", code, re.M)
            assert "_retour = " in code
            assert re.search(r"^CALL\s+\w+\(.*\)\s*->\s*\w+",
                             code, re.M)
            assert r["imposed_name_applicable"] is True
        if r["category"] == "call_only":
            assert "_retour = valeur" in code


def test_manifest_anchor_and_protocol_frozen():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["distinct_prompts"] == 12
    assert manifest["imposed_name_cases"] == 9
    assert PROTOCOL["total_generations_max"] == 24
    assert PROTOCOL["cases"] == 12
    schedule = condition_schedule(records)
    assert len(schedule) == 24
    assert manifest["condition_schedule"] == schedule
    for index in range(12):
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
    assert any("désactivé" in e for e in PROTOCOL["exclusions"])
    assert set(PROTOCOL["component_diagnostics"]) == {
        "assignment_form", "retour_form", "call_form"}


def test_disjoint_previous_lots_normalized():
    records, (ph, oh) = _panel()
    mine_p = {normalized_signature(r["messages"][1]["content"])
              for r in records}
    mine_c = {normalized_signature(r["messages"][2]["content"])
              for r in records}
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    for other in (gen_qwen24(ph, oh), gen_loopdiag(ph, oh),
                  v10, gen_contract(ph, oh)):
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
