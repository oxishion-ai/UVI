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
