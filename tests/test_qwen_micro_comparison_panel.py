import json
import os
import re

from shion_data.contract_ablation_panel import (
    generate_panel as gen_contract, normalized_signature)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.qwen_micro_comparison_panel import (
    PROTOCOL, REQUIRED, generate_panel, manifest_sha256,
    panel_manifest)
from shion_data.synthetic_v8_diversity import ast_constructs

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "qwen_micro_comparison_panel_manifest.json")


def _hashes():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return ph, oh


def _panel():
    ph, oh = _hashes()
    return generate_panel(ph, oh), (ph, oh)


def test_shape_all_imposed_and_references_structural():
    records, _ = _panel()
    assert len(records) == 24
    assert {c: sum(r["category"] == c for r in records)
            for c in REQUIRED} == {c: 6 for c in REQUIRED}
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
    assert len(set(names)) == 24


def test_manifest_anchor_and_protocol_frozen():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["distinct_prompts"] == 24
    assert manifest["normalized_prompt_templates"] == 4
    assert PROTOCOL["total_generations_max"] == 48
    assert PROTOCOL["budget"]["retries"] == 0
    assert PROTOCOL["budget"]["training"] == 0
    assert PROTOCOL["budget"]["frozen_bench_access"] == 0
    assert PROTOCOL["preflight"][
        "mem_available_min_gib_before_qwen_load"] == 6.0
    # Ylan 6426155594 : full_compliance principal, triple
    # original en diagnostic, condition dans la boucle.
    assert manifest["primary_metric"].startswith(
        "full_compliance =")
    assert "signature_compliance" in manifest["primary_metric"]
    assert manifest["diagnostic_metric"].startswith(
        "triple_intersection =")
    assert REQUIRED["def_condition_loop_named"] == (
        "function", "loop", "condition_in_loop")
    assert REQUIRED["def_nested_named"] == (
        "function", "nested_loops")
    topo = PROTOCOL["execution_topology"]
    assert topo["separate_executions"] is True
    assert topo["speed_comparison_between_machines"] is False
    # Préparation publique Ylan 7874181765, sans chargement.
    artifact = PROTOCOL["qwen2_5_coder_7b"]["artifact"]
    assert artifact["filename"] == \
        "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    assert artifact["byte_size"] == 4683073536
    assert artifact["sha256"].startswith("509287f78cb4d4cf")
    runtime = PROTOCOL["qwen2_5_coder_7b"]["runtime"]
    assert runtime["name"] == "llama-server"
    assert runtime["llama_cpp_build"] == "b13525"
    assert runtime["llama_cpp_commit"] == "a902b6a89"
    assert runtime["host"] == "127.0.0.1"
    assert runtime["gpu_layers"] == 0
    assert PROTOCOL["report_provenance"][
        "fake_backend_reports_refused_by_aggregator"] is True


def test_disjoint_v10_and_contract_normalized():
    records, (ph, oh) = _panel()
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    contract = gen_contract(ph, oh)
    for other in (v10, contract):
        theirs = {normalized_signature(r["messages"][1]["content"])
                  for r in other}
        assert not (mine & theirs)


def test_disjoint_v11_generator_normalized():
    from shion_data.synthetic_v11_trial import generate_trial_pool
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in pool}
    assert not (mine & theirs)
