import json
import os

from shion_data.contract_ablation_panel import (
    generate_panel, manifest_sha256, normalized_signature,
    panel_manifest)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.instruction_scaffold import extract_scaffold

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "contract_ablation_panel_manifest.json")


def _panel():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return generate_panel(ph, oh), (ph, oh)


def test_panel_shape_and_name_only_pairs():
    records, _ = _panel()
    assert len(records) == 48
    pairs = {}
    for r in records:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], []).append(r)
    assert len(pairs) == 12
    for pair in pairs.values():
        assert len(pair) == 2
        a, b = (p["messages"][1]["content"] for p in pair)
        na = extract_scaffold(a)["defs"][0]["name"]
        nb = extract_scaffold(b)["defs"][0]["name"]
        assert na != nb
        assert a.replace(na, "X") == b.replace(nb, "X")
        assert pair[0]["expected_output"] == \
            pair[1]["expected_output"]


def test_disjoint_v10_normalized():
    records, (ph, oh) = _panel()
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in v10}
    # Les paires nom-seul partagent une signature entre elles,
    # mais aucune avec le panel v10.
    assert not (mine & theirs)


def test_manifest_anchor_committed():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)


def test_no_exact_duplicate_and_four_templates():
    records, _ = _panel()
    prompts = [r["messages"][1]["content"] for r in records]
    assert len(set(prompts)) == 48
    manifest = panel_manifest(records)
    assert manifest["distinct_prompts"] == 48
    assert manifest["normalized_prompt_templates"] == 4


def test_extractor_covers_four_families():
    records, _ = _panel()
    for r in records:
        s = extract_scaffold(r["messages"][1]["content"])
        if r["category"].startswith("def_"):
            assert len(s["defs"]) == 1
        elif r["category"] == "state_loop_protected":
            names = {x["name"] for x in s["state"]}
            assert names == {"temoin_fixe", "curseur"}
            assert s["protected"] == ["temoin_fixe"]
        else:
            assert s["defs"] == []
            assert [x["name"] for x in s["state"]] == ["mesure"]


def test_fake_backend_4x48_only_prompt_varies():
    from shion_data.contract_ablation_evaluator import (
        load_panel, run_ablation)
    records, anchor = load_panel()
    calls = {"v5": [], "v11": []}
    def make(label):
        def fake(prompt):
            calls[label].append(prompt)
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        return fake
    results = run_ablation(
        records, {"v5": make("v5"), "v11": make("v11")})
    assert set(results) == {"v5+brut", "v5+contrat",
                            "v11+brut", "v11+contrat"}
    for label in calls:
        assert len(calls[label]) == 96
        raw, helped = calls[label][:48], calls[label][48:]
        for base, with_help in zip(raw, helped):
            assert with_help.startswith(base)
            assert with_help != base
    for value in results.values():
        assert value["aggregate"]["n"] == 48
        assert value["aggregate"]["imposed_n"] == 24


def test_disjoint_v11_generator_normalized():
    # Contrôle reproductible ancré sur le générateur v11 lui-même,
    # pas déduit des tests v10 (Ylan 6425385523).
    from shion_data.synthetic_v11_trial import (
        generate_trial_pool, normalized_prompt_signature)
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_prompt_signature(
        r["messages"][1]["content"]) for r in pool}
    assert not (mine & theirs)
