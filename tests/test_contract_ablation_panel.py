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
    from shion_data.synthetic_v11_trial import generate_trial_pool
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    # Même normaliseur des deux côtés (Ylan 6425410579).
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in pool}
    assert not (mine & theirs)


def test_threshold_semantic_variants_reject_eq_and_gt():
    # Ylan 6425410579 : == au lieu de >= passait à l'égalité seule.
    from shion_data.contract_ablation_evaluator import score
    records, _ = _panel()
    for cat in ("diagnostic_threshold", "def_threshold_named"):
        rows = [r for r in records if r["category"] == cat]
        assert len(rows) == 12
        for r in rows:
            ref = r["messages"][2]["content"]
            assert score(r, ref)["vm_faithful_dev"]
            assert score(r, ref)["semantic_check_passed"]
            for wrong in (ref.replace(">=", "=="),
                          ref.replace(">=", ">")):
                row = score(r, wrong)
                assert not row["semantic_check_passed"]
                assert not row["vm_faithful_dev"]


def test_preflight_identities_pinned_and_distinct():
    import pytest
    from shion_data.contract_ablation_evaluator import (
        EXPECTED_IDENTITIES, preflight_checkpoints)
    paths = {"v5": "/fake/v5", "v11": "/fake/v11"}
    ok = preflight_checkpoints(
        paths, identity_fn=lambda p: EXPECTED_IDENTITIES[
            "v5" if p.endswith("v5") else "v11"])
    assert ok == EXPECTED_IDENTITIES
    assert ok["v5"] != ok["v11"]
    # Checkpoint quelconque au bon chemin : refusé.
    with pytest.raises(SystemExit):
        preflight_checkpoints(
            paths, identity_fn=lambda p: {
                "weights_sha256": "0" * 64,
                "tokenizer_sha256": "0" * 64, "weight_files": 1})
    # v5/v11 échangés : refusé.
    with pytest.raises(SystemExit):
        preflight_checkpoints(
            paths, identity_fn=lambda p: EXPECTED_IDENTITIES[
                "v11" if p.endswith("v5") else "v5"])


def test_fake_4x48_paired_aggregates_and_denominators():
    from shion_data.contract_ablation_evaluator import (
        load_panel, paired_aggregate, run_ablation)
    records, _anchor = load_panel()
    # Backend factice : référence exacte si contrat, sinon vide,
    # pour exercer perdus/gagnés sans modèle.
    by_prompt = {}
    from shion_data.instruction_scaffold import apply_scaffold
    for r in records:
        by_prompt[apply_scaffold(
            r["messages"][1]["content"])] = \
            r["messages"][2]["content"]
    def fake(prompt):
        return by_prompt.get(
            prompt, "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```")
    results = run_ablation(records, {"v5": fake, "v11": fake})
    for label in ("v5", "v11"):
        helped = results[label + "+contrat"]
        agg = helped["aggregate"]
        assert agg["n"] == 48 and agg["vm_faithful_dev"] == 48
        assert agg["imposed"] == agg["imposed_n"] == 24
        assert agg["protected"] == agg["protected_n"] == 12
        assert agg["semantic"] == agg["semantic_n"] == 24
        assert agg["pairs_n"] == 12
        assert agg["pairs_both_imposed"] == 12
        assert set(agg["by_category"]) == {
            "def_threshold_named", "def_loop_named",
            "state_loop_protected", "diagnostic_threshold"}
        for cat_agg in agg["by_category"].values():
            assert cat_agg["n"] == 12
        assert agg["by_category"]["state_loop_protected"][
            "protected_n"] == 12
        assert agg["by_category"]["def_threshold_named"][
            "protected_n"] == 0
        paired = helped["paired_vs_raw"]["total"]
        for metric in paired.values():
            assert metric["after"] - metric["before"] == \
                metric["gained"] - metric["lost"]
        assert paired["vm_faithful_dev"]["gained"] == 48
        assert paired["protected_state_preserved"]["n"] == 12
        assert paired["imposed_name_compliance"]["n"] == 24
    # IDs non appariés : refus fail-closed.
    import pytest
    rows = results["v5+brut"]["rows"]
    with pytest.raises(ValueError):
        paired_aggregate(rows, list(reversed(rows)))
