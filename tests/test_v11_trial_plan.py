"""Plan essai borné v11 (Ylan 7869807020) : aucun entraînement."""
import json
import os

from shion_data.dev_panel import generate_panel
from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                        resolve_eval_filter_source)
from shion_data.synthetic_v11_trial import (
    TRIAL_PLAN, generate_trial_pool, group_split,
    normalized_code_signature)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pool():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    panel, _ = generate_panel(eval_prompt_hashes=ph,
                              eval_output_hashes=oh)
    records, stats = generate_trial_pool(ph, oh, panel)
    return records, stats, panel


def test_plan_counts_and_budget_fixed():
    assert sum(TRIAL_PLAN["categories"].values()) == 3000
    assert TRIAL_PLAN["micro_steps"] == 2700 * 2 // 4 == 1350
    assert TRIAL_PLAN["optimizer_steps"] == 675
    assert TRIAL_PLAN["records_seen"] == 5400


def test_normalized_signature_ignores_names_and_numbers():
    a = "@UVI\n@SYNTAX INDENT\nx = 3\n! x\n"
    b = "@UVI\n@SYNTAX INDENT\nreserve = 99\n! reserve\n"
    assert normalized_code_signature(a) == normalized_code_signature(b)
    c = "@UVI\n@SYNTAX INDENT\nx = 3\n% 2 ->\n    ! x\n"
    assert normalized_code_signature(a) != normalized_code_signature(c)


def test_pool_separation_variation_and_split():
    records, stats, panel = _pool()
    assert len(records) == 3000
    assert stats["verification_rejects"] == 0
    assert stats["panel_exact_rejects"] == 0
    assert stats["normalized_collision_rejects"] == 0
    assert stats["eval_overlap_rejects"] == 0
    for cat, quota in TRIAL_PLAN["categories"].items():
        assert stats["by_category"][cat] == quota
    # Paires de variation : groupes de 2, traces différentes.
    for cat in TRIAL_PLAN["variation_pairs"]:
        groups = {}
        for r in records:
            if r["category"] == cat:
                groups.setdefault(r["contrast_group"], []).append(r)
        assert len(groups) == 300
        assert all(len(v) == 2 for v in groups.values())
        assert all(v[0]["expected_output_sha256"] !=
                   v[1]["expected_output_sha256"]
                   for v in groups.values())
    # Aucune signature normalisée commune avec le panel.
    panel_norm = {normalized_code_signature(
        r["messages"][2]["content"].split("```uvi\n")[1]
        .rsplit("\n```", 1)[0] + "\n") for r in panel}
    assert not ({r["normalized_code_sha256"] for r in records}
                & panel_norm)
    train, val = group_split(records)
    assert (len(train), len(val)) == (2700, 300)
    assert not ({r["contrast_group"] for r in train} &
                {r["contrast_group"] for r in val})


def test_committed_manifest_matches_plan():
    path = os.path.join(ROOT, "shion_data", "data",
                        "v11_trial_plan_manifest.json")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["counts"]["pool"] == 3000
    assert manifest["counts"]["train"] == 2700
    assert manifest["counts"]["val"] == 300
    assert manifest["token_lengths"]["skipped_too_long"] == 0
    assert manifest["token_lengths"]["max_seq_len_needed"] <= 384
    assert manifest["answers_or_weights_published"] is False
