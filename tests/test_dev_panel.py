import json
import os
import statistics

from shion_data.dev_gate import manifest_sha256, validate_manifest
from shion_data.dev_panel import (CATEGORIES, generate_panel,
                                  panel_manifest)
from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                        resolve_eval_filter_source)

HERE = os.path.dirname(os.path.abspath(__file__))


def _panel():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return generate_panel(eval_prompt_hashes=ph,
                          eval_output_hashes=oh)


def test_panel_matches_committed_anchor():
    records, stats = _panel()
    manifest = panel_manifest(records)
    validate_manifest(manifest)
    anchor = json.load(open(os.path.join(
        HERE, "..", "shion_data", "data",
        "dev_panel_v10_manifest.json"), encoding="utf-8"))
    assert manifest == anchor["manifest"]
    assert manifest_sha256(manifest) == anchor["manifest_sha256"]
    assert stats["verification_rejects"] == 0
    assert len(records) == 90


def test_panel_long_composed_no_frozen_families():
    records, _ = _panel()
    lens = [len(r["messages"][1]["content"]) for r in records]
    assert statistics.median(lens) >= 300
    families = {r["generator_family"] for r in records}
    assert families == {"dev-v10/%s" % c for c in CATEGORIES}
    assert sum(1 for r in records
               if r["imposed_name_applicable"]) >= 10
    assert len({r["contrast_group"] for r in records}) == 90


def test_threshold_equality_negative_control():
    """Ylan 6424351794 : > au lieu de >= doit échouer à l'égalité."""
    from shion_data.synthetic import verify_code
    records, _ = _panel()
    diag = [r for r in records
            if r["category"] == "diagnostic_repair_long"]
    assert len(diag) == 15
    for record in diag:
        code = record["messages"][2]["content"].split(
            "```uvi\n")[1].split("```")[0]
        assert ">=" in code
        wrong = code.replace(">=", ">")
        assert not verify_code(
            wrong, record["expected_output"])["output_match"]


def test_diagnostic_prompt_copy_fails_reference_passes():
    """Ylan 6424377164 : copier le bloc fautif doit échouer."""
    from shion_data.synthetic import verify_code
    records, _ = _panel()
    diag = [r for r in records
            if r["category"] == "diagnostic_repair_long"]
    assert len(diag) == 15
    for record in diag:
        prompt = record["messages"][1]["content"]
        buggy = prompt.split("```uvi\n")[1].split("```")[0]
        reference = record["messages"][2]["content"].split(
            "```uvi\n")[1].split("```")[0]
        assert verify_code(
            reference, record["expected_output"])["output_match"]
        assert not verify_code(
            buggy, record["expected_output"])["output_match"]


def test_protected_state_mutate_restore_negative_control():
    """Mutation suivie de restauration : trace juste, écriture refusée."""
    from shion_data.dev_panel import protected_state_preserved
    from shion_data.synthetic import verify_code
    records, _ = _panel()
    state = [r for r in records if r["protected_vars"]]
    assert len(state) == 30
    for record in state:
        code = record["messages"][2]["content"].split(
            "```uvi\n")[1].split("```")[0]
        var = record["protected_vars"][0]
        assert protected_state_preserved(code, [var])
        lines = code.rstrip("\n").split("\n")
        mutated = "\n".join(
            lines[:-1] + ["%s = %s + 1" % (var, var),
                          "%s = %s - 1" % (var, var),
                          lines[-1]]) + "\n"
        # la trace reste correcte : seul le contrôle d'écriture refuse
        assert verify_code(
            mutated, record["expected_output"])["output_match"]
        assert not protected_state_preserved(mutated, [var])
