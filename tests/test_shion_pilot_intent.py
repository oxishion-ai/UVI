from copy import deepcopy

import pytest

from shion_native.intent_eval import fixture_prompt
from shion_native.pilot_intent import (
    BASE_SUITE_SHA,
    C6_SHA,
    CONFIRMATION_SUITE_SHA,
    PILOT_DATA_SHA,
    SEED,
    STEPS,
    _reference_report,
    benchmarks,
    decision,
)
from shion_native.pilot_pairs import composed_rows


def test_independent_fixed_banks_pass_the_real_vm():
    banks = benchmarks()
    a, b = banks["reference"], banks["confirmation"]
    assert {fixture_prompt(f) for f in a}.isdisjoint(fixture_prompt(f) for f in b)
    for fixtures, sha, cases in ((a, BASE_SUITE_SHA, 14), (b, CONFIRMATION_SUITE_SHA, 27)):
        r = _reference_report(fixtures)
        assert r["suite_sha256"] == sha
        assert r["totals"]["intent_cases"] == cases


def reports():
    control = {}
    for key, sha in (("reference", BASE_SUITE_SHA), ("confirmation", CONFIRMATION_SUITE_SHA)):
        control[key] = {"version": "shion-intent-contract-v1", "checkpoint_sha256": C6_SHA, "suite_sha256": sha,
                        "decode_budget": {"max_tokens": 160, "max_forwards": 384},
                        "totals": {"code_programs": 4, "dialogue": 4, "cases": 14,
                                   "intent_programs": 0, "dialogue_passes": 0, "executed_cases": 3}}
    pilot = deepcopy(control)
    for item in pilot.values():
        item["checkpoint_sha256"] = "a" * 64
        item["provenance"] = {"pilot_intent": True, "parent_sha256": C6_SHA,
                              "data_sha256": PILOT_DATA_SHA, "seed": SEED, "steps": STEPS, "step": STEPS}
        item["totals"].update(intent_programs=1, dialogue_passes=1, executed_cases=8)
    return control, pilot


def test_continuation_gate_needs_both_axes_twice_and_never_automates():
    control, pilot = reports()
    assert decision(control, pilot)["requirements_met"]
    assert not decision(control, pilot)["auto_resume"]
    pilot["confirmation"]["totals"]["dialogue_passes"] = 0
    assert not decision(control, pilot)["requirements_met"]
    pilot["confirmation"]["totals"]["dialogue_passes"] = 1
    pilot["reference"]["totals"]["executed_cases"] = 2
    assert not decision(control, pilot)["requirements_met"]


def test_comparison_refuses_a_mismatched_budget_or_checkpoint():
    control, pilot = reports()
    pilot["confirmation"]["decode_budget"]["max_forwards"] = 256
    with pytest.raises(ValueError, match="non appariée"):
        decision(control, pilot)
    control, pilot = reports()
    pilot["confirmation"]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Un seul checkpoint"):
        decision(control, pilot)


def test_composed_examples_are_new_grouped_pairs_and_have_open_cases():
    rows = composed_rows()
    groups = {r["group"] for r in rows}
    assert len(rows) == 72 == 2 * len(groups)
    assert all(sum(r["group"] == g for r in rows) == 2 for g in groups)
    assert sum(bool(r.get("behavior_cases")) for r in rows) == 24

def test_comparison_refuses_invalid_training_provenance():
    control, pilot = reports()
    pilot["confirmation"]["provenance"]["data_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="provenance"):
        decision(control, pilot)
