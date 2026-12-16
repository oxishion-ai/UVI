"""Frozen test suites and multi-turn contradiction checks, without Torch."""
from collections import Counter

from shion_native import cycle2, cycle3
from shion_native.data import evaluate


def test_cycle3_keeps_prior_frozen_partitions_and_isolates_new_cases():
    prior, external = cycle2.datasets()
    actual, tests, new, additions = cycle3.datasets()
    assert tests["legacy"] == prior["test"]
    assert tests["cycle2_external"] == external
    assert Counter(row["task"] for row in tests["cycle3_external"]) == {"chat": 12, "generate": 11}
    assert new and additions == 1480
    assert len(actual["train"]) > len(prior["train"])


def test_dialogue_rejects_contradictory_facts_even_if_correct_clue_is_present():
    row = {"task": "chat", "prompt": "récap", "answer": "Il faut 4 espaces.",
           "clues": ["4 espaces"], "forbidden": ["tabulation est autorisée"]}
    assert evaluate([row], lambda _: "Il faut 4 espaces.")["chat"]["passed"] == 1
    assert evaluate([row], lambda _: "Il faut 4 espaces. La tabulation est autorisée.")["chat"]["passed"] == 0
