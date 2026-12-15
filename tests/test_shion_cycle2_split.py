"""Corpus isolation is checked in CI without PyTorch."""
from collections import Counter

from shion_native.cycle2 import LEGACY_DATA, dataset_signature, datasets
from shion_native.data import build_corpus


def test_cycle2_preserves_benchmark_and_keeps_external_groups_out_of_training():
    baseline = build_corpus()
    assert dataset_signature(baseline) == LEGACY_DATA
    splits, external = datasets()
    assert splits["test"] == baseline["test"]
    assert Counter(row["task"] for row in external) == {"chat": 12, "generate": 8}
    for key in ("group", "prompt"):
        assert not {r[key] for r in external} & {r[key] for r in splits["train"] + splits["validation"]}
    for task in ("generate", "chat"):
        assert sum(r["task"] == task for r in splits["train"]) > sum(
            r["task"] == task for r in baseline["train"])
