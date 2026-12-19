"""Tests ablation v5-greedy : réglage = greedy exact v6."""
from shion_data.v7_ablation import ABLATION_SETTINGS
from shion_data.v7_v5_greedy import (BENCH_CORRECTED_COMMIT,
                                     GREEDY_SETTINGS)


def test_v5_greedy_matches_v6_greedy():
    assert GREEDY_SETTINGS == ABLATION_SETTINGS["greedy"]
    assert GREEDY_SETTINGS["temperature"] == 0.0


def test_v5_greedy_uses_corrected_harness():
    assert BENCH_CORRECTED_COMMIT.startswith("1f7957a")
