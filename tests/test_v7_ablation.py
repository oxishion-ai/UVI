"""Tests ablation décodage v7 : réglages comparés figés."""
from shion_data.v7_ablation import ABLATION_SETTINGS


def test_ablation_settings_greedy_vs_v5():
    assert set(ABLATION_SETTINGS) == {"greedy", "t02"}
    greedy = ABLATION_SETTINGS["greedy"]
    assert greedy["temperature"] == 0.0 and greedy["top_p"] == 1.0
    t02 = ABLATION_SETTINGS["t02"]
    # Réglage exact de la mesure v5 (PR #10).
    assert t02["temperature"] == 0.2 and t02["top_p"] == 0.9
    assert t02["repetition_penalty"] == 1.0
    # Tout le reste identique : seule la température/top_p diffère.
    for key in ("repetition_penalty", "frequency_penalty",
                "no_repeat_ngram_size", "max_new_tokens"):
        assert greedy[key] == t02[key]
