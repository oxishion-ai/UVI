"""Tests décodage Track B : pénalités/greedy moteur, sweep sur
validation synthétique (jamais l'évaluation), réparation contrainte
avec scores brut/système séparés. Faux backends partout, sauf un test
d'intégration parse+exécution réels sur un programme minuscule."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from shion.engine import ShionEngine, _sample, apply_decoding_penalties
from shion_data.decoding import (
    DecodingSettings, ValidationExample, build_repair_prompt,
    default_grid, engine_backend, extract_code, repair_generate,
    repetition_metrics, score_response, summarize_repair_results,
    sweep_decoding,
)

VALID = "Voici :\n\n```uvi\n@UVI\n@SYNTAX INDENT\n! 42\n```"
INVALID = "```uvi\n@UVI\n@SYNTAX INDENT\nbonjour le monde\n```"
EXAMPLES = [
    ValidationExample("Affiche 42.", ("42",), "val-0"),
    ValidationExample("Affiche 42 aussi.", ("42",), "val-1"),
]


def fake_scorer(code, expected_output):
    """Scorer injecté : parse si en-tête présent, fidèle si `! 42`."""
    parse = "@UVI" in code and "bonjour" not in code
    return {"parse": parse,
            "faithful": parse and "! 42" in code}


# ---------------------------------------------------------------------------
# Moteur : pénalités, greedy, legacy exact
# ---------------------------------------------------------------------------

def test_repetition_penalty_math_and_no_mutation():
    logits = np.array([2.0, -2.0, 1.0, 0.5])
    adjusted = apply_decoding_penalties(
        logits, history_ids=[0, 1, 0], repetition_penalty=2.0)
    # CTRL : positif divisé, négatif multiplié, une fois par token
    # distinct (pas par occurrence).
    assert adjusted[0] == pytest.approx(1.0)
    assert adjusted[1] == pytest.approx(-4.0)
    assert adjusted[2] == pytest.approx(1.0)
    assert np.array_equal(logits, [2.0, -2.0, 1.0, 0.5])  # intact


def test_frequency_penalty_scales_with_count():
    adjusted = apply_decoding_penalties(
        np.array([3.0, 3.0]), history_ids=[0, 0, 0, 1],
        frequency_penalty=0.5)
    assert adjusted[0] == pytest.approx(3.0 - 1.5)
    assert adjusted[1] == pytest.approx(3.0 - 0.5)


def test_no_repeat_ngram_bans_completion_only():
    logits = np.array([0.0, 5.0, 4.0, 3.0])
    # Historique 1,2,1 : le token 2 compléterait le bigramme (1,2).
    adjusted = apply_decoding_penalties(
        logits, history_ids=[1, 2, 1], no_repeat_ngram_size=2)
    assert adjusted[2] == -np.inf
    assert adjusted[1] == 5.0 and adjusted[3] == 3.0
    # n=1 bannissant tout le vocabulaire : ignoré, pas d'argmax -inf.
    adjusted = apply_decoding_penalties(
        np.array([1.0, 2.0]), history_ids=[0, 1], no_repeat_ngram_size=1)
    assert np.array_equal(adjusted, [1.0, 2.0])


def test_default_penalties_are_identity():
    logits = np.array([0.3, -1.2, 4.0])
    adjusted = apply_decoding_penalties(logits, history_ids=[0, 2, 2])
    assert np.array_equal(adjusted, logits)


def test_greedy_is_deterministic_argmax_and_ignores_rng():
    class ExplodingRng:
        def choice(self, *a, **k):
            raise AssertionError("greedy ne doit pas consommer le rng")

    logits = np.array([0.1, 2.0, 2.0, -1.0])
    for temperature in (0.0, -1.0):
        assert _sample(logits, temperature, 0.9, ExplodingRng()) == 1
    # Pénalité appliquée AVANT l'argmax : le favori répété cède.
    assert _sample(np.array([2.0, 1.5]), 0.0, 1.0, ExplodingRng(),
                   history_ids=[0], repetition_penalty=2.0) == 1


def test_legacy_sampling_unchanged_with_defaults():
    """Défauts = échantillonnage historique exact, graine par graine."""
    logits = np.array([2.0, 1.0, 0.5, -0.5, 0.0])
    for seed in range(20):
        # Réimplémentation de l'ancien _sample (température/top-p).
        scaled = logits / max(0.2, 1e-4)
        order = np.argsort(-scaled)
        probs = np.exp(scaled[order] - scaled[order].max())
        probs /= probs.sum()
        cutoff = int(np.searchsorted(np.cumsum(probs), 0.9)) + 1
        keep, p = order[:cutoff], probs[:cutoff]
        expected = int(np.random.default_rng(seed).choice(
            keep, p=p / p.sum()))
        got = _sample(logits, 0.2, 0.9, np.random.default_rng(seed),
                      history_ids=[0, 0, 1])  # historique sans pénalité
        assert got == expected


def test_invalid_decoding_parameters_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        _sample(np.zeros(3), math.nan, 0.9, rng)
    with pytest.raises(ValueError):
        _sample(np.zeros(3), 0.2, 0.9, rng, repetition_penalty=0.0)
    with pytest.raises(ValueError):
        _sample(np.zeros(3), 0.2, 0.9, rng, no_repeat_ngram_size=-1)
    with pytest.raises(ValueError):
        DecodingSettings(top_p=0.0)
    with pytest.raises(ValueError):
        DecodingSettings(repetition_penalty=-1.0)


def _fake_engine(logits_by_step):
    """ShionEngine sans checkpoint : forward factice, logits scriptés."""
    engine = ShionEngine.__new__(ShionEngine)
    engine.config = SimpleNamespace(max_seq_len=64, window=8,
                                    d_model=4, n_layer=1)
    engine.globals = SimpleNamespace(embed=np.eye(4, dtype=np.float32))
    engine._encode = lambda text: [0]
    engine._decode = lambda ids: "".join(str(i) for i in ids)
    steps = iter(logits_by_step)
    engine._forward_step = lambda x, kv, position=0: next(steps)
    return engine


def test_generate_greedy_and_repetition_penalty_end_to_end():
    # Logits constants favorisant le token 1, puis 2 : sans pénalité
    # greedy répète 1 ; rep=4 fait basculer vers 2 dès la 2e position
    # (3/4 < 2), puis les deux sont pénalisés une fois chacun
    # (3/4 > 2/4) et 1 reprend la tête.
    constant = [np.array([0.0, 3.0, 2.0, -1.0])] * 10
    engine = _fake_engine(list(constant))
    assert engine.generate("Q", max_new_tokens=4, temperature=0.0) == "1111"
    engine = _fake_engine(list(constant))
    assert engine.generate("Q", max_new_tokens=4, temperature=0.0,
                           repetition_penalty=4.0) == "1211"
    # Même graine, température > 0, défauts : reproductible.
    engine = _fake_engine(list(constant))
    a = engine.generate("Q", max_new_tokens=4, temperature=0.2,
                        rng=np.random.default_rng(7))
    engine = _fake_engine(list(constant))
    b = engine.generate("Q", max_new_tokens=4, temperature=0.2,
                        rng=np.random.default_rng(7))
    assert a == b


def test_chat_passes_decoding_kwargs_and_cuts_at_next_question():
    seen = {}

    class FakeEngine:
        def chat(self, history, prompt, **kwargs):
            seen.update(kwargs)
            return VALID

    backend = engine_backend(FakeEngine())
    settings = DecodingSettings(temperature=0.0, top_p=1.0,
                                repetition_penalty=1.1)
    assert backend("Affiche 42.", settings, seed=123) == VALID
    assert seen["temperature"] == 0.0
    assert seen["repetition_penalty"] == 1.1
    assert seen["max_new_tokens"] == 160
    assert isinstance(seen["rng"], np.random.Generator)


# ---------------------------------------------------------------------------
# Extraction, répétition, scoring
# ---------------------------------------------------------------------------

def test_extract_code_variants():
    assert extract_code(VALID).startswith("@UVI")
    assert extract_code("blabla\n@UVI\n@SYNTAX INDENT\n! 42\n") \
        .startswith("@UVI")
    assert extract_code("juste de la prose") == "juste de la prose"
    assert extract_code("") == ""


def test_repetition_metric():
    repetitive = repetition_metrics("! 42\n! 42\n! 42\n! 42\n")
    varied = repetition_metrics("! 42\n! 43\n! 44\n! 45\n")
    assert repetitive.score > 0.7
    assert varied.score == 0.0
    assert repetition_metrics("").score == 0.0
    loop = repetition_metrics(" ".join(["a b c d"] * 6))
    assert loop.repeated_ngram_ratio > 0.5


def test_score_response_real_verification_and_empty_guard():
    score = score_response(VALID, ["42"])  # verify_code réel
    assert score.parse_valid and score.faithful
    wrong = score_response(VALID, ["43"])
    assert wrong.parse_valid and not wrong.faithful
    # Le parser accepte vacuement le vide : jamais parse/fidèle ici.
    empty = score_response("", [])
    assert not empty.parse_valid and not empty.faithful
    # Sans oracle : parsing seul, fidélité non mesurée, pas d'exécution.
    unscored = score_response(VALID)
    assert unscored.parse_valid and unscored.faithful is None


# ---------------------------------------------------------------------------
# Sweep : validation synthétique uniquement, sélection honnête
# ---------------------------------------------------------------------------

def test_sweep_refuses_eval_dataset_before_any_backend_call():
    calls = []

    def backend(instruction, settings, seed):
        calls.append(seed)
        return VALID

    with pytest.raises(ValueError, match="validation synthétique"):
        sweep_decoding(backend, EXAMPLES, dataset_kind="eval_v7")
    assert calls == []


def test_sweep_selects_faithful_then_parse_and_pairs_seeds():
    calls = []

    def backend(instruction, settings, seed):
        calls.append((settings.label(), seed))
        if settings.repetition_penalty >= 1.1:
            return VALID                       # fidèle
        if settings.temperature == 0.0:
            return VALID.replace("! 42", "! 7")  # parse, infidèle
        return INVALID                         # ne parse pas

    grid = (DecodingSettings(temperature=0.2, top_p=0.9),
            DecodingSettings(temperature=0.0, top_p=1.0),
            DecodingSettings(temperature=0.2, top_p=0.9,
                             repetition_penalty=1.1))
    sweep = sweep_decoding(backend, EXAMPLES, grid=grid, base_seed=100,
                           scorer=fake_scorer)
    assert sweep.best.settings.repetition_penalty == 1.1
    assert sweep.best.faithful_count == 2
    assert sweep.ranked[1].settings.temperature == 0.0  # parse > rien
    assert sweep.ranked[1].parse_count == 2
    assert sweep.ranked[2].parse_count == 0
    # Graines appariées : même graine par prompt pour chaque réglage.
    seeds_by_setting = {}
    for label, seed in calls:
        seeds_by_setting.setdefault(label, []).append(seed)
    assert all(seeds == [100, 101]
               for seeds in seeds_by_setting.values())
    # Déterministe : même sweep, même classement.
    again = sweep_decoding(backend, EXAMPLES, grid=grid, base_seed=100,
                           scorer=fake_scorer)
    assert [r.settings for r in again.ranked] == \
        [r.settings for r in sweep.ranked]


def test_sweep_tiebreak_prefers_less_repetition_then_shorter():
    def backend(instruction, settings, seed):
        if settings.repetition_penalty > 1.0:
            return VALID
        return VALID + "\n" + "\n".join(["répétition"] * 8)

    grid = (DecodingSettings(repetition_penalty=1.0),
            DecodingSettings(repetition_penalty=1.1))
    sweep = sweep_decoding(backend, EXAMPLES, grid=grid,
                           scorer=fake_scorer)
    # Fidélité et parse égaux : la réponse non répétitive gagne.
    assert sweep.best.settings.repetition_penalty == 1.1
    assert sweep.best.mean_repetition < sweep.ranked[1].mean_repetition


def test_sweep_backend_failure_counts_as_failed_generation():
    def backend(instruction, settings, seed):
        raise RuntimeError("backend en panne")

    sweep = sweep_decoding(backend, EXAMPLES[:1],
                           grid=(DecodingSettings(),), scorer=fake_scorer)
    result = sweep.best
    assert result.faithful_count == 0 and result.parse_count == 0
    assert "backend en panne" in result.examples[0].backend_error


def test_sweep_accepts_synthetic_record_dicts():
    records = [{
        "messages": [{"role": "system", "content": "sys"},
                     {"role": "user", "content": "Affiche 42."},
                     {"role": "assistant", "content": VALID}],
        "expected_output": ["42"],
    }]
    sweep = sweep_decoding(lambda i, s, seed: VALID, records,
                           grid=(DecodingSettings(),), scorer=fake_scorer)
    assert sweep.best.faithful_count == 1


def test_default_grid_includes_pr7_baseline_and_greedy():
    grid = default_grid()
    assert any(s.temperature == 0.2 and s.top_p == 0.9
               and s.repetition_penalty == 1.0 for s in grid)
    assert any(s.greedy for s in grid)
    assert all(s.max_new_tokens == 160 for s in grid)


# ---------------------------------------------------------------------------
# Réparation : une tentative, parse seulement, brut != système
# ---------------------------------------------------------------------------

def test_repair_not_attempted_when_raw_parses_even_if_unfaithful():
    calls = []

    def backend(instruction, settings, seed):
        calls.append(instruction)
        return VALID.replace("! 42", "! 7")  # parse, mauvaise sortie

    result = repair_generate(backend, "Affiche 42.", ["42"],
                             scorer=fake_scorer)
    assert len(calls) == 1
    assert not result.repair_attempted
    assert result.repair_response is None and result.repair_score is None
    assert result.system_response == result.raw_response
    assert result.raw_score.parse_valid and not result.raw_score.faithful
    assert result.system_score is result.raw_score


def test_repair_once_with_diagnostic_and_separate_scores():
    calls = []

    def backend(instruction, settings, seed):
        calls.append((instruction, seed))
        return INVALID if len(calls) == 1 else VALID

    result = repair_generate(backend, "Affiche 42.", ["42"], seed=5,
                             scorer=fake_scorer)
    assert len(calls) == 2  # exactement une réparation
    repair_prompt, repair_seed = calls[1]
    assert "Affiche 42." in repair_prompt          # consigne d'origine
    assert "bonjour le monde" in repair_prompt     # code fautif
    assert result.diagnostic in repair_prompt      # diagnostic parser
    assert repair_seed != 5                        # graine distincte
    # Brut et système séparés, jamais fusionnés.
    assert not result.raw_score.parse_valid
    assert not result.raw_score.faithful
    assert result.repair_score.faithful
    assert result.system_response == VALID
    assert result.system_score.faithful
    assert result.raw_response == INVALID


def test_repair_still_invalid_means_one_attempt_and_system_is_repair():
    calls = []

    def backend(instruction, settings, seed):
        calls.append(instruction)
        return INVALID

    result = repair_generate(backend, "Affiche 42.", ["42"],
                             scorer=fake_scorer)
    assert len(calls) == 2  # pas de boucle de réparation
    assert result.repair_attempted
    assert not result.system_score.parse_valid
    assert result.system_response == result.repair_response


def test_repair_without_oracle_scores_parse_only():
    responses = iter([INVALID, VALID])
    result = repair_generate(lambda i, s, seed: next(responses),
                             "Affiche 42.")  # parse réel, pas d'exécution
    assert result.repair_attempted
    assert result.raw_score.faithful is None
    assert result.system_score.parse_valid
    assert result.system_score.faithful is None
    assert "bonjour le monde" in result.diagnostic


def test_build_repair_prompt_contains_no_expected_output():
    prompt = build_repair_prompt("Affiche 42.", INVALID, "UnknownNode: x")
    assert "Affiche 42." in prompt and "UnknownNode: x" in prompt


def test_summarize_keeps_raw_and_system_rates_separate():
    def make_backend(responses):
        it = iter(responses)
        return lambda i, s, seed: next(it)

    results = [
        repair_generate(make_backend([VALID]), "Affiche 42.", ["42"],
                        scorer=fake_scorer),
        repair_generate(make_backend([INVALID, VALID]), "Affiche 42.",
                        ["42"], scorer=fake_scorer),
        repair_generate(make_backend([INVALID, INVALID]), "Affiche 42.",
                        ["42"], scorer=fake_scorer),
    ]
    summary = summarize_repair_results(results)
    assert summary["n"] == 3
    assert summary["raw_parse_rate"] == pytest.approx(1 / 3)
    assert summary["system_parse_rate"] == pytest.approx(2 / 3)
    assert summary["raw_faithful_rate"] == pytest.approx(1 / 3)
    assert summary["system_faithful_rate"] == pytest.approx(2 / 3)
    assert summary["repair_attempt_rate"] == pytest.approx(2 / 3)
