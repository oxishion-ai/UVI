import json

import pytest

pytest.importorskip("numpy")

from shion.uvi_intent import DEFAULT, LABELS, IntentModel, Prediction


@pytest.fixture(scope="module")
def model():
    return IntentModel.load()


@pytest.mark.parametrize(("question", "expected"), [
    ("quel en-tête active les blocs indentés", "indent"),
    ("interpréteur ou exécution en bytecode", "vm"),
    ("comment lancer bootstrap verify", "bootstrap"),
    ("accord de l'hôte pour la lecture d'un port", "ports"),
    ("liste des monuments à Marseille", None),
])
def test_local_inference(model, question, expected):
    result = model.predict(question)
    assert result.intent == expected
    assert 0 < result.score <= 1


def test_empty_and_invalid_input(model):
    assert model.predict(" \t 🪴") == Prediction(None, 0.0)
    with pytest.raises(TypeError):
        model.predict(None)


def test_normalization(model):
    assert model.predict("EXÉCUTION EN BYTECODE") == model.predict("execution en bytecode")


@pytest.mark.parametrize("change", [
    {"version": 999},
    {"labels": list(reversed(LABELS))},
    {"threshold": 0},
    {"w1": [[0.0]]},
    {"b2": [float("nan")] * len(LABELS)},
])
def test_malformed_checkpoint(tmp_path, change):
    state = json.loads(DEFAULT.read_text(encoding="utf-8"))
    state.update(change)
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError):
        IntentModel.load(path)
