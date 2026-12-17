from shion_gpu import repair_experiment as experiment
from shion_native.data import make_prompt


def test_observe_real_parser_position_and_vm_trap():
    parsed = experiment.observe("@UVI\n% 2 ->\n! 8")
    assert parsed["stage"] == "parser"
    assert parsed["code"] == "BLOCK_BODY_EXPECTED"
    assert parsed["source_line"] == 1
    assert parsed["column"] >= 1
    trap = experiment.observe("@UVI\n! 2 / 0")
    assert trap["stage"] == "trap"
    assert trap["code"] == "DIVISION_BY_ZERO"
    assert "Division par zéro" in trap["message"]
    assert experiment.observe("@UVI\n! 12")["output"] == ["12"]


def test_unsafe_candidate_does_not_run(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a privileged candidate must never execute")
    monkeypatch.setattr(experiment, "run_isolated", forbidden)
    assert experiment.observe("@UVI\n@admin ->\n    MEM.ALLOC 2 -> b")["stage"] == "denied"


def test_repair_is_one_call_using_only_original_and_observation():
    draft = "@UVI\n% 2 ->\n! 8"
    fixed = "@UVI\n% 2 ->\n    ! 8"
    original = make_prompt("generate", "Répète l’affichage du nombre 8 deux fois.")
    calls = []

    def generator(prompt, *, message_builder):
        messages = message_builder(prompt)
        calls.append(messages)
        assert prompt == original
        assert messages[1]["content"] == original
        assert "BLOCK_BODY_EXPECTED" in messages[-1]["content"]
        assert "observa" in messages[-1]["content"]
        return fixed

    result, info = experiment.repair_once(original, draft, generator)
    assert len(calls) == 1
    assert result == fixed
    assert info["accepted"]
    assert info["after"] == "executed"


def test_reject_rewrite_that_regresses_sandbox_result():
    original = make_prompt("generate", "Affiche douze.")
    draft = "@UVI\n! 12"
    for wrong in ("@UVI\n! 1 / 0", "def irrelevant(): pass",
                  "@UVI\n@admin ->\n    MEM.ALLOC 2 -> b"):
        result, info = experiment.repair_once(original, draft, lambda *a, **k: wrong)
        assert not info["accepted"]
        assert result == draft


def test_reference_does_not_pass_bare_chatml_marker_back_to_model():
    prompt = make_prompt("generate", "Affiche la chaîne donnée.")
    messages = experiment.review_messages(prompt, '@UVI\n! "<|im_start|>"', {"stage": "executed"})
    assert "<|im_start|>" not in messages[-1]["content"]
