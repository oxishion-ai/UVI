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


def test_synthetic_probes_are_bounded_prompt_grounded_scalar_data():
    prompt = make_prompt("generate", 'L’entier valeur est fourni. Affiche valeur.')
    assert experiment.decode_probes(prompt, '[{"valeur":-8},{"valeur":0}]') == [
        {"valeur": -8}, {"valeur": 0}
    ]
    for bad in (
        '[{"cache":2},{"cache":4}]', '[{"valeur":0},{"valeur":0}]',
        '[{"valeur":2},{"valeur":1e300}]', '[{"valeur":{}},{"valeur":2}]',
        '[{"valeur":"a\\nb"},{"valeur":2}]', '[{"valeur":2,"valeur":3},{"valeur":4}]',
        '[{"valeur":2},{"valeur":3},{"valeur":4},{"valeur":5}]',
        '{"inputs":[]}', "null", "",
    ):
        assert experiment.decode_probes(prompt, bad) is None


def test_guided_revision_gets_prompt_only_plan_then_real_vm_traces():
    prompt = make_prompt("generate", "L’entier x est fourni. Affiche x plus 1.")
    draft, fixed = "@UVI\n! x + 2", "@UVI\n! x + 1"
    seen = []

    def generate(text, *, message_builder):
        messages = message_builder(text)
        assert messages[1]["content"] == prompt
        last = messages[-1]["content"]
        seen.append(last)
        if len(seen) == 1:
            assert draft not in last
            return '[{"x":4},{"x":-2}]'
        assert '"output": ["6"]' in last and '"output": ["0"]' in last
        assert '"output": ["5"]' not in last
        return fixed

    result, info = experiment.guided_repair_once(prompt, draft, generate)
    assert result == fixed and info["accepted"]
    assert info["inputs_kind"] == "synthetic"
    assert len(seen) == 2


def test_guided_check_keeps_original_if_probe_execution_or_input_retention_regresses():
    prompt = make_prompt("generate", "L’entier x est fourni. Affiche x.")
    draft = "@UVI\n! x"
    for proposed in ("@UVI\n! 1 / x", "@UVI\nx = 2\n! x"):
        replies = iter(('[{"x":0},{"x":3}]', proposed))
        result, info = experiment.guided_repair_once(prompt, draft, lambda *a, **k: next(replies))
        assert result == draft and not info["accepted"]


def test_no_reliable_probe_means_no_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Should not send missing inputs to the VM")
    monkeypatch.setattr(experiment, "run_isolated", forbidden)
    assert experiment.guided_observe("@UVI\n! x + 1", None)[0]["stage"] == "unverified"
    assert experiment.guided_observe("@UVI\n! x + 1", [])[0]["stage"] == "unverified"
    assert experiment.guided_observe("@UVI\n% 2 ->\n! x", None)[0]["stage"] == "parser"
