import json

import pytest

from shion_gpu.contract_experiment import attempt, decode
from shion_native.intent_eval import behavior
from shion_native.data import make_prompt


PROMPT = make_prompt('generate', 'Les entiers "debut", "ajout" et "tours" sont fournis. En boucle fixe, additionne ajout à debut tours fois puis affiche seulement le total.')
SPEC = {"requires": ["ForNode"], "cases":[
    {"inputs":{"debut":5,"ajout":3,"tours":4},"output":["17"]},
    {"inputs":{"debut":8,"ajout":3,"tours":0},"output":["8"]},
]}
GOOD = "@UVI\ntotal = debut\n% tours ->\n    total = total + ajout\n! total"
BAD = "@UVI\n% tours ->\n    ! debut"


def model(source, spec=SPEC, messages=None):
    outputs = iter((json.dumps(spec), source))
    def generate(prompt, *, message_builder):
        assert prompt == PROMPT
        if messages is not None:
            messages.append(message_builder(prompt))
        return next(outputs)
    return generate


def test_gates_real_vm_and_isolates_benchmark():
    messages = []
    result, report = attempt(PROMPT, model(GOOD, messages=messages))
    assert result == GOOD
    assert report["synthetic"]["intent_cases"] == 2
    assert "17" in messages[1][-1]["content"]
    assert '"17"' not in messages[0][-1]["content"]
    unseen = [{"inputs": {"debut":1,"ajout":2,"tours":2}, "output":["5"]},
              {"inputs": {"debut":4,"ajout":-2,"tours":1}, "output":["2"]}]
    assert behavior(result, unseen, requires=["ForNode"])["intent"]


@pytest.mark.parametrize("program,issue", [
    (BAD, "trace"),
    ("@UVI\n! 17", "shape"),
    ("@UVI\n% tours ->\n    debut = debut + ajout\n! debut", "state"),
])
def test_valid_executable_is_not_a_pass(program, issue):
    source, result = attempt(PROMPT, model(program))
    assert source == ""
    assert result["stage"] == "self_check_failed"
    assert result["synthetic"]["executed"] == 2
    assert result["synthetic"]["failures"][issue] >= 1


def test_no_guessing_if_contract_missing():
    calls = []
    assert attempt(PROMPT, model(GOOD, spec=None, messages=calls)) == ("", {"stage":"clarification"})
    assert len(calls) == 1


@pytest.mark.parametrize("value", ['{"requires":[],"requires":[],"cases":[]}', '{}',
        'null', '[]', 'a'*1601, '{"requires":[{}],"cases":[]}',
        json.dumps({"requires": ["AdminBlockNode"], "cases": SPEC["cases"]}),
        json.dumps({"requires": [], "cases": [SPEC["cases"][0]] * 2}),
        json.dumps({"requires": [], "cases": [SPEC["cases"][0], {"inputs":{"autre":3},"output":["3"]}]}),
])
def test_malformed_contracts_fail_closed(value):
    assert decode(PROMPT, value) is None


def test_admin_stays_blocked():
    source, report = attempt(PROMPT, model("@UVI\n@admin ->\n    ! debut"))
    assert not source and report["stage"] == "self_check_failed"
    assert not report["synthetic"]["capability_free"]
