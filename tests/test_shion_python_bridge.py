"""Experimental bridge checks; synthetic examples, not model-evaluation fixtures."""
import pytest

from shion_gpu.python_bridge import Unsupported, translate
from shion_native.data import _safe, parse_source
from shion_native.intent_eval import behavior
from shion_native.sandbox import run_isolated


def test_index_is_read_only_scoped_and_hygienic():
    source = "compte = 0\nfor indice in range(3):\n    if n + indice <= borne:\n        compte += 1\nprint(compte)"
    program = translate(source, reserved_names=iter(("_uvishion_ix_1",)))
    assert "_uvishion_ix_1 " not in program and "_uvishion_ix_2" in program
    cases = [
        {"inputs": {"n": 2, "borne": 2}, "output": ["1"]},
        {"inputs": {"n": 5, "borne": 2}, "output": ["0"]},
    ]
    assert behavior(program, cases, requires=["ForNode", "IfNode"])["intent"]


def test_array_temporaries_deconflicted():
    source = "t = [0, 9]\nprint(t[0])\nprint(len(t))"
    program = translate(source, reserved_names={"_shion_bridge_1", "_shion_bridge_2"})
    assert "_shion_bridge_1 " not in program and "_shion_bridge_2 " not in program
    assert _safe(parse_source(program))
    assert run_isolated(program).output == ["0", "2"]


def test_nested_loops_keep_distinct_indices():
    source = "compte = 0\nfor i in range(3):\n    for j in range(2):\n        if i >= j:\n            compte += 1\nprint(compte)"
    assert run_isolated(translate(source)).output == ["5"]


def test_function_result_is_captured_before_print():
    source = "def mesure(x):\n    resultat = x + 3\n    return resultat\na = mesure(9)\nprint(a)"
    assert run_isolated(translate(source)).output == ["12"]


@pytest.mark.parametrize("source", [
    "import math", "print(a.b)", "print(1,2)", "for i in range(4):\n    i = 3",
    "for i in range(4):\n    print(i)\nprint(i)",
    "for i in range(4):\n    for i in range(2):\n        print(i)",
    "_uvishion_ix_1 = 2", 'print("a{n}")', 'print("a\\nb")',
    "def f():\n    if True:\n        return 2\n    return 1", "[print(v) for v in x]",
    "@decorateur\ndef f():\n    return 2", "for i in range(2, 4):\n    print(i)",
    "helper(2)", "print(1**50)", "tableau = [" + ",".join(["1"] * 300) + "]",
])
def test_unsupported_syntax_does_not_produce_a_script(source):
    with pytest.raises(Unsupported):
        translate(source)


def test_refuses_bad_reserved_names():
    with pytest.raises(Unsupported):
        translate("print(1)", reserved_names=["not a variable"])
