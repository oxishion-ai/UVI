from collections import Counter

import pytest

from shion_native.data import run_pure
from shion_native.plan import from_source, lower_plan


def test_nested_plan_roundtrips_with_real_parser_and_vm():
    plan = "SET x 0\nREP 3\nIF x > 0\nOUT x\nELSE\nOUT 8\nEND\nSET x x + 1\nEND"
    source = lower_plan(plan)
    assert source == "@UVI\nx = 0\n% 3 ->\n    ~ x > 0 ->\n        ! x\n    || ->\n        ! 8\n    x = x + 1"
    assert run_pure(source).output == [8, 1, 2]
    assert from_source(source) == plan


@pytest.mark.parametrize("plan", [
    "OUT 1\nEND", "REP 2\nOUT 1", "IF 1\nOUT 0\nELSE\nOUT 1\nELSE\nOUT 2\nEND",
    'OUT 1 | IO.WRITE "x" -> "y"', "CALL IO.READ() => x", "OUT SHION.ASK('hey')",
    "MEM.ALLOC 2 => x", 'OUT 4\nMODULE "std:text" -> t',
])
def test_lowerer_refuses_malformed_or_capability_bearing_plan(plan):
    with pytest.raises(ValueError):
        lower_plan(plan)


def test_dialogue_and_plans_stay_out_of_earlier_benchmarks():
    from shion_native.cycle4 import datasets
    result, frozen, new = datasets()
    assert len(frozen["legacy"]) == 444
    assert Counter(row["task"] for row in frozen["cycle4_external"]) == {"generate":12,"chat":6}
    assert new.isdisjoint(r["prompt"] for rows in frozen.values() for r in rows)
    assert any("plan_answer" in row for row in result["train"])
