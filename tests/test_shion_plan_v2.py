import pytest

from shion_native.data import run_pure
from shion_native.plan import lower_plan
from shion_native.plan_v2 import PlanConstraintV2, from_source_v2, lower_plan_v2


def test_v2_routine_strings_and_early_stop_round_trip():
    plan = ('ROUTINE preparer\nSTR.UPPER "été" => grand\nSTR.LEN grand => taille\n'
            'OUT grand\nOUT taille\nEND\nRUN preparer\nSTOP\nOUT 8')
    source = lower_plan_v2(plan)
    assert "\n@STOP\n" in source
    assert from_source_v2(source) == plan
    result = run_pure(source)
    assert result.trapped is None
    assert result.output == ["ÉTÉ", 3]
    with pytest.raises(ValueError):
        lower_plan(plan)


def test_v2_constraint_controls_blocks_and_does_not_grant_capabilities():
    guide = PlanConstraintV2()
    assert guide.accepts(b"ROUTINE prep\n")
    assert not guide.finish(b"ROUTINE prep\n")
    assert not guide.accepts(b"ROUTINE prep\nEND")
    assert not guide.accepts(b'ROUTINE prep\nSTR.UPPER "abc" => a.__class__\n')
    assert not guide.accepts(b"ROUTINE prep\nOUT 1\nEND\nMODULE")
    assert guide.finish(b"OUT 4\nSTOP") == "OUT 4\nSTOP"
    with pytest.raises(ValueError):
        lower_plan_v2("OUT 1\u2028STOP")
