import pytest
from shion_native.cycle8_literals import bind_code, encode_code_target, restore_string_slots
from shion_native.data import make_prompt, run_pure
from shion_native.literals import restore
from shion_native.plan_v2 import lower_plan_v2


def test_bind_only_request_literals_validate_roundtrip():
    p = make_prompt("generate",'Affiche « gare bleue », puis “Étage 12”, puis 63.')
    text,nums,strings = bind_code(p)
    assert strings=={"STRREF00":" gare bleue ","STRREF01":"Étage 12"}
    assert nums=={"NUMREF00":"63"}
    assert "STRREF00" in text
    encoded=encode_code_target("OUT ' gare bleue '\nOUT \"Étage 12\"\nOUT 63",nums,strings)
    assert encoded=='OUT "STRREF00"\nOUT "STRREF01"\nOUT NUMREF00'
    v=run_pure(lower_plan_v2(restore_string_slots(restore(encoded,nums),strings)))
    assert v.trapped is None and v.output==[" gare bleue ","Étage 12",63]


def test_bare_unknown_and_partial_markers_do_not_interpolate():
    table={"STRREF00":'un guillemet " à copier'}
    assert restore_string_slots('OUT "STRREF00"',table)=='OUT "un guillemet \\" à copier"'
    for s in ('OUT STRREF00','OUT "STRREF01"','OUT "avant STRREF00"'):
        with pytest.raises(ValueError):
            restore_string_slots(s,table)
    assert bind_code(make_prompt("generate",'Montre "{variable}"'))[2]=={}
