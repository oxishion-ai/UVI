"""Align only invalid operations using an undefined operand in DEF/WHILE."""
import pytest

from conftest import assert_engines_agree


@pytest.mark.parametrize("body", [
    "    %% n > 0 ->\n        total = total + n\n        n = n - 1\n",
    "    %% n < seuil ->\n        n = n + 1\n",
    "    %% n > 0 ->\n        total = -total\n        n = n - 1\n",
])
def test_undefined_operand_operation_has_same_code(body):
    src = ("@UVI\navant = 7\n! avant\nDEF f(n) ->\n" + body
           + "    _retour = n\nCALL f(2) -> resultat\n! resultat\n")
    host, evaluator, vm = assert_engines_agree(src)
    assert host.sortie == ["7"]
    assert [err.kind for err in evaluator.last_errors] == [vm.trapped] == ["INVALID_OPERATION"]
    assert evaluator.memoire == vm.variables == {"avant": 7}


def test_missing_value_stays_empty_in_a_valid_expression():
    src = """@UVI
DEF f(n) ->
    %% n > 0 ->
        ! absent + "!"
        n = n - 1
    _retour = absent
CALL f(1) -> resultat
! resultat
"""
    host, evaluator, vm = assert_engines_agree(src)
    assert host.sortie == ["!", ""]
    assert not evaluator.last_errors and vm.trapped is None
    assert evaluator.memoire == vm.variables == {"resultat": ""}
