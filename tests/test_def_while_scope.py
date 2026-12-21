"""Preserve documented global lookup and local writes in indented DEF."""
import pytest

from conftest import assert_engines_agree


@pytest.mark.parametrize("capture", ["CALL compter() -> compte",
                                     "compte = CALL compter()"])
def test_def_while_reads_global_not_callers_binding(capture):
    src = """@UVI
seuil = 2
DEF compter() ->
    i = 0
    %% i < seuil ->
        i = i + 1
    seuil = 99
    _retour = i
DEF enveloppe() ->
    seuil = 4
    CAPTURE
    ! seuil
    _retour = compte
CALL enveloppe() -> resultat
! resultat
""".replace("CAPTURE", capture)
    host, evaluator, vm = assert_engines_agree(src)
    assert host.sortie == ["4", "2"]
    assert vm.trapped is None and not evaluator.last_errors
    assert evaluator.memoire == vm.variables == {"seuil": 2, "resultat": 2}


def test_recursive_def_while_does_not_inherit_callers_local_bindings():
    src = """@UVI
seuil = 2
DEF compter(n) ->
    _retour = seuil
    %% n > 0 ->
        seuil = 100
        CALL compter(n - 1) -> dessous
        _retour = dessous + 1
        n = 0
CALL compter(3) -> resultat
! resultat
"""
    host, evaluator, vm = assert_engines_agree(src)
    assert host.sortie == ["5"]
    assert vm.trapped is None and not evaluator.last_errors
    assert evaluator.memoire == vm.variables == {"seuil": 2, "resultat": 5}


def test_explicit_parameter_is_evaluated_in_scope_of_caller():
    src = """@UVI
seuil = 2
DEF compter(seuil) ->
    i = 0
    %% i < seuil ->
        i = i + 1
    _retour = i
DEF enveloppe() ->
    seuil = 4
    CALL compter(seuil) -> compte
    _retour = compte
CALL enveloppe() -> resultat
! resultat
"""
    host, evaluator, vm = assert_engines_agree(src)
    assert host.sortie == ["4"]
    assert vm.trapped is None and not evaluator.last_errors
    assert evaluator.memoire == vm.variables == {"seuil": 2, "resultat": 4}
