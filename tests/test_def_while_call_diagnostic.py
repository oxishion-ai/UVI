"""Both engines use the same source diagnostic for calls in indented WHILE."""
import pytest

from conftest import assert_engines_agree
from uvi_engine import HeadlessHost, InMemoryVFS, UVIEngine, UVILexer, UVIParser, UVIBytecodeCompilerV2, UVISyntaxError, compile_and_run


@pytest.mark.parametrize("condition", [
    "CALL valide(n) == 1",
    "valide(n) == 1",
    "n > 0 AND (valide(n) == 1)",
])
def test_call_in_while_condition_has_common_source_diagnostic(condition):
    src = f"""@UVI
! "avant"
DEF valide(n) ->
    _retour = 1
DEF f(n) ->
    %% {condition} ->
        n = n - 1
    _retour = n
CALL f(2) -> resultat
"""
    host = HeadlessHost()
    walker = UVIEngine(host, InMemoryVFS())
    walker.run_sequence(src.splitlines())
    with pytest.raises(UVISyntaxError) as vm:
        compile_and_run(src.splitlines(), UVIParser(UVILexer()), UVIBytecodeCompilerV2())
    error, = walker.last_errors
    assert error.kind == "INDENT_SYNTAX"
    assert error.diagnostic == vm.value.diagnostic
    assert error.diagnostic.code == "EXPR_WHILE_CALL_UNSUPPORTED"
    assert (error.diagnostic.line, error.diagnostic.column) == (5, 8)
    assert host.sortie == [] and walker.memoire == {}


def test_while_keeps_calls_in_body():
    src = """@UVI
DEF dec(n) ->
    _retour = n - 1
DEF f(n) ->
    %% n > 0 ->
        CALL dec(n) -> n
    _retour = n
CALL f(2) -> resultat
! resultat
"""
    host, walker, vm = assert_engines_agree(src)
    assert not walker.last_errors and vm.trapped is None
    assert host.sortie == ["0"]


def test_while_keeps_bytecode_table_primitive():
    src = """@UVI
TAB.CREATE t
n = 2
%% n > TAB.LEN t ->
    n = n - 1
! n
"""
    result = compile_and_run(src.splitlines(), UVIParser(UVILexer()), UVIBytecodeCompilerV2())
    assert result.trapped is None and result.output == [0]
