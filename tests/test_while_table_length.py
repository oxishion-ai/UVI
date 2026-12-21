"""Embedded TAB.LEN in indented WHILE conditions uses a lazy table lookup."""
import pytest

from conftest import assert_engines_agree
from uvi_engine import HeadlessHost, InMemoryVFS, UVIEngine


@pytest.mark.parametrize(("condition", "start", "end"), [
    ("n < TAB.LEN t", 0, 3),
    ("n < 10 AND n < TAB.LEN t", 0, 3),
    ("n < (TAB.LEN t)", 0, 3),
    ("TAB.LEN t > 0 AND n < 3", 0, 3),
])
@pytest.mark.parametrize("nested", [False, True])
def test_embedded_length_matches_both_engines(condition, start, end, nested):
    src = "@UVI\nTAB.CREATE t\nTAB.PUSH t -> 1\nTAB.PUSH t -> 2\nTAB.PUSH t -> 3\n"
    body = f"%% {condition} ->\n    n = n + 1\n"
    if nested:
        src += ("DEF f(n) ->\n" + "".join("    " + line for line in body.splitlines(True))
                + f"    _retour = n\nCALL f({start}) -> n\n")
    else:
        src += f"n = {start}\n" + body
    src += "! n\n"
    host, walker, vm = assert_engines_agree(src)
    assert host.sortie == [str(end)]
    assert walker.memoire == vm.variables and not walker.last_errors and vm.trapped is None


@pytest.mark.parametrize("setup", ["", "t = 42\n"])
def test_embedded_length_reports_non_table_as_vm(setup):
    src = "@UVI\n" + setup + "n = 0\n%% n < TAB.LEN t ->\n    n = n + 1\n! n\n"
    _, walker, vm = assert_engines_agree(src)
    assert [error.kind for error in walker.last_errors] == [vm.trapped] == ["NOT_A_ARRAY"]
    assert walker.memoire == vm.variables


def test_false_and_does_not_read_non_table_operand():
    src = "@UVI\nn = 0\n%% n > 0 AND n < TAB.LEN absent ->\n    n = n + 1\n! n\n"
    host, walker, vm = assert_engines_agree(src)
    assert host.sortie == ["0"] and not walker.last_errors and vm.trapped is None


def test_lookup_uses_length_after_body_mutates_the_table():
    src = """@UVI
TAB.CREATE t
TAB.PUSH t -> 7
TAB.PUSH t -> 8
n = 0
%% n < TAB.LEN t ->
    TAB.POP t -> x
    n = n + 1
! n
"""
    host, walker, vm = assert_engines_agree(src)
    assert host.sortie == ["1"] and walker.memoire == vm.variables


def test_text_and_legacy_do_not_enter_new_tree_walker_path():
    for src, output, errors in [
        ('@UVI\n%% "TAB.LEN absent" != "TAB.LEN absent" ->\n    ! 1\n! 2', ["2"], []),
        ("@UVI\n@SYNTAX LEGACY\nn = 0\n%% n < TAB.LEN t -> n = 1", [], ["EXPR_EVAL_FAILED"]),
    ]:
        host = HeadlessHost()
        walker = UVIEngine(host, InMemoryVFS())
        walker.run_sequence(src.splitlines())
        assert host.sortie == output
        assert [error.kind for error in walker.last_errors] == errors
