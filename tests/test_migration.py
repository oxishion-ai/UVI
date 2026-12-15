"""Paires source historiques / indentées ; pas de réécriture automatique."""
import pytest
from conftest import new_parser, run_tw, run_vm

HEADER = "@UVI\n@SYNTAX INDENT\n"


@pytest.mark.parametrize(("old", "new", "expected"), [
    ('~ 1 -> ! "a" | ! "b" || ! "c"',
     '~ 1 ->\n    ! "a"\n    ! "b"\n|| ->\n    ! "c"', ["a", "b"]),
    ('~ 0 -> ! "a" || ! "b" | ! "c"',
     '~ 0 ->\n    ! "a"\n|| ->\n    ! "b"\n    ! "c"', ["b", "c"]),
    ('% 2 -> ! "tour"', '% 2 ->\n    ! "tour"', ["tour", "tour"]),
    ('x = 0\n%% x < 2 -> x = x + 1 | ! x',
     'x = 0\n%% x < 2 ->\n    x = x + 1\n    ! x', ["1", "2"]),
    ('DEF f(x) -> y = x * 2 | _retour = y\nCALL f(3) -> r\n! r',
     'DEF f(x) ->\n    y = x * 2\n    _retour = y\nCALL f(3) -> r\n! r', ["6"]),
    ('x = 1\n*inc -> x = x + 1 | ! x\n*inc',
     'x = 1\n*inc ->\n    x = x + 1\n    ! x\n*inc', ["2"]),
    ('TAB t = 1, 2\nTAB.GET t -> 0 -> x\n! x',
     'TAB t = 1, 2\nTAB.GET t -> 0 -> x\n! x', ["1"]),
    ('&save "x.txt" -> "a|b"\n&load "x.txt" -> x\n! x',
     '&save "x.txt" -> "a|b"\n&load "x.txt" -> x\n! x', ["a|b"]),
])
def test_migration_preserves_ast_and_behavior(old, new, expected):
    parser = new_parser()

    def strip_positions(value):
        if isinstance(value, list):
            return [strip_positions(x) for x in value]
        if isinstance(value, dict):
            return {k: strip_positions(v) for k, v in value.items() if k != "line"}
        return value

    def ast(source):
        return [strip_positions(parser.ast_to_dict(n))
                for n in parser.parse_program(source.splitlines())]

    indented = HEADER + new
    assert ast(old) == ast(indented)
    for script in (old, indented):
        host, tree = run_tw(script)
        vm = run_vm(script)
        assert not tree.last_errors
        assert vm.trapped is None
        assert host.sortie == [str(x) for x in vm.output] == expected
        assert tree.memoire == vm.variables


def test_documented_example_runs_on_both_engines():
    from pathlib import Path
    example = Path(__file__).resolve().parents[1] / "docs" / "examples" / "indent.uvi"
    source = example.read_text(encoding="utf-8")
    host, tree = run_tw(source)
    vm = run_vm(source)
    assert not tree.last_errors
    assert vm.trapped is None
    assert host.sortie == [str(x) for x in vm.output] == ["2", "4", "terminé : 6"]
