"""One breakpoint check at each indented WHILE header evaluation."""
import pytest

from conftest import U, assert_engines_agree, new_compiler, new_parser


PROGRAM = """@UVI
DEF compte(n) ->
    i = 0
    %% i < n ->
        i = i + 1
    _retour = i
CALL compte(3) -> r
! r
"""


@pytest.mark.parametrize("line, condition, expected_i", [
    (3, "i == 0", 0), (3, "i == 2", 2),
    (3, "i == 3", 3), (4, "i == 2", 2),
])
def test_conditional_pause_in_def_while(line, condition, expected_i):
    host = U.HeadlessHost()
    tw = U.UVIEngine(host, U.InMemoryVFS())
    vm = U.UVIVirtualMachine(vfs=U.InMemoryVFS())
    bytecode = new_compiler().compile_program(
        new_parser().parse_program(PROGRAM.splitlines()))
    for engine, execute in ((tw, lambda: tw.run_sequence(PROGRAM.splitlines())),
                            (vm, lambda: vm.run(bytecode))):
        engine.debugger = U.UVIDebugger()
        engine.debugger.set_breakpoint(line, condition)
        with pytest.raises(U.UVIDebugPause) as caught:
            execute()
        pause = caught.value.pause_result
        assert pause.line == line and pause.variables["i"] == expected_i
        assert [f.nom for f in pause.call_stack] == ["compte"]


def test_no_debugger_keeps_the_same_result():
    host, evaluator, vm = assert_engines_agree(PROGRAM)
    assert host.sortie == ["3"]
    assert evaluator.memoire == vm.variables == {"r": 3}
