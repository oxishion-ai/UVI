"""Cross-engine state checks for captured returns from DEF + WHILE."""
import pytest

from conftest import U, new_compiler, new_parser


COUNTDOWN = """@UVI
n = 9
{initial}DEF compte(n) ->
    tours = 0
    %% n > 0 ->
        n = n - 1
        tours = tours + 1
    _retour = tours
CALL compte({count}) -> resultat
! resultat
"""
RECURSION = """@UVI
resultat = 987
DEF cumul(n) ->
    _retour = 0
    %% n > 0 ->
        CALL cumul(n - 1) -> dessous
        _retour = 1 + dessous
        n = 0
CALL cumul(5) -> resultat
! resultat
"""


def paired(src, limits=U.DEFAULT_RESOURCE_LIMITS):
    lines = src.splitlines()
    host = U.HeadlessHost()
    interpreter = U.UVIEngine(host, U.InMemoryVFS(), limits=limits)
    interpreter.run_sequence(lines)
    vm = U.compile_and_run(lines, new_parser(), new_compiler(),
                           vfs=U.InMemoryVFS(), limits=limits)
    assert host.sortie == [str(x) for x in vm.output]
    assert [err.kind for err in interpreter.last_errors] == (
        [vm.trapped] if vm.trapped else [])
    assert interpreter.memoire == vm.variables
    return vm


@pytest.mark.parametrize("initial, expected",
                         [("", {"n": 9}),
                          ("resultat = 987\n", {"n": 9, "resultat": 987})])
def test_loop_limit_does_not_commit_failed_return(initial, expected):
    vm = paired(COUNTDOWN.format(initial=initial,
                                 count=U.MAX_LOOP_ITERATIONS + 1))
    assert vm.trapped == "INFINITE_LOOP"
    assert vm.variables == expected


def test_recursion_limit_does_not_leak_partial_return():
    vm = paired(RECURSION, U.UVIResourceLimits(max_call_depth=3))
    assert vm.trapped == "MAX_RECURSION"
    assert vm.variables == {"resultat": 987}


def test_successful_loop_commits_return_at_limit():
    vm = paired(COUNTDOWN.format(initial="resultat = 987\n",
                                 count=U.MAX_LOOP_ITERATIONS))
    assert vm.trapped is None
    assert vm.variables == {"n": 9, "resultat": U.MAX_LOOP_ITERATIONS}
