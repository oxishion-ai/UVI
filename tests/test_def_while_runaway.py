"""Instruction-limit parity for the indented DEF/WHILE arithmetic subset."""
import pytest

from conftest import U, new_compiler, new_parser


NESTED = """@UVI
avant = 9
! avant
DEF compter(n) ->
    i = 0
    total = 0
    %% i < n ->
        j = 0
        %% j < n ->
            total = total + 1
            j = j + 1
        i = i + 1
    _retour = total
CALL compter(NNN) -> r
! r
"""
REPEATED = """@UVI
i = 0
total = 0
DEF compter(n) ->
    %% n > 0 ->
        n = n - 1
    _retour = 10
%% i < 4 ->
    resultat = CALL compter(3)
    total = total + resultat
    ! total
    i = i + 1
"""
BRANCH_AND_STOP = """@UVI
r = 8
DEF compter(n) ->
    %% n > 0 ->
        ~ n == 1 ->
            ! n
            @STOP
        || ->
            n = n - 1
    _retour = n
CALL compter(3) -> r
! r
"""


def paired(src, budget):
    lines = src.splitlines()
    host = U.HeadlessHost()
    tw = U.UVIEngine(host, U.InMemoryVFS(), max_steps=budget)
    tw.run_sequence(lines)
    vm = U.compile_and_run(lines, new_parser(), new_compiler(),
                           vfs=U.InMemoryVFS(), max_steps=budget)
    assert [err.kind for err in tw.last_errors] == (
        [vm.trapped] if vm.trapped else []), budget
    assert host.sortie == [str(x) for x in vm.output], budget
    assert tw.memoire == vm.variables, budget
    return vm


@pytest.mark.parametrize("src", [NESTED.replace("NNN", "2"), REPEATED, BRANCH_AND_STOP])
def test_every_cutoff_preserves_outputs_and_final_variables(src):
    vm = paired(src, U.DEFAULT_MAX_STEPS)
    assert vm.trapped is None
    for budget in range(1, vm.steps):
        assert paired(src, budget).trapped == "RUNAWAY"
    assert paired(src, vm.steps).trapped is None


def test_default_nested_while_hits_same_instruction_limit():
    result = paired(NESTED.replace("NNN", "300"), U.DEFAULT_MAX_STEPS)
    assert result.trapped == "RUNAWAY"
    assert result.output == [9]
    assert result.variables == {"avant": 9}


def test_tree_walker_meter_never_raises_the_default_limit():
    with pytest.raises(ValueError):
        U.UVIEngine(U.HeadlessHost(), U.InMemoryVFS(), max_steps=U.DEFAULT_MAX_STEPS + 1)


def test_explicit_meter_refuses_unsupported_short_circuit_before_execution():
    source = NESTED.replace("i < n", "i < n AND True").replace("NNN", "2")
    host = U.HeadlessHost()
    tw = U.UVIEngine(host, U.InMemoryVFS(), max_steps=200)
    tw.run_sequence(source.splitlines())
    assert [err.kind for err in tw.last_errors] == ["INSTRUCTION_BUDGET_UNAVAILABLE"]
    assert host.sortie == [] and tw.memoire == {}
