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


def test_default_budget_stays_active_outside_exact_subset(monkeypatch):
    # Lower the default for this unit test, not the VM's production ceiling.
    import uvi_engine
    monkeypatch.setattr(uvi_engine, "DEFAULT_MAX_STEPS", 40)
    source = REPEATED.replace("n > 0", "n > 0 OR False").replace("i < 4", "i < 100")
    host = U.HeadlessHost()
    tw = U.UVIEngine(host, U.InMemoryVFS())
    tw.run_sequence(source.splitlines())
    assert [err.kind for err in tw.last_errors] == ["RUNAWAY"]
    assert tw.memoire["i"] < 100


@pytest.mark.parametrize("source", [
    NESTED.replace("NNN", "(1 / 0) + (2 + 3)"),
    NESTED.replace("NNN", "2").replace("i < n", "i < ((1 / 0) + 2)"),
])
def test_an_earlier_arithmetic_error_wins_at_the_instruction_boundary(source):
    vm = paired(source, U.DEFAULT_MAX_STEPS)
    assert vm.trapped == "DIVISION_BY_ZERO"
    for cutoff in range(1, vm.steps):
        assert paired(source, cutoff).trapped == "RUNAWAY"
    assert paired(source, vm.steps).trapped == "DIVISION_BY_ZERO"


def test_default_nested_while_with_and_hits_same_instruction_limit():
    source = NESTED.replace("i < n", "i < n AND True").replace("NNN", "300")
    result = paired(source, U.DEFAULT_MAX_STEPS)
    assert result.trapped == "RUNAWAY"
    assert result.output == [9] and result.variables == {"avant": 9}


@pytest.mark.parametrize("condition", [
    "i < n AND True",
    "i < n AND i < 1",
    "(i < n AND True) AND 1 / (n - i) > 0",
])
def test_exact_budget_charges_only_the_executed_and_path(condition):
    source = NESTED.replace("i < n", condition).replace("NNN", "2")
    vm = paired(source, U.DEFAULT_MAX_STEPS)
    assert vm.trapped is None  # The final false left operand skips 1 / 0.
    for cutoff in range(1, vm.steps):
        assert paired(source, cutoff).trapped == "RUNAWAY"
    assert paired(source, vm.steps).trapped is None
