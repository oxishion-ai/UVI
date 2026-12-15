"""Parity of the common resource profile and independent engine budgets."""
from dataclasses import FrozenInstanceError

import pytest

from conftest import U, run_tw, run_vm, vm_output_as_str


def both(source, limits=None):
    if limits is None:
        # Exercise the actual defaults of both public entry points.
        host, walker = run_tw(source)
        vm = run_vm(source)
    else:
        host = U.HeadlessHost()
        walker = U.UVIEngine(host, U.InMemoryVFS(), limits=limits)
        walker.run_sequence(source.splitlines())
        vm = run_vm(source, limits=limits)
    errors = [err.kind for err in walker.last_errors]
    assert host.sortie == vm_output_as_str(vm)
    assert errors == ([vm.trapped] if vm.trapped else [])
    return host, walker, vm


def test_defaults_and_legacy_profile():
    limits = U.DEFAULT_RESOURCE_LIMITS
    engine = U.UVIEngine(U.HeadlessHost(), U.InMemoryVFS())
    vm = U.UVIVirtualMachine()
    assert engine.limits is vm.limits is limits
    assert (vm.max_array_size, vm.max_string_length, vm.max_call_depth) == (1_000, 10_000, 50)
    assert (U.MAX_ARRAY_SIZE, U.MAX_STRING_LENGTH, U.MAX_CALL_DEPTH) == (
        U.DEFAULT_MAX_ARRAY_SIZE, U.DEFAULT_MAX_STRING_LENGTH, U.DEFAULT_MAX_CALL_DEPTH)
    assert (U.MAX_LOOP_ITERATIONS, U.DEFAULT_MAX_LOOP_ITERATIONS) == (10_000, 10_000)
    assert (U.MAX_MEMORY_BYTES, U.MAX_FUNCTION_CALLS, U.DEFAULT_MAX_STEPS) == (500_000, 5_000, 2_000_000)
    with pytest.raises(FrozenInstanceError):
        limits.max_array_size = 1
    old = U.UVIVirtualMachine(limits=U.LEGACY_VM_LIMITS, max_call_depth=75)
    assert (old.max_array_size, old.max_string_length, old.max_call_depth) == (10_000, 1_000_000, 75)
    assert limits.max_call_depth == 50


@pytest.mark.parametrize("bad", [True, -1, 1.5, "12"])
def test_profile_rejects_non_integer_or_negative_limits(bad):
    with pytest.raises(ValueError, match="max_array_size"):
        U.UVIResourceLimits(max_array_size=bad)
    with pytest.raises(ValueError, match="max_call_depth"):
        U.UVIVirtualMachine(max_call_depth=bad)


def test_while_iteration_count_before_trap_matches_between_engines():
    _, walker, vm = both('n = 0\n%% 1 -> n = n + 1')
    assert vm.trapped == "INFINITE_LOOP"
    assert walker.memoire["n"] == vm.variables["n"] == U.MAX_LOOP_ITERATIONS


def test_for_loop_silent_clamp_identical_between_engines():
    _, _, vm = both('n = 0\n% 15000 -> n = n + 1\n! n')
    assert vm.trapped is None and vm.output == [U.MAX_LOOP_ITERATIONS]


@pytest.mark.parametrize("count", [999, 1000, 1001, 1200])
def test_default_array_push_boundary(count):
    _, walker, vm = both(f'TAB t\n% {count} -> TAB.PUSH t -> 1\nTAB.LEN t -> n\n! n')
    assert len(walker.memoire["t"]) == len(vm.variables["t"]) == min(count, 1000)
    assert (vm.trapped, vm.output) == (("ARRAY_FULL", []) if count > 1000 else (None, [count]))


@pytest.mark.parametrize("make", [
    lambda size: "TAB t = " + ", ".join(["1"] * size),
    lambda size: 'STR.SPLIT "' + ",".join(["x"] * size) + '" -> "," -> t',
    lambda size: 'STR.SPLIT "' + "x" * size + '" -> "" -> t',
])
@pytest.mark.parametrize("size", [3, 4])
def test_custom_array_limits_for_initializers_and_split(make, size):
    limits = U.UVIResourceLimits(max_array_size=3)
    _, walker, vm = both(make(size) + '\nTAB.LEN t -> n\n! n', limits)
    if size == 3:
        assert vm.trapped is None and vm.output == [3]
        assert walker.memoire["t"] == vm.variables["t"]
    else:
        assert vm.trapped == "ARRAY_FULL" and vm.output == []
        assert "t" not in walker.memoire and "t" not in vm.variables


@pytest.mark.parametrize("characters", [9_999, 10_000, 10_001, 12_000])
def test_default_string_boundary_in_values_and_direct_expressions(characters):
    text = "é" * characters
    _, walker, vm = both(f's = "{text}"\nSTR.LEN "{text}" -> n\n! n\n! s\n! "{text}"')
    expected = text[:10_000]
    assert vm.trapped is None
    assert vm.output == [len(expected), expected, expected]
    assert walker.memoire["s"] == vm.variables["s"] == expected


def test_custom_string_limit_is_applied_before_a_following_expression():
    limits = U.UVIResourceLimits(max_string_length=4)
    _, _, vm = both('STR.LEN "ab" + "cdef" -> n\n! n\n! "éé{x}xy"\n! "éé" + "def"', limits)
    assert vm.trapped is None and vm.output == [4, "ééxy", "ééde"]


def test_legacy_long_vm_values_available_via_explicit_profile():
    source = ('TAB t\n% 1200 -> TAB.PUSH t -> 1\nTAB.LEN t -> n\n! n\n'
              's = ""\n% 300 -> s = s + "0123456789012345678901234567890123456789"\nSTR.LEN s -> n\n! n')
    result = run_vm(source, limits=U.LEGACY_VM_LIMITS)
    assert result.trapped is None and result.output == [1_200, 12_000]


def routines(count):
    return (f'n = {count}\n'
            '*count_down -> n = n - 1 | ~ n <= 0 -> !"done" || *count_down\n'
            '*count_down')


@pytest.mark.parametrize("depth", [49, 50, 51, 60])
def test_default_routine_call_depth_boundary(depth):
    _, walker, vm = both(routines(depth))
    assert walker.memoire["n"] == vm.variables["n"] == max(0, depth - 50)
    assert (vm.trapped, vm.output) == (("MAX_RECURSION", []) if depth > 50 else (None, ["done"]))


@pytest.mark.parametrize("cap", [0, 1, 2, 3])
def test_custom_depth_counts_functions_and_routines_together(cap):
    script = """@UVI
@SYNTAX INDENT
DEF leaf() ->
    ! "done"
*branch ->
    CALL leaf()
*branch
"""
    _, walker, vm = both(script, U.UVIResourceLimits(max_call_depth=cap))
    assert walker.call_depth == 0
    assert (vm.trapped, vm.output) == (("MAX_RECURSION", []) if cap < 2 else (None, ["done"]))


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_module_call_inherits_profile_and_counts_caller_frames(cap, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.uvi").write_text("""@UVI
@SYNTAX INDENT
DEF leaf() ->
    ! "done"
EXPORT leaf
""", encoding="utf-8")
    outputs = []
    script = '''@UVI
@SYNTAX INDENT
MODULE "test.uvi" -> m
DEF parent() ->
    CALL m::leaf()
CALL parent()
'''
    limits = U.UVIResourceLimits(max_call_depth=cap)
    host = U.HeadlessHost()
    walker = U.UVIEngine(host, U.InMemoryVFS(), limits=limits)
    walker.run_sequence(script.splitlines())
    vm = run_vm(script, limits=limits, print_fn=outputs.append)
    assert vm.trapped == ("MAX_RECURSION" if cap == 1 else None)
    assert [err.kind for err in walker.last_errors] == ([vm.trapped] if vm.trapped else [])
    assert host.sortie == outputs == ([] if cap == 1 else ["done"])


def test_tree_walker_memory_overflow_graceful():
    lines = [f'v{i} = "{"a" * 9000}"' for i in range(80)]
    _, walker = run_tw("\n".join(lines))
    assert walker.error_flag and walker.last_errors[-1].kind == "MEMORY_OVERFLOW"


def test_vm_runaway_with_small_max_steps():
    vm = run_vm('%% 1 -> x = 1', max_steps=1000)
    assert vm.trapped == "RUNAWAY" and vm.steps > 1000


def test_vm_runaway_does_not_trigger_within_budget_for_normal_script():
    vm = run_vm('% 100 -> ! "x"')
    assert vm.trapped is None and vm.steps < U.DEFAULT_MAX_STEPS


def test_unbounded_recursion_traps_cleanly_both_engines():
    _, _, vm = both('*rec -> *rec\n*rec')
    assert vm.trapped == "MAX_RECURSION"
