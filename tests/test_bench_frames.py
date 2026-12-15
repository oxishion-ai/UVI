"""Check the experimental representations without replacing the production frame."""

import pytest

import uvi_engine as U
from benchmarks import bench_frames as B


def test_dense_counters_keep_missing_values_and_sparse_fallback():
    slots = B.DenseCounters()
    assert slots.get(3, 0) == 0
    slots[3] = None
    slots[1] = 0
    slots[64] = "sparse"
    slots[1000] = 7
    assert slots.get(3, "missing") is None
    assert slots.get(1, "missing") == 0
    assert slots.get(2, "missing") == "missing"
    assert slots.get(64, 0) == "sparse"
    assert slots.get(1000, 0) == 7
    assert len(slots._dense) == 4


@pytest.mark.parametrize("case", list(B.SCENARIOS))
def test_frame_candidates_match_steps_output_and_final_state(case):
    source, expected = B.SCENARIOS[case]
    bytecode = B.compile_workload(source)
    stock = U.Frame
    reference = B.execute(bytecode, expected, frame_type=stock)
    for variant in B.VARIANTS.values():
        result = B.execute(bytecode, expected, frame_type=variant)
        assert B.outcome(result) == B.outcome(reference)
        assert U.Frame is stock


def test_debug_breakpoint_reads_named_variables_and_recursive_stack():
    source, expected = B.SCENARIOS["recursion"]
    line = next(i for i, text in enumerate(source.splitlines()[2:], 1) if text.strip() == "x = x + n")
    bytecode = B.compile_workload(source)
    stock = U.Frame
    pauses = []
    for frame_type in B.VARIANTS.values():
        debugger = U.UVIDebugger()
        debugger.set_breakpoint(line, "n + base == 22")
        with pytest.raises(U.UVIDebugPause) as caught:
            B.execute(bytecode, expected, frame_type=frame_type, debug=debugger)
        pauses.append(caught.value.pause_result)
        assert U.Frame is stock
    assert pauses[0] == pauses[1] == pauses[2]
    frame = pauses[0]
    assert frame.line == line and frame.variables["n"] == 20 and frame.variables["i"] == 0
    assert [(entry.nom, entry.parametres["n"]) for entry in frame.call_stack] == [
        ("descend", 22), ("descend", 21), ("descend", 20),
    ]


def test_named_zero_and_uninitialized_local_still_observe_scope():
    program = """@UVI
@SYNTAX INDENT
total = 17
DEF lire(n) ->
    ~ n > 0 ->
        total = 0
    _retour = total
CALL lire(1) -> local
CALL lire(0) -> lu_global
! local + lu_global
"""
    bytecode = B.compile_workload(program)
    for frame_type in B.VARIANTS.values():
        result = B.execute(bytecode, "17", frame_type=frame_type)
        assert result.variables == {"total": 17, "local": 0, "lu_global": 17}


def test_frame_override_is_restored_on_runtime_trap_even_if_expected_output_is_wrong():
    stock = U.Frame
    program = B.compile_workload("! 1 / 0")
    with pytest.raises(RuntimeError, match="DIVISION_BY_ZERO"):
        B.execute(program, "0", frame_type=B.DenseFrame)
    assert U.Frame is stock
