"""Compare experimental frame representations on the same real UVI bytecode.

Run from the checkout: python benchmarks/bench_frames.py --runs 21
The frame override is benchmark-only and is restored even on error.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uvi_engine as U
from benchmarks.bench_vm import WORKLOADS, compile_workload


_STOCK_FRAME = U.Frame
_MISSING = object()
_DENSE_LIMIT = 64
_FRAME_OPS = ("LOAD", "STORE", "LOCAL_LOAD", "LOCAL_STORE", "CALL_FUNC", "RET")


@dataclass(slots=True)
class SlottedFrame:
    """Same two maps; only the Python frame metadata uses fixed attributes."""

    locals: dict = field(default_factory=dict)
    local_slots: dict = field(default_factory=dict)
    parent: object = None
    return_pc: int = 0
    func_name: str = ""


class DenseCounters:
    """List for small compiler indices, lazy sparse fallback for larger IDs."""

    __slots__ = ("_dense", "_sparse")

    def __init__(self):
        self._dense = None
        self._sparse = None

    def get(self, index, default=None):
        if 0 <= index < _DENSE_LIMIT:
            slots = self._dense
            if slots is not None and index < len(slots):
                value = slots[index]
                if value is not _MISSING:
                    return value
            return default
        slots = self._sparse
        return slots.get(index, default) if slots is not None else default

    def __setitem__(self, index, value):
        if 0 <= index < _DENSE_LIMIT:
            slots = self._dense
            if slots is None:
                slots = self._dense = []
            if index >= len(slots):
                slots.extend([_MISSING] * (index + 1 - len(slots)))
            slots[index] = value
        else:
            if self._sparse is None:
                self._sparse = {}
            self._sparse[index] = value


@dataclass(slots=True)
class DenseFrame(SlottedFrame):
    """Same named locals; only the hidden counter map is replaced."""

    local_slots: object = field(default_factory=DenseCounters)


VARIANTS = {"dict": _STOCK_FRAME, "slots": SlottedFrame, "dense": DenseFrame}
SCENARIOS = {
    **WORKLOADS,
    "recursion": ("""@UVI
@SYNTAX INDENT
base = 2
DEF descend(n) ->
    x = base
    i = 0
    % 4 ->
        ~ i == 0 AND n > 0 ->
            CALL descend(n - 1) -> child
            x = x + child
        x = x + n
        i = i + 1
    _retour = x
% 80 ->
    CALL descend(22) -> last
! last
""", "1058"),
}


@contextmanager
def frame_variant(frame_type):
    previous = U.Frame
    U.Frame = frame_type
    try:
        yield
    finally:
        U.Frame = previous


def execute(bytecode, expected, *, frame_type, debug=False, profile=False):
    with frame_variant(frame_type):
        vm = U.UVIVirtualMachine(max_array_size=4000, profile=profile)
        if debug is not False:
            vm.debugger = U.UVIDebugger() if debug is True else debug
        result = vm.run(bytecode)
    if result.trapped is not None or list(map(str, result.output)) != [str(expected)]:
        raise RuntimeError(f"Unexpected result: {result.trapped=} {result.output=}")
    return result


def outcome(result):
    return result.steps, result.output, result.variables


def _check(current, baseline):
    if outcome(current) != outcome(baseline):
        raise RuntimeError("The frame variants disagree on steps, output or final state")


def measure_case(bytecode, expected, *, runs, debug):
    run = partial(execute, bytecode, expected, debug=debug)
    reference = run(frame_type=_STOCK_FRAME)
    for frame_type in VARIANTS.values():
        for _ in range(3):
            _check(run(frame_type=frame_type), reference)

    samples = {name: [] for name in VARIANTS}
    variants = list(VARIANTS.items())
    # Rotate first position; alternate direction to spread warm-up/drift.
    for i in range(runs):
        start = i % len(variants)
        order = variants[start:] + variants[:start]
        if (i // len(variants)) % 2:
            order.reverse()
        for name, frame_type in order:
            begin = perf_counter_ns()
            result = run(frame_type=frame_type)
            samples[name].append((perf_counter_ns() - begin) / 1e6)
            _check(result, reference)

    peaks = {}
    for name, frame_type in variants:
        tracemalloc.start()
        try:
            result = run(frame_type=frame_type)
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        _check(result, reference)
    return samples, peaks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--case", choices=SCENARIOS, action="append",
                        help="Measure only this case; may be repeated.")
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3")
    print(f"{platform.python_implementation()} {platform.python_version()}, {platform.machine()}, "
          f"{args.runs} paired runs, no VM changes", flush=True)
    for case in args.case or SCENARIOS:
        source, expected = SCENARIOS[case]
        bytecode = compile_workload(source)
        reference = execute(bytecode, expected, frame_type=_STOCK_FRAME, profile=True)
        counts = reference.profile_data["opcode_counts"]
        op_counts = " ".join(f"{op}={counts.get(op, 0)}" for op in _FRAME_OPS)
        print(f"{case}: {reference.steps} steps; {op_counts}", flush=True)
        for debug in (False, True):
            samples, peaks = measure_case(bytecode, expected, runs=args.runs, debug=debug)
            print(f"  debug={str(debug):5}", end="")
            for name, times in samples.items():
                saving = median((a - b) / a * 100 for a, b in zip(samples["dict"], times))
                print(f" | {name} {median(times):.3f} ms [{min(times):.3f}–{max(times):.3f}],"
                      f" {peaks[name]} B, vs dict {saving:+.1f}%", end="")
            print(flush=True)


if __name__ == "__main__":
    main()
