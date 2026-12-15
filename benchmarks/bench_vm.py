"""Measure UVI VM execution separately from compilation and memory tracing.

Run: python benchmarks/bench_vm.py --baseline /path/to/clean/UVI --runs 21
The baseline must use the same bytecode format. Compare on an idle machine.
"""
import argparse
import importlib.util
import platform
from pathlib import Path
import statistics
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import uvi_engine

WORKLOADS = {
    "arithmetic": ("x = 0\n% 8000 -> x = x + 3\n! x", "24000"),
    "calls": (
        "DEF inc(x) -> _retour = x + 1\n"
        "n = 0\n% 3000 -> CALL inc(n) -> n\n! n", "3000",
    ),
    "arrays": (
        "TAB t\nn = 0\n% 4000 -> TAB.PUSH t -> n | n = n + 1\n"
        "TAB.GET t -> 3999 -> last\n! last", "3999",
    ),
}


ADMIN_WORKLOAD = """@UVI
@SYNTAX INDENT
@admin ->
    MEM.ALLOC 256 -> tampon
    % 2000 ->
        MEM.WRITE_U8 tampon -> 255 -> 42
        MEM.READ_U8 tampon -> 255 -> valeur
! valeur
"""


def load_baseline(path):
    path = path / "uvi_engine.py" if path.is_dir() else path
    name = "_uvi_benchmark_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load baseline module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compile_workload(source):
    parser = uvi_engine.UVIParser(uvi_engine.UVILexer())
    return uvi_engine.UVIBytecodeCompilerV2().compile_program(parser.parse_program(source.splitlines()))


def run_vm(module, bytecode, expected, *, debug):
    if bytecode.get("requires_admin_memory") is True:
        vm = module.UVIVirtualMachine(admin_memory_authorized=True)
    else:
        # Le scénario historique remplit un tableau de 4 000 éléments.
        # Fixer le budget des deux côtés pour comparer la VM, pas les profils.
        vm = module.UVIVirtualMachine(max_array_size=4_000)
    if debug:
        vm.debugger = module.UVIDebugger()
    result = vm.run(bytecode)
    if result.trapped is not None or [str(x) for x in result.output] != [expected]:
        raise RuntimeError(f"Unexpected result: {result.trapped=} {result.output=}")
    return result


def timings(modules, bytecode, expected, *, runs, debug):
    samples = {name: [] for name, _ in modules}
    for _, module in modules:
        for _ in range(3):
            run_vm(module, bytecode, expected, debug=debug)
    results = {}
    for trial in range(runs):
        order = modules if trial % 2 == 0 else modules[::-1]
        for name, module in order:
            start = time.perf_counter_ns()
            result = run_vm(module, bytecode, expected, debug=debug)
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
            results[name] = (result.steps, result.variables)
    if len(results) > 1 and results["baseline"] != results["candidate"]:
        raise RuntimeError("The runtimes disagree on steps or program state")
    return samples, results["candidate"][0]


def peak_memory(module, bytecode, expected, *, debug):
    # Allocation tracing is deliberately outside the timing measurements.
    tracemalloc.start()
    try:
        run_vm(module, bytecode, expected, debug=debug)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--include-admin", action="store_true",
                        help="Also measure the bounded memory workload (candidate only).")
    options = parser.parse_args()
    if options.runs < 3:
        parser.error("--runs must be at least 3")
    modules = [("candidate", uvi_engine)]
    if options.baseline is not None:
        modules.insert(0, ("baseline", load_baseline(options.baseline)))
    print(f"{platform.python_implementation()} {platform.python_version()}, {platform.machine()}, "
          f"{options.runs} runs per variant, 3 warm-ups")
    workloads = dict(WORKLOADS)
    if options.include_admin:
        workloads["admin"] = (ADMIN_WORKLOAD, "42")
    for case, (source, expected) in workloads.items():
        compiled = compile_workload(source)
        active_modules = modules[-1:] if case == "admin" else modules
        for debug in (False, True):
            samples, steps = timings(active_modules, compiled, expected, runs=options.runs, debug=debug)
            print(f"{case:10} debug={str(debug):5} {steps:7} steps", end="")
            for name, module in active_modules:
                values = samples[name]
                peak = peak_memory(module, compiled, expected, debug=debug)
                print(f" | {name} {statistics.median(values):.3f} ms "
                      f"[{min(values):.3f}–{max(values):.3f}], {peak} B peak", end="")
            if len(active_modules) == 2:
                paired = [
                    100 * (baseline - candidate) / baseline
                    for baseline, candidate in zip(samples["baseline"], samples["candidate"])
                ]
                print(f" | median paired saving {statistics.median(paired):+.2f}%", end="")
            print()


if __name__ == "__main__":
    main()
