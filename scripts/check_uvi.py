"""Portable quality gate for a UVI checkout (no GUI or model required)."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
# These three one-line legacy witnesses are outside the indented DEF + WHILE
# integration scope. The audit rejects missing, new, or duplicated entries.
KNOWN_XFAILS = frozenset({
    "tests.test_def_while_parity::test_debugger_conditional_oneline_while_parity",
    "tests.test_def_while_parity::test_call_in_while_condition_parity",
    "tests.test_def_while_parity::test_guaranteed_pattern_legacy_parity",
})


def audit(report: Path) -> list[str]:
    """Fail closed: a newly skipped test or stale known failure is not green."""
    tree = ET.parse(report)
    cases = list(tree.iter("testcase"))
    if not cases:
        return ["Le rapport ne contient aucun test."]
    observed = Counter()
    problems = []
    for case in cases:
        key = f"{case.get('classname')}::{case.get('name')}"
        skipped = case.find("skipped")
        if skipped is None:
            continue
        if skipped.get("type") == "pytest.xfail":
            observed[key] += 1
        else:
            problems.append(f"Test ignoré non autorisé : {key}")
    for key in sorted(observed.keys() - KNOWN_XFAILS):
        problems.append(f"Nouvel échec attendu non recensé : {key}")
    for key in sorted(KNOWN_XFAILS - observed.keys()):
        problems.append(f"Échec recensé absent : {key} (retirer l’entrée si l’écart est corrigé)")
    for key, count in sorted(observed.items()):
        if count != 1:
            problems.append(f"Échec attendu répété {count} fois : {key}")
    return problems


def run(args: list[str]) -> int:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    print(f"+ python {' '.join(args)}", flush=True)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=False).returncode


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", metavar="N", type=int,
                     help="Mesure indicative avec N répétitions par scénario (minimum 3).")
    args = cli.parse_args(argv)
    if args.benchmark is not None and args.benchmark < 3:
        cli.error("--benchmark doit être au moins égal à 3")
    with tempfile.TemporaryDirectory(prefix="uvi-check-") as tmp:
        report = Path(tmp) / "tests.xml"
        status = run(["-m", "pytest", "-q", "-rx", "-p", "no:cacheprovider",
                      "-o", "xfail_strict=true", "-o", "junit_family=xunit2",
                      f"--junitxml={report}"])
        if status:
            return status
        try:
            problems = audit(report)
        except (OSError, ET.ParseError) as exc:
            problems = [f"Rapport de tests inutilisable : {exc}"]
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
    print(f"Inventaire : {len(KNOWN_XFAILS)} écarts connus, aucun autre test ignoré.", flush=True)
    status = run(["-m", "bootstrap.uvi_bootstrap", "verify"])
    if status or args.benchmark is None:
        return status
    return run(["benchmarks/bench_vm.py", "--runs", str(args.benchmark), "--include-admin"])


if __name__ == "__main__":
    raise SystemExit(main())
