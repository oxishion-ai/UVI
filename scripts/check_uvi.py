"""Portable quality gate for a UVI checkout (no GUI or model required)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
KNOWN_XFAILS = frozenset()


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


def regenerate_shion_data() -> int:
    """Régénère le jeu synthétique Track B et vérifie son empreinte publiée.

    Étape CI demandée par la revue Ylan PR #5 : sans elle, le JSONL
    généré (non commité) est absent en CI et le test manifeste/JSONL est
    ignoré. Régénération dans un dossier temporaire avec les empreintes
    publiques d'évaluation commitées (aucun checkout PR #3 requis),
    comparaison du SHA-256 à l'empreinte publiée, puis installation du
    JSONL régénéré (ignoré par git) pour que la suite le vérifie.
    Absent de ce checkout : étape sautée.
    """
    data_dir = ROOT / "shion_data" / "data"
    manifest_path = data_dir / "train_v7_manifest.json"
    if not (ROOT / "shion_data" / "synthetic.py").is_file() \
            or not manifest_path.is_file():
        return 0
    published = json.loads(manifest_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="uvi-shion-data-") as tmp:
        status = run(["-m", "shion_data.synthetic", "--out-dir", tmp])
        if status:
            return status
        regenerated = Path(tmp) / "data" / "train_v7.jsonl"
        digest = hashlib.sha256(regenerated.read_bytes()).hexdigest()
        if digest != published.get("file_sha256"):
            print("Empreinte du jeu synthétique régénéré différente de "
                  f"l'empreinte publiée : {digest} != "
                  f"{published.get('file_sha256')}", file=sys.stderr)
            return 1
        print(f"Jeu synthétique régénéré conforme à l'empreinte publiée "
              f"({digest}).", flush=True)
        (data_dir / "train_v7.jsonl").write_bytes(regenerated.read_bytes())
    return 0


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", metavar="N", type=int,
                     help="Mesure indicative avec N répétitions par scénario (minimum 3).")
    args = cli.parse_args(argv)
    if args.benchmark is not None and args.benchmark < 3:
        cli.error("--benchmark doit être au moins égal à 3")
    status = regenerate_shion_data()
    if status:
        return status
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
