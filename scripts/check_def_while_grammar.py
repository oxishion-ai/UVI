"""Rejeu factice GBNF avec l'utilitaire amont (sans modèle ni serveur).

Usage: python -m scripts.check_def_while_grammar /path/to/gbnf-validator
The native validator must be built from pinned llama.cpp b13595 as described
in docs/DEF_WHILE_GRAMMAR_PREPARATION.md. No network or generation here.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

from shion_data.def_while_grammar_prep import GRAMMAR_PATH
from shion_data.def_while_grammar_fixtures import VALID, INVALID, LIMITS


def check(validator, grammar, script):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.uvi"
        path.write_bytes(script.encode("utf-8"))
        result = subprocess.run([str(validator), str(grammar), str(path)],
                                capture_output=True, text=True, timeout=10)
        # Upstream test-gbnf-validator returns 0 even for rejected input.
        # Demand the explicit verdict; missing/multiple verdicts fail closed.
        accepted = result.stdout.count("Input string is valid according to the grammar.")
        rejected = result.stdout.count("Input string is invalid according to the grammar.")
        if result.returncode or (accepted, rejected) not in ((1, 0), (0, 1)):
            raise RuntimeError("native_validator_no_unique_verdict")
        return accepted == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validator", type=Path)
    args = parser.parse_args()
    validator = args.validator.resolve(strict=True)
    fixtures = [(w.label, w.script, True) for w in VALID]
    fixtures += [(label, script, False) for label, script in INVALID.items()]
    fixtures += [(label, script, True) for label, script in LIMITS.items()]
    for label, script, expected in fixtures:
        if check(validator, GRAMMAR_PATH, script) is not expected:
            raise SystemExit("Unexpected native grammar verdict: " + label)
    print(f"{len(fixtures)}/{len(fixtures)} native grammar fixtures matched: "
          f"{len(VALID)} accepted syntax witnesses; "
          f"{len(INVALID)} malformed forms rejected; "
          f"{len(LIMITS)} deliberate limitations accepted. No model used.")


if __name__ == "__main__":
    main()
