"""Model-free preparation of a narrowly scoped UVI decoding constraint.

This module only builds a JSON-serializable preview. It does not import the
diagnostic runner, read lots, call a backend, launch a process or repair text.
Any real transport integration requires a separate reviewed candidate and GO.
"""
from pathlib import Path
import hashlib

GRAMMAR_PATH = Path(__file__).with_name("grammars") / "def_while_indented.gbnf"


def prepare_constraint():
    """Return exact grammar plus its identity, not a launchable request."""
    data = GRAMMAR_PATH.read_bytes()
    grammar = data.decode("utf-8", errors="strict")
    return {
        "mode": "preparation_only",
        "generation_authorized": False,
        "grammar_sha256": hashlib.sha256(data).hexdigest(),
        "candidate_fields": {"grammar": grammar},
        "scope": "single_def_single_while_indented_numeric_subset",
    }
