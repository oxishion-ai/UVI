"""Sonde de contrat UVI : interpréteur et VM, sans corpus ni modèle."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def _engine():
    import uvi_engine
    return uvi_engine


def run_tree_walker(code: str) -> Tuple[List[str], List[dict]]:
    engine = _engine()
    host = engine.HeadlessHost()
    moteur = engine.UVIEngine(host, engine.InMemoryVFS())
    moteur.run_sequence((code or "").splitlines())
    diagnostics = [
        {"kind": e.kind, "line": e.line, "column": e.column,
         "message": e.message}
        for e in moteur.last_errors
    ]
    return list(host.sortie), diagnostics


def run_vm(code: str) -> Tuple[List[str], Optional[str], bool]:
    engine = _engine()
    parser = engine.UVIParser(engine.UVILexer())
    try:
        result = engine.compile_and_run(
            (code or "").splitlines(), parser,
            engine.UVIBytecodeCompilerV2(), vfs=engine.InMemoryVFS())
    except Exception as exc:  # compilation impossible = échec
        return [], "%s: %s" % (type(exc).__name__, exc), False
    return ([str(x) for x in result.output], result.trapped,
            result.returned_from_root_call)


def parse_ok(code: str) -> Tuple[bool, str]:
    engine = _engine()
    try:
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            (code or "").splitlines())
    except Exception as exc:
        return False, str(exc)
    for node in nodes or []:
        if type(node).__name__ == "UnknownNode":
            return False, "UnknownNode: %r" % getattr(node, "raw", "")
    return True, ""


def verify_code(code: str, expected_output: List[str]) -> Dict[str, object]:
    """Parse + tree-walker + VM + trace exacte. Aucune tolérance."""
    expected = [str(x) for x in expected_output]
    ok, msg = parse_ok(code)
    if not ok:
        return {"parse": False, "run": False, "vm_agree": False,
                "output_match": False, "error": msg}
    try:
        sortie, diagnostics = run_tree_walker(code)
    except Exception as exc:
        return {"parse": True, "run": False, "vm_agree": False,
                "output_match": False, "error": str(exc)}
    vm_sortie, trapped, returned = run_vm(code)
    return {
        "parse": True,
        "run": not diagnostics,
        "vm_agree": trapped is None and vm_sortie == sortie,
        "output_match": sortie == expected,
        "actual_output": sortie,
        "vm_output": vm_sortie,
        "vm_trapped": trapped,
        "vm_returned_from_root_call": returned,
        "diagnostics": diagnostics,
        "error": "" if not diagnostics else diagnostics[0]["message"],
    }
