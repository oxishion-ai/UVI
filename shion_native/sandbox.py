"""Run an allowlisted program in a fresh, resource-bounded evaluation subprocess."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def run_isolated(source):
    """No effect on the editor's VM/VFS/ports. Refuse on unsupported platforms."""
    if sys.platform != "linux" or getattr(sys, "frozen", False):
        raise ValueError("Vérification VM isolée indisponible sur cette plateforme.")
    if not isinstance(source, str) or len(source) > 2500:
        raise ValueError("Programme hors du budget d'évaluation.")
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                              input=source, encoding="utf-8", capture_output=True,
                              env={"LC_ALL": "C.UTF-8"}, timeout=2, check=False)
        if proc.returncode or len(proc.stdout) > 32_000:
            raise ValueError("Programme refusé par le vérificateur VM isolé.")
        payload = json.loads(proc.stdout)
        if payload is None:
            raise ValueError("Programme hors du sous-ensemble VM vérifiable.")
        return SimpleNamespace(**payload)
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Vérification VM isolée interrompue.") from exc


def _worker():
    import resource

    # Process-level guard independent of the VM's own step/call/size limits.
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024**2, 128 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shion_native.data import run_pure

    source = sys.stdin.read(10001)
    try:
        result = run_pure(source)
        data = {"output": [str(v) for v in result.output], "variables": result.variables,
                "trapped": None if result.trapped is None else str(result.trapped),
                "trap_message": result.trap_message, "steps": result.steps}
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(payload.encode("utf-8")) > 31_000:
            return 1
        print(payload)
    except Exception:  # Fail closed across the untrusted candidate boundary.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker())
