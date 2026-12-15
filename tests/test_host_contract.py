import os
from pathlib import Path
import subprocess
import sys


def test_engine_import_and_both_runtimes_do_not_request_gui():
    repo = Path(__file__).resolve().parents[1]
    code = '''
import importlib.abc
import sys

class NoGui(importlib.abc.MetaPathFinder):
    attempts = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"tkinter", "kivy"}:
            self.attempts.append(name)
            raise ImportError("GUI interdite pour ce test")

guard = NoGui()
sys.meta_path.insert(0, guard)
import uvi_engine as U
lines = ["@UVI", "@SYNTAX INDENT", "~ 1 ->", '    ! "ok"']
host = U.HeadlessHost()
U.UVIEngine(host, U.InMemoryVFS()).run_sequence(lines)
vm = U.compile_and_run(lines, U.UVIParser(U.UVILexer()), U.UVIBytecodeCompilerV2())
assert host.sortie == vm.output == ["ok"], (host.journal, vm)
assert not guard.attempts, guard.attempts
'''
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=repo, env=env,
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_desktop_vm_entrypoint_shows_real_indentation_position():
    from types import SimpleNamespace
    import uvi_core

    logs = []
    preview = SimpleNamespace(
        editor=SimpleNamespace(get=lambda *_: "@UVI\n@SYNTAX INDENT\n~ 1 ->"),
        engine=SimpleNamespace(
            is_running=False, parser=uvi_core.UVIParser(uvi_core.UVILexer())
        ),
        show_terminal=lambda: None,
        log=lambda message, kind: logs.append((message, kind)),
    )
    uvi_core.UVIIDE.run_script_vm(preview)
    assert len(logs) == 1
    assert logs[0][1] == "err"
    assert "<script>:3:5" in logs[0][0]
