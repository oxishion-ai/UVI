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


def _vm_run(text, **kwargs):
    import uvi_engine as U

    return U.compile_and_run(text.splitlines(), U.UVIParser(U.UVILexer()),
                             U.UVIBytecodeCompilerV2(), **kwargs)


def test_minimal_embedder_with_injected_vfs_and_unicode_io():
    import uvi_engine as U
    from uvi_host import vm_host_callbacks

    class Host:
        def __init__(self):
            self.output = []

        def log(self, text, level="info"):
            if level == "info":
                self.output.append(text)

        def request_input(self, var_name):
            assert var_name == "texte"
            return "Éléphant 🐘"

    text = '@UVI\n?texte\n&save "note.txt" -> texte\n&load "note.txt" -> lu\n! lu'
    for mode in ("interpréteur", "vm"):
        host, vfs = Host(), U.InMemoryVFS()
        if mode == "interpréteur":
            U.UVIEngine(host, vfs).run_sequence(text.splitlines())
        else:
            result = _vm_run(text, vfs=vfs, **vm_host_callbacks(host))
            assert result.trapped is None and result.output == ["Éléphant 🐘"]
        assert host.output == ["Éléphant 🐘"]
        assert vfs.read_file("note.txt") == "Éléphant 🐘"


def test_vm_host_binds_only_available_capabilities_and_never_asks_permission():
    from types import SimpleNamespace
    import uvi_engine as U
    from uvi_host import vm_host_callbacks

    calls = []
    host = U.HeadlessHost()
    host.canvas_draw = None
    host.key_is_down = lambda key: calls.append(key)
    host.confirm_admin_memory = lambda: calls.append("admin") or True
    args = vm_host_callbacks(host)
    assert args["draw_fn"] is args["key_down_fn"] is args["key_pressed_fn"] is None
    assert _vm_run('@UVI\nDRAW.CLEAR', **args).trapped == "DRAW_UNAVAILABLE"
    U.UVIEngine(host, U.InMemoryVFS()).run_sequence(['@UVI', 'DRAW.CLEAR'])
    assert "DRAW_UNAVAILABLE" in host.erreurs[-1]
    result = _vm_run('@UVI\n@SYNTAX INDENT\n@admin ->\n    MEM.ALLOC 1 -> b', **args)
    assert result.trapped == "ADMIN_PERMISSION"
    assert calls == []

    host = SimpleNamespace(log=host.log, request_input=host.request_input,
                           canvas_draw=lambda *args: calls.append(args),
                           key_is_down=lambda key: True, key_was_pressed=lambda key: False)
    result = _vm_run('@UVI\nDRAW.CLEAR\n!"un"', **vm_host_callbacks(host, stream_output=False))
    assert result.trapped is None and result.output == ["un"]
    assert calls == [("clear",)]


def test_host_stop_interrupts_typed_input_without_conversion_in_both_engines():
    from types import SimpleNamespace
    import uvi_engine as U
    from uvi_host import vm_host_callbacks

    signal = SimpleNamespace(stop_requested=False)
    text = '@UVI\n?E.n\n! "ne pas afficher"'
    host = U.HeadlessHost(input_fn=lambda _: setattr(signal, "stop_requested", True) or "")
    result = _vm_run(text, stop_signal=signal, **vm_host_callbacks(host))
    assert (result.trapped, result.output, result.variables) == ("HOST_CANCELLED", [], {})

    def interrupted_input(_):
        engine.stop_requested = True
        return ""

    host = U.HeadlessHost(input_fn=interrupted_input)
    engine = U.UVIEngine(host, U.InMemoryVFS())
    engine.run_sequence(text.splitlines())
    assert host.sortie == host.erreurs == []
    assert "n" not in engine.memoire


def test_vm_stop_before_first_instruction_and_after_module_input(tmp_path):
    from types import SimpleNamespace
    import uvi_engine as U
    from uvi_host import vm_host_callbacks

    signal = SimpleNamespace(stop_requested=False)
    signal.stop_requested = True
    result = _vm_run('@UVI\n! "non"', stop_signal=signal)
    assert (result.trapped, result.steps, result.output) == ("HOST_CANCELLED", 0, [])
    signal.stop_requested = False
    vfs = U.VFSManager(str(tmp_path))
    vfs.write_file("module.uvi", '@UVI\n?E.n\n! "non"')
    host = U.HeadlessHost(input_fn=lambda _: setattr(signal, "stop_requested", True) or "")
    result = _vm_run('@UVI\nMODULE "module.uvi" -> m\n! "non"', vfs=vfs,
                    stop_signal=signal, **vm_host_callbacks(host))
    assert result.trapped == "HOST_CANCELLED"
    assert result.output == host.sortie == []


def test_host_stop_closes_admin_region(monkeypatch):
    from types import SimpleNamespace
    import uvi_engine as U

    active = []
    signal = SimpleNamespace(stop_requested=False)
    real_alloc = U.uvi_memory.AdminMemory.alloc
    real_close = U.uvi_memory.AdminMemory.close

    def track_alloc(region, *args):
        real_alloc(region, *args)
        active.append(region)
        signal.stop_requested = True

    def track_close(region):
        real_close(region)
        if region in active:
            active.remove(region)

    monkeypatch.setattr(U.uvi_memory.AdminMemory, "alloc", track_alloc)
    monkeypatch.setattr(U.uvi_memory.AdminMemory, "close", track_close)
    text = '@UVI\n@SYNTAX INDENT\n@admin ->\n    MEM.ALLOC 1 -> b\n    MEM.WRITE_U8 b -> 0 -> 9\n! "non"'
    result = _vm_run(text, stop_signal=signal, admin_memory_authorized=True)
    assert result.trapped == "HOST_CANCELLED" and result.output == []
    assert not active


def test_desktop_vm_run_uses_host_and_reports_stop_as_non_error(monkeypatch):
    from types import SimpleNamespace
    import uvi_core as U

    no_op = lambda *_: None
    logs, statuses, results = [], [], []
    host = U.HeadlessHost()
    vfs = U.InMemoryVFS()
    engine = U.UVIEngine(host, vfs)
    preview = SimpleNamespace(
        editor=SimpleNamespace(get=lambda *_: '@UVI\n!"avant"\n?E.n\n!"après"'),
        engine=engine, vfs=vfs, show_terminal=no_op, show_canvas=no_op,
        root=SimpleNamespace(after=no_op), _conseil_unique=no_op,
        log=lambda text, level="info": logs.append((level, text)),
        _mode_execution=no_op, cmd_input=SimpleNamespace(config=lambda **_: None),
        _poster_ui=lambda action: action(), _empiler_toast=no_op,
        _set_status=statuses.append, _rafraichir_panneaux=no_op,
    )

    def deliver(result, exc):
        results.append(result)
        U.UVIIDE._on_vm_finished(preview, result, exc)

    preview._on_vm_finished = deliver
    host._input_fn = lambda _: setattr(engine, "stop_requested", True) or ""
    monkeypatch.setattr(U.threading, "Thread", lambda *, target, daemon:
                        SimpleNamespace(start=target))
    # A previous interruption does not carry over to the new run.
    engine.stop_requested = True
    U.UVIIDE.run_script_vm(preview)
    assert results[0].trapped == "HOST_CANCELLED"
    assert [(level, msg) for level, msg in logs if level == "info"] == [("info", "avant")]
    assert not [msg for level, msg in logs if level == "err"]
    assert statuses[-1].startswith("Interrompu")
    assert not engine.is_running
