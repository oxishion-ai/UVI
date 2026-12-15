"""Contract tests for the opt-in UVI VM buffer capability."""
from copy import deepcopy

import pytest

import uvi_engine as U
import uvi_memory
from conftest import new_compiler, new_parser, run_tw


HEADER = "@UVI\n@SYNTAX INDENT\n"
SAMPLE = """@admin ->
    MEM.ALLOC 4 -> tampon
    MEM.WRITE_U8 tampon -> 0 -> 42
    MEM.READ_U8 tampon -> 0 -> valeur
! valeur
"""


def compile_admin(source):
    return new_compiler().compile_program(new_parser().parse_program((HEADER + source).splitlines()))


def run(source, *, authorized=True, **kwargs):
    return U.UVIVirtualMachine(admin_memory_authorized=authorized, **kwargs).run(compile_admin(source))


def test_roundtrip_zero_initialization_and_separate_handle_namespace():
    program = """tampon = 19
@admin ->
    MEM.ALLOC 4 -> tampon
    MEM.READ_U8 tampon -> 3 -> avant
    MEM.WRITE_U8 tampon -> 3 -> 255
    MEM.READ_U8 tampon -> 3 -> apres
! avant
! apres
! tampon
"""
    result = run(program)
    assert result.trapped is None
    assert result.output == [0, 255, 19]
    assert result.variables == {"tampon": 19, "avant": 0, "apres": 255}


@pytest.mark.parametrize("authorized", [False, None, 1, "oui"])
def test_only_explicit_permission_is_accepted_before_any_effect(authorized):
    result = run('! "avant"\n' + SAMPLE, authorized=authorized)
    assert (result.trapped, result.output, result.steps) == ("ADMIN_PERMISSION", [], 0)


def test_permission_is_consumed_even_on_same_vm_instance():
    vm = U.UVIVirtualMachine(admin_memory_authorized=True)
    program = compile_admin(SAMPLE)
    assert vm.run(program).trapped is None
    assert vm.run(program).trapped == "ADMIN_PERMISSION"


def test_tree_walker_gives_a_positioned_vm_required_error():
    host, engine = run_tw(HEADER + '! "avant"\n' + SAMPLE)
    assert host.sortie == []
    assert not engine.is_running
    error, = engine.last_errors
    assert (error.kind, error.line) == ("ADMIN_VM_REQUIRED", 2)


@pytest.mark.parametrize(("instruction", "code"), [
    ("MEM.ALLOC 0 -> second", "ADMIN_SIZE"),
    ("MEM.ALLOC 0-1 -> second", "ADMIN_SIZE"),
    ("MEM.ALLOC 1.5 -> second", "ADMIN_SIZE"),
    ("MEM.ALLOC True -> second", "ADMIN_SIZE"),
    ("MEM.ALLOC 65536 -> second", "ADMIN_QUOTA"),
    ("MEM.ALLOC 1 -> tampon", "ADMIN_DUPLICATE"),
    ("MEM.READ_U8 tampon -> 2 -> v", "ADMIN_BOUNDS"),
    ("MEM.READ_U8 tampon -> -1 -> v", "ADMIN_BOUNDS"),
    ("MEM.READ_U8 tampon -> 0.0 -> v", "ADMIN_BOUNDS"),
    ("MEM.READ_U8 autre -> 0 -> v", "ADMIN_UNKNOWN_BUFFER"),
    ("MEM.WRITE_U8 tampon -> 0 -> 256", "ADMIN_BYTE"),
    ("MEM.WRITE_U8 tampon -> 0 -> False", "ADMIN_BYTE"),
    ("MEM.WRITE_U8 tampon -> 0 -> -1", "ADMIN_BYTE"),
])
def test_memory_rejects_invalid_sizes_values_and_offsets(instruction, code):
    result = run(f"@admin ->\n    MEM.ALLOC 2 -> tampon\n    {instruction}")
    assert result.trapped == code


@pytest.mark.parametrize(("source", "message"), [
    ("MEM.ALLOC 1 -> tampon", "uniquement"),
    ('@admin ->\n    MEM.ALLOC 1 -> "tampon"', "identifiant"),
    ("@admin ->\n    MEM.READ_U8 t -> 0", "invalides"),
    ("@admin ->\n    MEM.WRITE_U16 t -> 0 -> 1", "invalides"),
    ("@admin ->\n    @admin ->\n        ! 0", "interdit"),
    ("@admin ->\n    DEF f() ->\n        ! 0", "seuls"),
    ("DEF f() ->\n    @admin ->\n        ! 0", "interdit"),
    ("@admin ->\n    CALL f()", "appels"),
    ("@admin ->\n    x = CALL f()", "appels"),
    ('@admin ->\n    &save "x" -> "y"', "affectations"),
])
def test_syntax_limits_region_at_source(source, message):
    with pytest.raises(U.UVISyntaxError, match=message):
        compile_admin(source)


def test_reentry_drops_previous_buffers_but_consumes_cumulative_quota():
    program = """% 2 ->
    @admin ->
        MEM.ALLOC 2 -> tampon
        MEM.READ_U8 tampon -> 0 -> v
        ! v
        MEM.WRITE_U8 tampon -> 0 -> 99
"""
    good = run(program, admin_memory_bytes=4)
    assert (good.output, good.trapped) == ([0, 0], None)
    bounded = run(program, admin_memory_bytes=3)
    assert (bounded.output, bounded.trapped) == ([0], "ADMIN_QUOTA")


def test_regular_control_flow_and_interpolation_are_supported():
    program = """@admin ->
    MEM.ALLOC 2 -> tampon
    n = 0
    %% n < 2 ->
        ~ n == 1 ->
            MEM.WRITE_U8 tampon -> n -> 7
        || ->
            MEM.WRITE_U8 tampon -> n -> 3
        MEM.READ_U8 tampon -> n -> resultat
        ! "Lu : {resultat}"
        n = n + 1
"""
    result = run(program)
    assert (result.output, result.trapped) == (["Lu : 3", "Lu : 7"], None)


def test_all_exit_paths_drop_live_buffers(monkeypatch):
    closes = []
    real_close = uvi_memory.AdminMemory.close

    def close(self):
        closes.append(len(self._buffers or {}))
        real_close(self)
        assert self._buffers is None

    monkeypatch.setattr(uvi_memory.AdminMemory, "close", close)
    for statement, code in [
        ("! 1", None),
        ("@STOP", None),
        ("MEM.READ_U8 t -> 3 -> v", "ADMIN_BOUNDS"),
    ]:
        closes.clear()
        source = f"@admin ->\n    MEM.ALLOC 1 -> t\n    {statement}\n! 8"
        assert run(source).trapped == code
        assert closes[0] == 1

    closes.clear()
    vm = U.UVIVirtualMachine(admin_memory_authorized=True)
    vm.debugger = U.UVIDebugger()
    vm.debugger.set_breakpoint(3)
    program = compile_admin("@admin ->\n    MEM.ALLOC 1 -> t\n    ! 0\n")
    with pytest.raises(U.UVIDebugPause):
        vm.run(program)
    assert closes == [1]

    closes.clear()
    result = run("@admin ->\n    MEM.ALLOC 1 -> t\n    ! 0\n", max_steps=3)
    assert result.trapped == "RUNAWAY"
    assert closes == [1]


def test_admin_extension_retains_its_marker_and_region_with_optimizer():
    ast = new_parser().parse_program((HEADER + "@admin ->\n    @STOP\n").splitlines())
    program = U.UVIBytecodeOptimizer().optimize_program(new_compiler(), ast)
    assert program["requires_admin_memory"] is True
    assert U.UVIVirtualMachine(admin_memory_authorized=True).run(program).trapped is None


def test_vm_rejects_an_incomplete_memory_region_before_execution():
    program = deepcopy(compile_admin(SAMPLE))
    program["instructions"] = [i for i in program["instructions"] if i["opcode"] != "ADMIN_EXIT"]
    result = U.UVIVirtualMachine(admin_memory_authorized=True).run(program)
    assert (result.trapped, result.steps) == ("ADMIN_INVALID_BYTECODE", 0)


def test_vm_does_not_enable_memory_for_unmarked_bytecode():
    program = compile_admin(SAMPLE)
    del program["requires_admin_memory"]
    result = U.UVIVirtualMachine(admin_memory_authorized=True).run(program)
    assert (result.trapped, result.output) == ("ADMIN_INVALID_BYTECODE", [])


def test_permission_is_not_inherited_by_an_imported_module(tmp_path, monkeypatch):
    (tmp_path / "module.uvi").write_text(HEADER + SAMPLE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = run('MODULE "module.uvi" -> m\n' + SAMPLE)
    assert result.trapped is not None
    assert "admin" in result.trap_message.lower()
    assert result.output == []


def test_desktop_permission_denial_does_not_launch_a_worker():
    from types import SimpleNamespace
    import uvi_core

    logs, prompts = [], []
    host = SimpleNamespace(confirm_admin_memory=lambda: prompts.append("asked instance") or False)
    preview = SimpleNamespace(
        editor=SimpleNamespace(get=lambda *_: HEADER + SAMPLE),
        engine=SimpleNamespace(is_running=False, parser=new_parser(), ide=host),
        show_terminal=lambda: None,
        log=lambda message, kind: logs.append((message, kind)),
    )
    uvi_core.UVIIDE.run_script_vm(preview)
    assert prompts == ["asked instance"]
    assert logs[0][1] == "err"
    assert "aucun code exécuté" in logs[0][0]


def test_new_region_cannot_see_previous_region_handle():
    result = run("""@admin ->
    MEM.ALLOC 1 -> t
    MEM.WRITE_U8 t -> 0 -> 9
@admin ->
    MEM.READ_U8 t -> 0 -> v
""")
    assert result.trapped == "ADMIN_UNKNOWN_BUFFER"
    assert not result.variables


def test_bytecode_export_preserves_required_permission_marker():
    from types import SimpleNamespace
    import json

    vfs = U.InMemoryVFS()
    agent = SimpleNamespace(
        ide=SimpleNamespace(editor=SimpleNamespace(get=lambda *_: HEADER + SAMPLE),
                            update_vfs_list=lambda: None),
        vfs=vfs, engine=SimpleNamespace(parser=new_parser()),
        speak_and_log=lambda *_: None,
    )
    U.IAAgent.export_bytecode(agent)
    program = json.loads(vfs.read_file("bytecode_export.json"))
    assert program["requires_admin_memory"] is True
    assert U.UVIVirtualMachine().run(program).trapped == "ADMIN_PERMISSION"
    assert U.UVIVirtualMachine(admin_memory_authorized=True).run(program).output == [42]


def test_documented_admin_example():
    from pathlib import Path
    example = Path(__file__).resolve().parents[1] / "docs" / "examples" / "admin-memory.uvi"
    ast = new_parser().parse_program(example.read_text(encoding="utf-8").splitlines())
    program = new_compiler().compile_program(ast)
    result = U.UVIVirtualMachine(admin_memory_authorized=True).run(program)
    assert (result.output, result.trapped) == (["Avant : 0", "Après : 42"], None)
