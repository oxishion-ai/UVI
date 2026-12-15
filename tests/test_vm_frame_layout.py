"""Compatibility of compact runtime frame metadata, not language slots."""

from dataclasses import asdict, fields
import sys
import weakref

import uvi_engine as U


def test_frame_metadata_retains_named_fields_and_weakrefs():
    parent = U.Frame()
    frame = U.Frame({"n": 2}, {3: 4}, parent, 12, "fonction")
    assert [field.name for field in fields(frame)] == [
        "locals", "local_slots", "parent", "return_pc", "func_name",
    ]
    assert frame.parent is parent
    assert weakref.ref(frame)() is frame
    assert asdict(frame)["locals"] == {"n": 2}
    assert (frame.return_pc, frame.func_name) == (12, "fonction")
    frame.return_pc = 15
    assert frame.return_pc == 15
    if sys.version_info >= (3, 10):
        assert not hasattr(frame, "__dict__")


def test_frames_keep_independent_containers():
    outer = U.Frame()
    inner = U.Frame(parent=outer, func_name="f")
    outer.locals["n"] = 42
    outer.local_slots[0] = 4
    inner.locals["n"] = 0
    inner.local_slots[0] = 20
    assert outer.locals == {"n": 42}
    assert outer.local_slots == {0: 4}
    assert inner.locals == {"n": 0}
    assert inner.local_slots == {0: 20}


def test_compact_frame_preserves_module_scope_and_return_value(tmp_path):
    store = U.VFSManager(str(tmp_path))
    store.write_file("compteur.uvi", """@UVI
@SYNTAX INDENT
phase = 3
DEF calcule(n) ->
    resultat = phase
    % n ->
        resultat = resultat + 2
    _retour = resultat
EXPORT calcule
""")
    source = """@UVI
@SYNTAX INDENT
phase = 50
MODULE "compteur.uvi" -> module
CALL module::calcule(4) -> total
! total
! phase
"""
    parser = U.UVIParser(U.UVILexer())
    bytecode = U.UVIBytecodeCompilerV2().compile_program(parser.parse_program(source.splitlines()))
    vm = U.UVIVirtualMachine(vfs=store)
    result = vm.run(bytecode)
    assert result.trapped is None and result.output == [11, 50]
    assert result.variables == {"phase": 50, "total": 11}
    assert len(vm.frame_stack) == 1 and vm.current_frame is vm.global_frame
    child = vm.modules["module"].vm
    assert len(child.frame_stack) == 1 and child.current_frame is child.global_frame
    assert child.global_frame.locals == {"phase": 3}
