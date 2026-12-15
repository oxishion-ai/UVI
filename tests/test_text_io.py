"""Portable text ports have the same capabilities and failures in both C0 engines."""
import pytest

import uvi_engine as U
from uvi_host import UVITextPort


def _execute(body, ports=None, *, vfs=None, limits=U.DEFAULT_RESOURCE_LIMITS,
             indent=False, before_vm=None, admin=False):
    if vfs is None:
        vfs = U.InMemoryVFS()
    lines = ["@UVI", *(["@SYNTAX INDENT"] if indent else []), *body.splitlines()]
    host = U.HeadlessHost()
    interpreter = U.UVIEngine(host, vfs, limits=limits, text_ports=ports)
    interpreter.run_sequence(lines)
    if before_vm is not None:
        before_vm()
    vm = U.compile_and_run(lines, U.UVIParser(U.UVILexer()), U.UVIBytecodeCompilerV2(),
                           vfs=vfs, limits=limits, text_ports=ports, admin_memory_authorized=admin)
    return interpreter, host.sortie, vm


@pytest.mark.parametrize("indent", [False, True])
def test_unicode_read_and_write_use_independent_named_ports(indent):
    writes = []
    ports = {"input": UVITextPort(read=lambda: "été 🐘"),
             "export-UVI": UVITextPort(write=writes.append)}
    e, out, vm = _execute('nom = "input"\nIO.READ nom -> v\nIO.WRITE "export-UVI" -> v\n! v',
                          ports, indent=indent)
    assert e.last_errors == [] and vm.trapped is None
    assert out == vm.output == ["été 🐘"]
    assert writes == ["été 🐘", "été 🐘"]


def test_empty_text_is_data_not_eof_and_ports_are_not_vfs():
    vfs = U.InMemoryVFS()
    vfs.write_file("input", "ce fichier ne doit pas être lu")
    writes = []
    ports = {"input": UVITextPort(read=lambda: ""), "output": UVITextPort(write=writes.append)}
    e, _, vm = _execute('IO.READ "input" -> lu\nIO.WRITE "output" -> lu', ports, vfs=vfs)
    assert not e.last_errors and vm.trapped is None
    assert e.memoire["lu"] == vm.variables["lu"] == ""
    assert writes == ["", ""]
    assert not vfs.exists("output")


@pytest.mark.parametrize("body,grants,wanted", [
    ('IO.READ "interdit" -> v', {}, "IO_PERMISSION"),
    ('IO.READ "canal" -> v', {"canal": UVITextPort(write=lambda _: None)}, "IO_PERMISSION"),
    ('IO.WRITE "canal" -> "ok"', {"canal": UVITextPort(read=lambda: "")}, "IO_PERMISSION"),
    ('IO.READ 4 -> v', {}, "IO_INVALID_PORT"),
    ('IO.READ "a b" -> v', {}, "IO_INVALID_PORT"),
    ('IO.READ "" -> v', {}, "IO_INVALID_PORT"),
    ('IO.READ "' + ("a" * 65) + '" -> v', {}, "IO_INVALID_PORT"),
    ('IO.READ "canal" -> v', {"canal": UVITextPort(read=lambda: None)}, "IO_NO_DATA"),
    ('IO.READ "canal" -> v', {"canal": UVITextPort(read=lambda: 42)}, "IO_INVALID_TEXT"),
    ('IO.WRITE "canal" -> 42', {"canal": UVITextPort(write=lambda _: pytest.fail("pas de callback"))},
     "IO_INVALID_TEXT"),
])
def test_stable_error_codes_stop_execution(body, grants, wanted):
    e, out, vm = _execute(body + '\n! "non"', grants)
    assert [err.kind for err in e.last_errors] == [wanted] == [vm.trapped]
    assert out == vm.output == []
    assert "v" not in e.memoire and "v" not in vm.variables


@pytest.mark.parametrize("size,wanted", [(12, None), (13, "IO_LIMIT")])
def test_host_input_at_character_budget(size, wanted):
    ports = {"in": UVITextPort(read=lambda: "🐘" * size)}
    e, _, vm = _execute('IO.READ "in" -> texte', ports,
                        limits=U.UVIResourceLimits(max_string_length=12))
    assert vm.trapped == wanted
    if wanted is None:
        assert not e.last_errors and e.memoire["texte"] == vm.variables["texte"] == "🐘" * size
    else:
        assert [err.kind for err in e.last_errors] == [wanted]
        assert "texte" not in e.memoire and "texte" not in vm.variables


@pytest.mark.parametrize("body", ['IO.READ "port" -> texte', 'IO.WRITE "port" -> "texte"'])
def test_backend_error_does_not_disclose_internal_details(body):
    def fail(*args):
        raise OSError("information interne au backend")

    e, _, vm = _execute(body, {"port": UVITextPort(read=fail, write=fail)})
    assert [err.kind for err in e.last_errors] == [vm.trapped] == ["IO_HOST_ERROR"]
    assert "information interne" not in str(e.last_errors[0]) + vm.trap_message


@pytest.mark.parametrize("init,call", [
    ('IO.READ "in" -> r', ""),
    ('DEF LIRE() -> IO.READ "in" -> _retour\nEXPORT LIRE', "\nCALL m::LIRE() -> rep"),
])
def test_capability_is_not_inherited_by_module_initializers_or_exports(tmp_path, init, call):
    vfs = U.VFSManager(str(tmp_path))
    vfs.write_file("io_test.uvi", '@UVI\n@SYNTAX LEGACY\n' + init)
    invocations = []
    ports = {"in": UVITextPort(read=lambda: invocations.append("appel") or "ok")}
    body = 'IO.READ "in" -> avant\nMODULE "io_test.uvi" -> m' + call + '\n! "non"'
    e, out, vm = _execute(body, ports, vfs=vfs)
    assert [err.kind for err in e.last_errors] == [vm.trapped] == ["IO_PERMISSION"]
    assert invocations == ["appel", "appel"]
    assert out == vm.output == []
    # Les ports sont restaurés côté interpréteur après la sortie du module.
    e.run_sequence(['@UVI', 'IO.READ "in" -> de_nouveau'])
    assert e.memoire["de_nouveau"] == "ok" and not e.last_errors


def test_granted_legacy_root_does_not_load_same_scope_import(tmp_path):
    store = U.VFSManager(str(tmp_path))
    store.write_file("script.uvi", '@UVI\n! "non"')
    host = U.HeadlessHost()
    e = U.UVIEngine(host, store, text_ports={"in": UVITextPort(read=lambda: "")})
    e.run_sequence(['@UVI', 'IMPORT "script.uvi"'])
    assert [err.kind for err in e.last_errors] == ["IO_IMPORT_UNSUPPORTED"]
    assert host.sortie == []


@pytest.mark.parametrize("line", ['IO.READ "in" ->', 'IO.READ "in" -> 19',
                                 'IO.WRITE "out" -> 1 +', 'IO.WRITE "out" -> "a" -> "b"'])
def test_malformed_indented_io_is_diagnosed_with_source_position(line):
    parser = U.UVIParser(U.UVILexer())
    with pytest.raises(U.UVISyntaxError) as error:
        parser.parse_program(["@UVI", "@SYNTAX INDENT", line], source_name="ports.uvi")
    assert error.value.line == 1 and error.value.column >= 1
    assert "ports.uvi" in str(error.value)


def test_io_and_admin_permissions_are_independent():
    lines = ["@UVI", "@SYNTAX INDENT", "@admin ->", "    IO.WRITE \"out\" -> \"non\""]
    with pytest.raises(U.UVISyntaxError):
        U.UVIParser(U.UVILexer()).parse_program(lines)
    result = U.compile_and_run(['@UVI', 'IO.READ "in" -> x'],
                               U.UVIParser(U.UVILexer()), U.UVIBytecodeCompilerV2(),
                               admin_memory_authorized=True)
    assert result.trapped == "IO_PERMISSION"
    write = lambda _: pytest.fail("IO ne doit pas autoriser @admin")
    result = U.compile_and_run(["@UVI", "@SYNTAX INDENT", "@admin ->", "    MEM.ALLOC 1 -> t"],
                               U.UVIParser(U.UVILexer()), U.UVIBytecodeCompilerV2(),
                               text_ports={"out": UVITextPort(write=write)})
    assert result.trapped == "ADMIN_PERMISSION"


def test_invalid_grants_and_copies_of_grants():
    with pytest.raises(TypeError):
        UVITextPort(read=True)
    with pytest.raises(ValueError):
        U.UVIVirtualMachine(text_ports={"invalid name": UVITextPort()})
    ports = {"input": UVITextPort(read=lambda: "ok")}
    vm = U.UVIVirtualMachine(text_ports=ports)
    ports.clear()
    parser = U.UVIParser(U.UVILexer())
    program = U.UVIBytecodeCompilerV2().compile_program(parser.parse_program(['IO.READ "input" -> r']))
    assert vm.run(program).variables["r"] == "ok"
