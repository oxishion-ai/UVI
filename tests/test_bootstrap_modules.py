"""Integration for the B3 linker and isolated virtual modules."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from bootstrap import uvi_bootstrap as B
from uvi_engine import InMemoryVFS, UVIVirtualMachine

HEADER = "@UVI\n@SYNTAX INDENT\n"


@pytest.fixture(scope="module")
def compiler():
    source = B.COMPILER_SOURCE.read_text(encoding="utf-8")
    return B.verify(source)[0]


def files(**sources):
    vfs = InMemoryVFS()
    for name, body in sources.items():
        vfs.write_file(name, HEADER + body)
    return vfs


def execute(compiler, body, vfs=None, **options):
    artifact = B.compile_with(compiler, HEADER + body, vfs=vfs)
    assert B.validate_image(artifact) == artifact
    return B.run_with(compiler, artifact, vfs=vfs, **options)


def test_module_matches_reference_without_python_frontend_at_runtime(compiler, tmp_path, monkeypatch):
    mod = '''secret = 40
public = 7
EXPORT public
DEF add(x) ->
    _retour = x + secret
EXPORT add
'''
    body = '''secret = 100
MODULE "outil.uvi" -> o
CALL o::add(2) -> numero
autre = CALL o::add(3)
CALL o::add(0)
! numero + o::public
! autre
! secret
'''
    (tmp_path / "outil.uvi").write_text(HEADER + mod, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    reference = UVIVirtualMachine().run(B.seed(HEADER + body))
    assert reference.trapped is None

    def forbidden(*args, **kwargs):
        pytest.fail("Use only the UVI compiler and the virtual source store")

    monkeypatch.setattr(B.UVIParser, "parse_program", forbidden)
    monkeypatch.setattr(UVIVirtualMachine, "_resolve_module_path", forbidden)
    vfs = files(**{"outil.uvi": mod})
    result = execute(compiler, body, vfs)
    assert result.trapped is None
    assert (result.output, result.variables) == (reference.output, reference.variables)
    assert result.output == [49, 43, 100]


def test_import_shares_scope_and_relocates_calls_branches_and_slots(compiler):
    vfs = files(**{
        "initializer.uvi": '''IMPORT "base.uvi"
base = base + x
DEF add(n) ->
    _retour = base + n
*bump ->
    n = 0
    %% n < 2 ->
        n = n + 1
        base = base + 1
~ False ->
    ! "no"
''',
        "base.uvi": "base = 10\n",
    })
    body = '''x = 5
~ False ->
    ! "no"
IMPORT "initializer.uvi"
i = 0
%% i < 3 ->
    *bump
    i = i + 1
CALL add(1) -> answer
! answer
'''
    result = execute(compiler, body, vfs)
    assert result.trapped is None and result.output == [22]
    assert result.variables["base"] == 21
    assert result.variables["i"] == 3


def test_nested_vfs_modules_and_imports(compiler):
    vfs = files(**{
        "outer.uvi": '''IMPORT "base.uvi"
MODULE "inner.uvi"
DEF eval(n) ->
    value = CALL inner::square(n)
    _retour = value + base
EXPORT eval
''',
        "base.uvi": "base = 5\n",
        "inner.uvi": "DEF square(x) ->\n    _retour = x*x\nEXPORT square\n",
    })
    result = execute(compiler, 'f = "outer" + ".uvi"\nMODULE f\nCALL outer::eval(3) -> r\n! r\n', vfs)
    assert result.trapped is None and result.output == [14]
    assert "base" not in result.variables and "square" not in result.variables


@pytest.mark.parametrize(("body", "trap"), [
    ('MODULE "a.uvi"\n! a::secret', "NOT_EXPORTED"),
    ('MODULE "a.uvi"\nCALL a::secret()', "NOT_EXPORTED"),
    ('MODULE "a.uvi"\nCALL a::func()', "WRONG_ARG_COUNT"),
    ('EXPORT missing', "UNKNOWN_EXPORT_TARGET"),
    ('! a::unknown', "UNKNOWN_MODULE"),
    ('MODULE "missing.uvi"', "FILE_NOT_FOUND"),
    ('MODULE "../a.uvi" -> a', "INVALID_MODULE"),
    ('MODULE "std:math" -> a', "INVALID_MODULE"),
    ('MODULE "cycle.uvi"', "CIRCULAR_MODULE"),
    ('MODULE "admin.uvi"', "MODULE_COMPILE_ERROR"),
])
def test_virtual_loading_failures(compiler, body, trap):
    vfs = files(**{
        "a.uvi": "secret=1\nDEF func(x) ->\n    _retour=x\nEXPORT func\n",
        "cycle.uvi": 'MODULE "second.uvi"\n',
        "second.uvi": 'MODULE "cycle.uvi"\n',
        "admin.uvi": "@admin ->\n    MEM.ALLOC 1 -> buffer\n",
    })
    assert execute(compiler, body, vfs).trapped == trap


@pytest.mark.parametrize(("body", "message"), [
    ('IMPORT source', "nom de source VFS littéral"),
    ('~ True ->\n    IMPORT "a.uvi"', "au niveau principal"),
    ('IMPORT "../a.uvi"', "Nom de source VFS invalide"),
    ('IMPORT "unknown.uvi"', "introuvable"),
    ('IMPORT "a.uvi"\nIMPORT "a.uvi"', "import répété"),
    ('IMPORT "cycle.uvi"', "import circulaire"),
    ('IMPORT "bad.uvi"', r"bad.uvi:1:8 \[EXPR_EXPECTED"),
    ('MODULE "a.uvi" ->', "alias unique"),
    ('! a::', "EXPR_EXPECTED"),
])
def test_vfs_import_and_syntax_diagnostics(compiler, body, message):
    vfs = files(**{
        "a.uvi": "a = 1", "cycle.uvi": 'IMPORT "cycle.uvi"',
        "bad.uvi": "! (2 + )",
    })
    with pytest.raises(B.BootstrapError, match=message):
        B.compile_with(compiler, HEADER + body, vfs=vfs)


def test_without_virtual_configuration_no_legacy_disk_fallback(compiler, tmp_path, monkeypatch):
    (tmp_path / "public.uvi").write_text(HEADER + 'value = 1\nEXPORT value\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    artifact = B.compile_with(compiler, HEADER + 'MODULE "public.uvi"')
    assert UVIVirtualMachine().run(artifact).trapped == "VFS_MODULE_REQUIRED"
    assert B.run_with(compiler, artifact).trapped == "FILE_NOT_FOUND"
    with pytest.raises(B.BootstrapError, match="introuvable"):
        B.compile_with(compiler, HEADER + 'IMPORT "public.uvi"')


def test_cli_with_saved_compiler_and_explicit_vfs(compiler, tmp_path):
    root = Path(__file__).resolve().parents[1]
    image, source, manifest, program = (tmp_path / n for n in ("c2.json", "main.uvi", "vfs.json", "out.json"))
    image.write_bytes(B.canonical(compiler))
    source.write_text(HEADER + 'IMPORT "init.uvi"\nMODULE "module.uvi"\n! x + module::value\n', encoding="utf-8")
    manifest.write_text(json.dumps({
        "init.uvi": HEADER + "x = 2\n",
        "module.uvi": HEADER + "value = 5\nEXPORT value\n",
    }), encoding="utf-8")
    common = ["--compiler", str(image), "--vfs", str(manifest)]
    for cmd in (["compile", str(source), "--out", str(program)], ["run", str(program)]):
        result = subprocess.run([sys.executable, "-m", "bootstrap.uvi_bootstrap", *cmd, *common],
                                cwd=root, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
    assert result.stdout == "7\n"


def test_vfs_runtime_bounds_cross_module_calls(compiler):
    vfs = files(**{
        "a.uvi": "DEF f() ->\n    CALL b::f()\nEXPORT f\n",
        "b.uvi": "DEF f() ->\n    CALL a::f()\nEXPORT f\n",
    })
    result = execute(compiler, 'MODULE "a.uvi"\nMODULE "b.uvi"\nCALL a::f()\n', vfs)
    assert result.trapped == "MAX_RECURSION"


def test_vfs_link_limits_and_non_utf8(compiler, monkeypatch):
    vfs = files(**{"a.uvi": "x = 1", "b.uvi": "x = 2", "invalid.uvi": "\ud800"})
    with pytest.raises(B.BootstrapError, match="UTF-8"):
        B.compile_with(compiler, HEADER + 'IMPORT "invalid.uvi"', vfs=vfs)
    monkeypatch.setattr(B, "MAX_VIRTUAL_SOURCES", 1)
    with pytest.raises(B.BootstrapError, match="Budget global"):
        B.compile_with(compiler, HEADER + 'IMPORT "a.uvi"\nIMPORT "b.uvi"', vfs=vfs)
