"""B4 emits bounded memory operations; only the execution host can grant them."""
import copy
from pathlib import Path
import subprocess
import sys

import pytest

from bootstrap import uvi_bootstrap as B
from uvi_engine import InMemoryVFS, UVIVirtualMachine
import uvi_memory

HEADER = "@UVI\n@SYNTAX INDENT\n"
ROUNDTRIP = '''tampon = 100
@admin ->
    MEM.ALLOC 2+2 -> tampon
    i = 0
    %% i < 4 ->
        MEM.WRITE_U8 tampon -> i -> (i+1)*10
        i = i+1
    ~ i == 4 ->
        MEM.READ_U8 tampon -> i-1 -> resultat
    || ->
        resultat = 0
@admin ->
    MEM.ALLOC 1 -> tampon
    MEM.READ_U8 tampon -> 0 -> zero
! resultat + tampon
! zero
'''


@pytest.fixture(scope="module")
def images():
    source = B.COMPILER_SOURCE.read_text(encoding="utf-8")
    return B.verify(source)


def test_admin_compiles_without_the_python_frontend_or_a_grant(images, monkeypatch):
    reference = B.seed(HEADER + ROUNDTRIP)
    expected = UVIVirtualMachine(admin_memory_authorized=True).run(reference)
    assert expected.trapped is None and expected.output == [140, 0]

    def denied(*args, **kwargs):
        pytest.fail("The compiler must not execute a memory region or call C0")

    with monkeypatch.context() as patch:
        patch.setattr(uvi_memory.AdminMemory, "begin", denied)
        patch.setattr(B.UVIParser, "parse_program", denied)
        artifacts = [B.compile_with(image, HEADER + ROUNDTRIP) for image in images]
    assert B.canonical(artifacts[0]) == B.canonical(artifacts[1])
    artifact = artifacts[0]
    assert artifact["requires_admin_memory"] is True
    assert B.validate_image(artifact, allow_admin=True) == artifact
    without_grant = B.run_with(images[0], artifact)
    assert without_grant.trapped == "ADMIN_PERMISSION" and without_grant.output == []
    assert without_grant.variables == {}
    allowed = B.run_with(images[0], artifact, admin_memory_authorized=True)
    assert allowed.trapped is None and allowed.output == expected.output
    assert allowed.variables == expected.variables
    with pytest.raises(B.BootstrapError, match="Extension @admin"):
        B.validate_image(artifact)


@pytest.mark.parametrize(("body", "error"), [
    ("@admin ->\n    MEM.ALLOC 3 -> t", "ADMIN_QUOTA"),
    ("@admin ->\n    MEM.ALLOC 2 -> t\n    MEM.ALLOC 1 -> t", "ADMIN_DUPLICATE"),
    ("@admin ->\n    MEM.ALLOC 1 -> t\n    MEM.READ_U8 t -> 1 -> x", "ADMIN_BOUNDS"),
    ("@admin ->\n    MEM.ALLOC 1 -> t\n    MEM.WRITE_U8 t -> 0 -> 256", "ADMIN_BYTE"),
    ("@admin ->\n    MEM.ALLOC True -> t", "ADMIN_SIZE"),
    ("@admin ->\n    MEM.ALLOC 1 -> t\n@admin ->\n    MEM.READ_U8 t -> 0 -> x", "ADMIN_UNKNOWN_BUFFER"),
])
def test_admin_traps_match_c0(images, body, error):
    opts = dict(admin_memory_authorized=True, admin_memory_bytes=2)
    ref = UVIVirtualMachine(**opts).run(B.seed(HEADER + body))
    candidate = B.compile_with(images[0], HEADER + body)
    assert B.run_with(images[0], candidate, **opts).trapped == ref.trapped == error


@pytest.mark.parametrize(("body", "diagnostic"), [
    ("@admin\n    ! 1", "BLOCK_HEADER_ARROW"),
    ("@admin ->\n    @admin ->\n        ! 1", "interdit dans un bloc"),
    ("DEF f() ->\n    ~ True ->\n        @admin ->\n            ! 1", "interdit dans un bloc"),
    ("*r ->\n    @admin ->\n        ! 1", "interdit dans un bloc"),
    ("@admin ->\n    x = CALL f()", "CALL interdit"),
    ("@admin ->\n    CALL f()", "instruction interdite"),
    ('@admin ->\n    MODULE "m.uvi"', "instruction interdite"),
    ('@admin ->\n    IMPORT "m.uvi"', "instruction interdite"),
    ("@admin ->\n    ? x", "instruction interdite"),
    ("@admin ->\n    TAB t", "instruction interdite"),
    ("@admin ->\n    MEM.FREE t", "primitive MEM"),
    ('@admin ->\n    MEM.ALLOC 1 -> "t"', "identifiant attendu"),
    ("@admin ->\n    MEM.READ_U8 t -> 0 ->", "variable de destination"),
    ("@admin ->\n    MEM.WRITE_U8 t -> -> 1", "expression attendue"),
    ("@admin ->\n", "BLOCK_BODY_EXPECTED"),
])
def test_admin_source_restrictions(images, body, diagnostic):
    with pytest.raises(B.BootstrapError, match=diagnostic):
        B.compile_with(images[0], HEADER + body)


def test_admin_control_flow_and_grant_consumption(images):
    body = '''~ False ->
    @admin ->
        MEM.ALLOC 1 -> t
|| ->
    @admin ->
        MEM.ALLOC 1 -> t
        MEM.WRITE_U8 t -> 0 -> 24
        MEM.READ_U8 t -> 0 -> x
        @STOP
! 0
'''
    program = B.compile_with(images[0], HEADER + body)
    vm = UVIVirtualMachine(admin_memory_authorized=True)
    result = vm.run(program)
    assert result.trapped is None and result.output == [] and result.variables == {"x": 24}
    assert vm.run(program).trapped == "ADMIN_PERMISSION"


def test_admin_linking_preserves_marker_but_never_imports_a_grant(images):
    vfs = InMemoryVFS()
    vfs.write_file("plain.uvi", HEADER + "taille = 2\n")
    vfs.write_file("dep.uvi", HEADER + "@admin ->\n    MEM.ALLOC 1 -> t\n")
    compiler = images[0]
    source = HEADER + '''IMPORT "plain.uvi"
@admin ->
    MEM.ALLOC taille -> t
    MEM.READ_U8 t -> 0 -> x
! x
'''
    program = B.compile_with(compiler, source, vfs=vfs)
    assert program["requires_admin_memory"] is True
    assert B.run_with(compiler, program, vfs=vfs, admin_memory_authorized=True).output == [0]
    with pytest.raises(B.BootstrapError, match="@admin.*dépendance VFS"):
        B.compile_with(compiler, HEADER + 'IMPORT "dep.uvi"', vfs=vfs)
    program = B.compile_with(compiler, HEADER + 'MODULE "dep.uvi"\n@admin ->\n    ! 1')
    result = B.run_with(compiler, program, vfs=vfs, admin_memory_authorized=True)
    assert result.trapped == "MODULE_COMPILE_ERROR" and "@admin" in result.trap_message
    assert result.output == []


def test_admin_marker_is_strict_for_saved_programs(images):
    orig = B.compile_with(images[0], HEADER + "@admin ->\n    MEM.ALLOC 1 -> t")
    for value in (False, 1, None):
        invalid = {**orig, "requires_admin_memory": value}
        with pytest.raises(B.BootstrapError, match="Extension @admin"):
            B.validate_image(invalid, allow_admin=True)
    invalid = copy.deepcopy(orig)
    del invalid["requires_admin_memory"]
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.validate_image(invalid, allow_admin=True)


def test_cli_requires_explicit_one_run_authorization(images, tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "test.uvi"
    c2 = tmp_path / "c2.json"
    program = tmp_path / "program.json"
    source.write_text(HEADER + ROUNDTRIP, encoding="utf-8")
    c2.write_bytes(B.canonical(images[0]))

    def run(*cmd):
        return subprocess.run([sys.executable, "-m", "bootstrap.uvi_bootstrap", *cmd, "--compiler", str(c2)],
                              cwd=root, capture_output=True, text=True, timeout=30)

    compiled = run("compile", str(source), "--out", str(program))
    assert compiled.returncode == 0, compiled.stderr
    unauthorized = run("run", str(program))
    assert unauthorized.returncode == 1 and "ADMIN_PERMISSION" in unauthorized.stderr
    authorized = run("run", str(program), "--allow-admin-memory")
    assert authorized.returncode == 0, authorized.stderr
    assert authorized.stdout == "140\n0\n"
    assert run("run", str(program)).returncode == 1
