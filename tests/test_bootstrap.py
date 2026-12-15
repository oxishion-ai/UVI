"""Verify the UVI compiler independently of the Python frontend."""
from pathlib import Path
import json
import subprocess
import sys

import pytest

from bootstrap import uvi_bootstrap as B
from uvi_engine import UVIVirtualMachine

HEADER = "@UVI\n@SYNTAX INDENT\n"


@pytest.fixture(scope="module")
def images():
    source = B.COMPILER_SOURCE.read_text(encoding="utf-8")
    c1 = B.seed(source)
    c2 = B.compile_with(c1, source)
    c3 = B.compile_with(c2, source)
    return c1, c2, c3


def test_reproducible_self_compilation(images, monkeypatch):
    _, c2, c3 = images
    assert B.canonical(c2) == B.canonical(c3)
    assert len(c2["instructions"]) > 1000
    assert c2["instructions"][-1]["opcode"] == "HALT"
    assert "requires_admin_memory" not in c2

    def no_python_frontend(*_):
        pytest.fail("compile_with must not call the Python frontend")

    monkeypatch.setattr(B.UVIParser, "parse_program", no_python_frontend)
    monkeypatch.setattr(B.UVIBytecodeCompilerV2, "compile_program", no_python_frontend)
    source = B.COMPILER_SOURCE.read_text(encoding="utf-8")
    assert B.canonical(B.compile_with(c3, source)) == B.canonical(c2)


@pytest.mark.parametrize(("body", "expected"), [
    ('''*incrementer ->
    x = x + 1
x = 0
%% x < 3 ->
    *incrementer
~ x == 3 ->
    ~ False ->
        ! "non"
    || ->
        ! x
|| ->
    ! "non"
''', [3]),
    ('''TAB valeurs
TAB.PUSH valeurs -> 10
TAB.PUSH valeurs -> 20
TAB.SET valeurs -> 0 -> 3
TAB.GET valeurs -> 0 -> n
TAB.POP valeurs -> dernier
TAB.LEN valeurs -> taille
! n * dernier
! taille
''', [60, 1]),
    ('''STR.SPLIT "uv|i" -> "|" -> parties
TAB.GET parties -> 1 -> lettre
STR.REPLACE lettre -> "i" -> "é" -> lettre
STR.SLICE "abc" -> 0 -> 2 -> tranche
STR.CONTAINS tranche -> "b" -> present
STR.NUM "42" -> nombre
! lettre + tranche
! present
! nombre
''', ["éab", True, 42]),
    (r'''! "droit: \" et \\ ; # littéral" # commentaire
! "ligne\nsuivante"
''', ['droit: " et \\ ; # littéral', "ligne\nsuivante"]),
    ('''? n
STR.NUM n -> v
! v / 2
@STOP
! 0
''', [5.0]),
    ('''~ False ->
    ! 0
|| ->
    ! 1
~ False ->
    ! 2
! 3
''', [1, 3]),
    ("# commentaire\n", []),
])
def test_differential_independent_programs(images, body, expected):
    source = HEADER + body
    reference = B.seed(source)
    for image in images:
        artifact = B.compile_with(image, source)
        got = UVIVirtualMachine(input_fn=lambda _: "10").run(artifact)
        wanted = UVIVirtualMachine(input_fn=lambda _: "10").run(reference)
        assert got.trapped == wanted.trapped is None
        assert got.output == wanted.output == expected
        assert got.variables == wanted.variables


def test_infinite_while_limit_agrees_with_python_frontend(images):
    source = HEADER + "x = 0\n%% True ->\n    x = x + 1\n"
    candidate = UVIVirtualMachine().run(B.compile_with(images[1], source))
    reference = UVIVirtualMachine().run(B.seed(source))
    assert candidate.trapped == reference.trapped == "INFINITE_LOOP"
    assert candidate.variables == reference.variables == {"x": 10000}


def test_line_endings_and_source_positions(images):
    source = HEADER + '~ 1 ->\n    ! "ok"\n'
    c = images[1]
    normal = B.compile_with(c, source)
    assert B.canonical(normal) == B.canonical(B.compile_with(c, source.replace("\n", "\r\n")))
    printed, = (i for i in normal["instructions"] if i["opcode"] == "PRINT")
    assert printed["line"] == 4


@pytest.mark.parametrize(("source", "message"), [
    ('@UVI\n! 1\n', "Ligne 2 : @SYNTAX INDENT"),
    (HEADER + "  ! 1\n", "Ligne 3 : le retrait"),
    (HEADER + "~ True ->\n! 1\n", "Ligne 4 : bloc indenté attendu"),
    (HEADER + "~ True ->", "bloc indenté attendu avant la fin"),
    (HEADER + "|| ->\n    ! 1\n", "branche alternative sans condition"),
    (HEADER + '"||" ->\n    ! 1\n', "instruction attendue"),
    (HEADER + '! "cassée\n', "chaîne non terminée"),
    (HEADER + r'! "\z"', "échappement non pris en charge"),
    (HEADER + '! "{x}"', "interpolation non prise en charge"),
    (HEADER + "! 01", "zéro initial interdit"),
    (HEADER + "! 1234567890", "littéral entier hors du sous-ensemble"),
    (HEADER + "! 1 + 2 * 3", "expression attendue"),
    (HEADER + "TAB.GET a 0 -> 1 -> x", "opérandes TAB invalides"),
    (HEADER + "@admin ->\n    MEM.ALLOC 1 -> t\n", "instruction hors du sous-ensemble"),
    (HEADER + "DEF f(x) ->\n    ! x\n", "hors du sous-ensemble"),
])
def test_errors_are_diagnostic_and_deterministic(images, source, message):
    for image in images:
        with pytest.raises(B.BootstrapError, match=message):
            B.compile_with(image, source)


def test_input_limits_and_transport_guard(images):
    with pytest.raises(B.BootstrapError, match="64 Kio"):
        B.compile_with(images[1], "x" * (B.MAX_SOURCE + 1))
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.package({"boot_ops": ["ADMIN_ENTER", "HALT"], "boot_a": ["", ""],
                   "boot_b": ["", ""], "boot_lines": [1, 0]})
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.package({"boot_ops": ["JUMP_ABS", "HALT"], "boot_a": [5, ""],
                   "boot_b": ["", ""], "boot_lines": [1, 0]})


def test_cli_compiles_with_saved_self_hosted_image(tmp_path, images):
    root = Path(__file__).resolve().parents[1]
    image = tmp_path / "c2.json"
    image.write_bytes(B.canonical(images[1]))
    output = tmp_path / "example.json"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "bootstrap.uvi_bootstrap", "compile",
         "bootstrap/example.uvi", "--compiler", str(image), "--out", str(output)],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    vm = UVIVirtualMachine().run(json.loads(output.read_text(encoding="utf-8")))
    assert (vm.output, vm.trapped) == (["Somme correcte", 15], None)


def test_saved_image_validation(images):
    assert B.validate_image(images[1]) == images[1]
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.validate_image({"instructions": [None]})
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.validate_image({"instructions": [], "requires_admin_memory": True})
