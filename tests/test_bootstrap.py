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
    assert {"DEF_REG", "CALL_FUNC", "RET"} <= {i["opcode"] for i in c2["instructions"]}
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
    ('''g = 10
DEF calcul(a, b) ->
    brouillon = a - b
    _retour = brouillon + g
    brouillon = 0
CALL calcul(8,3) -> r
s = CALL calcul(g + 3, 5)
! r
! s
! g
''', [15, 18, 10]),
    ('''_retour = "global"
DEF sans_retour() ->
    ! "exécuté"
r = CALL sans_retour()
! r
CALL sans_retour()
! _retour
''', ["exécuté", "", "exécuté", "global"]),
    ('''val = 42
DEF lire() ->
    _retour = val
DEF externe(val) ->
    *augmenter
    CALL lire() -> g
    _retour = g + val
*augmenter ->
    val = val + 1
CALL externe(2) -> r
! r
! val
''', [45, 42]),
    ('''DEF identite(texte) ->
    _retour = texte
CALL identite("a, ) ( # b") -> premier
CALL identite(")") -> second
CALL identite(",") -> troisieme
! premier
! second
! troisieme
''', ["a, ) ( # b", ")", ","]),
    ('''DEF somme(n) ->
    ~ n <= 0 ->
        _retour = 0
    || ->
        CALL somme(n - 1) -> precedent
        _retour = n + precedent
CALL somme(6) -> r
! r
''', [21]),
    ('''DEF compter(n) ->
    total = 0
    %% n > 0 ->
        n = n - 1
        %% total < 2 ->
            total = total + 1
    _retour = total
CALL compter(3) -> premier
CALL compter(1) -> second
! premier
! second
''', [2, 2]),
    ('''x=2+3*4
!x
! (2+3)*4
! 20-6-4
! 24/3/2
! 9 % 4 + 2
! 2**3**2
! -2**2
! (-2)**2
! 2**-2
''', [14, 20, 10, 4.0, 3, 512, -4, 4, 0.25]),
    ('''! False AND (1 / 0)
! True OR (1 / 0)
! True OR False AND (1 / 0)
! NOT 2 < 3
! NOT False AND 2 >= 1
! False OR True AND True OR False
! "False" OR False
! NOT NOT True
''', [False, True, True, False, True, True, False, True]),
    ('''DEF calculate(x, y) ->
    _retour = x + y * (3 - 1)
CALL calculate((1+2)*3, (20-2)/2) -> v
! v
n = 0
%% n + 1 <= (2 + 1) ->
    n = n+1
~ NOT (n != 3 OR v < 27) ->
    ! n
|| ->
    ! "erreur"
''', [27.0, 3]),
    ('''DEF merge(a, b) ->
    _retour = a + b
CALL merge(("(" + ")"), ",") -> value
! value
! "a*b" + ", (> >= <= **)"
''', ["(),", "a*b, (> >= <= **)"]),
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
    (HEADER + "! 1 +", "Ligne 3 : expression attendue"),
    (HEADER + "! (1 + 2", "Ligne 3 : parenthèse fermante attendue"),
    (HEADER + "! 1 + 2)", "Ligne 3 : opérateur attendu ou fin"),
    (HEADER + "! 1 2", "Ligne 3 : opérateur attendu ou fin"),
    (HEADER + "! 1 < 2 < 3", "Ligne 3 : comparaisons chaînées"),
    (HEADER + "! " + "(" * 25 + "1" + ")" * 25, "Ligne 3 : expression trop imbriquée"),
    (HEADER + "! " + "- " * 25 + "1", "Ligne 3 : expression trop imbriquée"),
    (HEADER + "! 1 + NOT False", "Ligne 3 : NOT doit précéder"),
    (HEADER + "TAB.GET a 0 -> 1 -> x", "opérandes TAB invalides"),
    (HEADER + "@admin ->\n    MEM.ALLOC 1 -> t\n", "instruction hors du sous-ensemble"),
    (HEADER + "DEF f(x,x) ->\n    ! x\n", "Ligne 3 : paramètre déclaré deux fois"),
    (HEADER + "DEF f(x ->\n    ! x\n", "Ligne 3 : virgule ou parenthèse fermante"),
    (HEADER + "DEF f(x,) ->\n    ! x\n", "Ligne 3 : élément attendu après la virgule"),
    (HEADER + "DEF f() -> ! 1\n", "Ligne 3 : DEF attend une flèche finale"),
    (HEADER + "DEF f() ->\n", "bloc indenté attendu avant la fin"),
    (HEADER + "~ True ->\n    DEF f() ->\n        ! 1\n", "Ligne 4 : DEF doit être au niveau principal"),
    (HEADER + "CALL f(1,)\n", "Ligne 3 : élément attendu après la virgule"),
    (HEADER + "CALL f(,1)\n", "Ligne 3 : expression attendue"),
    (HEADER + "CALL f(1\n", "Ligne 3 : parenthèse fermante attendue"),
    (HEADER + "CALL f(1) ->\n", "Ligne 3 : CALL attend une destination unique"),
    (HEADER + "x = CALL f(1) -> y\n", "Ligne 3 : une affectation CALL"),
    (HEADER + "CALL alias::f()\n", "Ligne 3 : identifiant attendu"),
    (HEADER + "CALL f(g(1))\n", "Ligne 3 :"),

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


@pytest.mark.parametrize(("body", "trap"), [
    ("CALL f()\nDEF f() ->\n    ! 1\n", "UNKNOWN_FUNCTION"),
    ("DEF f(x) ->\n    ! x\nCALL f()\n", "WRONG_ARG_COUNT"),
    ("DEF f() ->\n    ! 1\nCALL f(1)\n", "WRONG_ARG_COUNT"),
    ("DEF f() ->\n    CALL f()\nCALL f()\n", "MAX_RECURSION"),
])
def test_function_traps_agree_with_python_frontend(images, body, trap):
    source = HEADER + body
    reference = UVIVirtualMachine(max_call_depth=8).run(B.seed(source))
    for image in images:
        artifact = B.compile_with(image, source)
        got = UVIVirtualMachine(max_call_depth=8).run(artifact)
        assert got.trapped == reference.trapped == trap
        assert got.output == reference.output == []


def test_function_instruction_transport(images):
    source = HEADER + "DEF f(a,b) ->\n    _retour = a + b\nCALL f(1,2) -> r\n"
    artifact = B.compile_with(images[2], source)
    definition, = (i for i in artifact["instructions"] if i["opcode"] == "DEF_REG")
    name, params, entry, meta = definition["operands"]
    assert (name, params, meta, definition["line"]) == (
        "f", ["a", "b"], {"n_params": 2, "n_locals": 0}, 3)
    assert artifact["instructions"][entry]["opcode"] == "PUSH_CONST"
    assert B.validate_image(artifact) == artifact


@pytest.mark.parametrize("operands", [
    ["f", ["a"], 2, {"n_params": 1, "n_locals": 0}],
    ["f", ["a", "a"], 1, {"n_params": 2, "n_locals": 0}],
    ["f", ["a"], 1, {"n_params": True, "n_locals": 0}],
    ["f", ["a"], 1, {"n_params": 1, "n_locals": -1}],
    ["f", ["a"], 1, {"n_params": 1, "n_locals": 0, "admin": True}],
    ["f", ["a"], 1],
])
def test_vetting_invalid_function_operands(operands):
    image = {"bytecode_version": "1.0", "instructions": [
        {"opcode": "DEF_REG", "operands": operands, "line": 3},
        {"opcode": "HALT", "operands": [], "line": 0},
    ]}
    with pytest.raises(B.BootstrapError, match="invalide"):
        B.validate_image(image)


def test_legacy_b0_envelope_still_supported():
    legacy = {"boot_ops": ["PUSH_CONST", "PRINT", "HALT"],
              "boot_a": ["B0", "", ""], "boot_b": ["", "", ""],
              "boot_lines": [3, 3, 0]}
    image = B.package(legacy)
    assert B.validate_image(image) == image
    assert UVIVirtualMachine().run(image).output == ["B0"]


@pytest.mark.parametrize("expression", ["True AND (3 / 0)", "False OR (3 / 0)"])
def test_logic_does_not_skip_required_rhs(images, expression):
    source = HEADER + "! " + expression
    expected = UVIVirtualMachine().run(B.seed(source))
    got = UVIVirtualMachine().run(B.compile_with(images[2], source))
    assert got.trapped == expected.trapped == "DIVISION_BY_ZERO"


def test_flat_expression_is_not_limited_by_nesting_depth(images):
    source = HEADER + "! " + "+".join(["1"] * 100)
    expected = UVIVirtualMachine().run(B.seed(source))
    vm = UVIVirtualMachine()
    result = vm.run(B.compile_with(images[2], source))
    assert result.output == expected.output == [100]
    assert not vm.stack


def test_compiler_diagnostic_envelope(images):
    # L’erreur provient d’une fonction récursive, pas du scope global.
    c2 = B.validate_image(images[1])
    with pytest.raises(B.BootstrapError, match="Ligne 4 : expression attendue"):
        B.compile_with(c2, HEADER + "~ 1 ->\n    ! (2 + )\n")
