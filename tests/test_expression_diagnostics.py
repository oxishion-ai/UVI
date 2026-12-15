"""Diagnostic categories and physical spans for the common expression grammar."""
from pathlib import Path
import subprocess
import sys

import pytest

from bootstrap import uvi_bootstrap as B
from uvi_engine import HeadlessHost, InMemoryVFS, UVIEngine, UVILexer, UVIParser, UVISyntaxError

HEADER = "@UVI\n@SYNTAX INDENT\n"


@pytest.fixture(scope="module")
def compiler():
    return B.verify(B.COMPILER_SOURCE.read_text(encoding="utf-8"))[0]


@pytest.mark.parametrize(("body", "code", "line", "column", "end"), [
    ("! 1+", "EXPR_EXPECTED", 3, 5, None),
    ("x = 1 + # commentaire", "EXPR_EXPECTED", 3, 8, None),
    ("x =", "EXPR_EXPECTED", 3, 4, None),
    ("! 1 2", "EXPR_UNEXPECTED_TOKEN", 3, 5, 6),
    ('! "é" 2', "EXPR_UNEXPECTED_TOKEN", 3, 7, 8),
    ("! 1+*2", "EXPR_EXPECTED", 3, 5, 6),
    ("! (1 + )", "EXPR_EXPECTED", 3, 8, 9),
    ("! (1 + 2", "EXPR_UNCLOSED_PAREN", 3, 3, 4),
    ("! 1)", "EXPR_UNMATCHED_PAREN", 3, 4, 5),
    ('! "é', "EXPR_UNCLOSED_STRING", 3, 3, 4),
    ("CALL f(,1)", "EXPR_EXPECTED", 3, 8, 9),
    ("CALL f(1,)", "EXPR_EXPECTED", 3, 10, 11),
    ("CALL f(1 +  )", "EXPR_EXPECTED", 3, 13, 14),
    ("CALL f(1 2)", "EXPR_UNEXPECTED_TOKEN", 3, 10, 11),
    ("~ x + ->\n    ! 1", "EXPR_EXPECTED", 3, 6, None),
    ('MODULE "lib" + -> m', "EXPR_EXPECTED", 3, 15, None),
    ("! a::", "EXPR_EXPECTED", 3, 6, None),
    ("@admin ->\n    MEM.ALLOC 1 + -> t", "EXPR_EXPECTED", 4, 18, None),
])
def test_shared_expression_diagnostics(compiler, body, code, line, column, end):
    source = (HEADER + body).replace("\n", "\r\n")
    with pytest.raises(UVISyntaxError) as c0:
        UVIParser(UVILexer()).parse_program(source.splitlines(), source_name="cas.uvi")
    with pytest.raises(B.BootstrapSyntaxError) as c2:
        B.compile_with(compiler, source, source_name="cas.uvi")
    diagnostic = c0.value.diagnostic
    assert diagnostic == c2.value.diagnostic
    assert (diagnostic.source_name, diagnostic.code, diagnostic.line, diagnostic.column) == (
        "cas.uvi", code, line, column)
    assert (diagnostic.end_line, diagnostic.end_column) == ((line, end) if end else (None, None))


def test_multiline_expression_points_to_physical_line_in_c0():
    source = HEADER + "! (\n    1 +\n    )"
    with pytest.raises(UVISyntaxError) as raised:
        UVIParser(UVILexer()).parse_program(source.splitlines(), source_name="suite.uvi")
    symptom = raised.value.diagnostic
    assert (symptom.code, symptom.line, symptom.column, symptom.end_column) == ("EXPR_EXPECTED", 5, 5, 6)


def test_expression_is_checked_before_effects_only_when_opted_in():
    body = '! "avant"\n! 1 +'
    for prefix, expected in (("", ["avant"]), (HEADER, [])):
        host = HeadlessHost()
        walker = UVIEngine(host, InMemoryVFS())
        walker.run_sequence((prefix + body).splitlines(), source_name="script.uvi")
        assert host.sortie == expected
        err, = walker.last_errors
        if prefix:
            assert err.diagnostic.code == "EXPR_EXPECTED"
        else:
            assert err.kind == "EXPR_EVAL_FAILED" and err.diagnostic is None


def test_native_syntax_extensions_still_validate():
    source = HEADER + '''x = E5
! NOT (x > 5)
! TAB.LEN t
! m::valeur
! ERIS("question")
CALL f(
    (2+3) * 4,
    'texte'
)
'''
    assert len(UVIParser(UVILexer()).parse_program(source.splitlines())) == 6


def test_expression_cli_reports_span_location_from_saved_image(compiler, tmp_path):
    source = tmp_path / "calcul.uvi"
    output = tmp_path / "calcul.json"
    image = tmp_path / "compiler.json"
    source.write_text(HEADER + "! 3 +", encoding="utf-8")
    image.write_bytes(B.canonical(compiler))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "bootstrap.uvi_bootstrap", "compile", str(source),
         "--compiler", str(image), "--out", str(output)],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1 and not output.exists()
    assert f"{source}:3:6 [EXPR_EXPECTED]" in result.stderr


def test_valid_word_identifiers_still_compile_with_b6(compiler):
    source = HEADER + "AND = 7\nOR = AND\n! OR\n"
    assert B.run_with(compiler, B.compile_with(compiler, source)).output == [7]
