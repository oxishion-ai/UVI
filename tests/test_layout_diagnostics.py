"""Portable diagnostics at Python, interpreter, bootstrap and CLI entry points."""
import json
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
    ("  \t! 1", "INDENT_TAB", 1, 3, 4),
    ("  ! 1", "INDENT_WIDTH", 1, 3, None),
    ("        ! 1", "INDENT_WIDTH", 1, 9, None),
    ("    ! 1", "INDENT_UNEXPECTED", 1, 5, None),
    ("~ x ->\n    ! 1\n  ! 2", "INDENT_DEDENT", 3, 3, None),
    ("~ x ->\n# commentaire\n! 1", "BLOCK_BODY_EXPECTED", 1, 5, 7),
    ("~ x ->\n# commentaire", "BLOCK_BODY_EXPECTED", 1, 5, 7),
    ("~ x ->\n\t # commentaire\n", "BLOCK_BODY_EXPECTED", 1, 5, 7),
    ("~ x ->\n    ~ x ->\n! 1", "BLOCK_BODY_EXPECTED", 2, 9, 11),
    ("|| ->\n    ! 1", "BLOCK_ELSE_ORPHAN", 1, 1, 3),
    ("~ x ->\n    ! 1\n|| -> ! 2", "BLOCK_ELSE_HEADER", 3, 1, 3),
    ("~ x ->\n    ! 1\n|| ->\n# commentaire", "BLOCK_BODY_EXPECTED", 3, 4, 6),
    ("~ x -> ! 1", "BLOCK_HEADER_ARROW", 1, 8, 9),
    ("~ x", "BLOCK_HEADER_ARROW", 1, 3, 4),
    ("~ \"éé\" -> ! 1", "BLOCK_HEADER_ARROW", 1, 11, 12),
    ("! 1 | ! 2", "BLOCK_INLINE_SEPARATOR", 1, 5, 6),
])
def test_same_structured_layout_diagnostic_in_both_frontends(compiler, body, code, line, column, end):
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
    assert json.loads(json.dumps(diagnostic.to_dict())) == diagnostic.to_dict()


def test_runtime_preserves_historical_kind_and_carries_specific_diagnostic():
    source = HEADER + '! "ne doit pas être exécuté"\n~ 1 ->'
    host = HeadlessHost()
    engine = UVIEngine(host, InMemoryVFS())
    engine.run_sequence(source.splitlines(), source_name="projet.uvi")
    error, = engine.last_errors
    assert error.kind == "INDENT_SYNTAX" and host.sortie == []
    assert error.diagnostic.code == "BLOCK_BODY_EXPECTED"
    assert error.diagnostic.source_name == "projet.uvi"
    assert "projet.uvi:2:5 [BLOCK_BODY_EXPECTED]" in host.erreurs[0]


def test_virtual_dependency_preserves_its_source_name(compiler):
    vfs = InMemoryVFS()
    vfs.write_file("a.uvi", HEADER + "~ 1 ->")
    with pytest.raises(B.BootstrapSyntaxError) as caught:
        B.compile_with(compiler, HEADER + 'IMPORT "a.uvi"', vfs=vfs, source_name="main.uvi")
    assert caught.value.diagnostic.source_name == "a.uvi"
    assert caught.value.diagnostic.code == "BLOCK_BODY_EXPECTED"


def test_saved_compiler_cli_shows_source_location_and_code(compiler, tmp_path):
    source = tmp_path / "typographie.uvi"
    image = tmp_path / "compiler.json"
    output = tmp_path / "bytecode.json"
    source.write_text(HEADER + "~ 1 ->", encoding="utf-8")
    image.write_bytes(B.canonical(compiler))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "bootstrap.uvi_bootstrap", "compile", str(source),
         "--compiler", str(image), "--out", str(output)],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1 and not output.exists()
    assert f"{source}:1:5 [BLOCK_BODY_EXPECTED]" in result.stderr


def test_layout_nesting_boundary_in_both_frontends(compiler):
    def source(depth):
        return HEADER + "".join("    " * i + "~ False ->\n" for i in range(depth)) + "    " * depth + "! 1"

    parser = UVIParser(UVILexer())
    parser.parse_program(source(64).splitlines())
    B.compile_with(compiler, source(64))
    with pytest.raises(UVISyntaxError) as c0:
        parser.parse_program(source(65).splitlines())
    with pytest.raises(B.BootstrapSyntaxError) as c2:
        B.compile_with(compiler, source(65))
    assert c0.value.diagnostic == c2.value.diagnostic
    assert (c0.value.diagnostic.code, c0.value.line, c0.value.column) == ("INDENT_DEPTH", 66, 261)
