import pytest

import uvi_engine as U
from uvi_syntax import editor_diagnostic_line


@pytest.mark.parametrize("header", [["@UVI"], ["@UVI", "@SYNTAX INDENT"]])
def test_indent_header_does_not_consume_logical_lines(header):
    parser = U.UVIParser(U.UVILexer())
    ok = header + ["~ 1 ->", "    ! 2"]
    block, = parser.parse_program(ok)
    assert block.line == 1
    assert block.then_block[0].line == 2

    broken = header + ["~ 1 ->"]
    with pytest.raises(U.UVISyntaxError) as error:
        parser.parse_program(broken)
    diagnostic = error.value.diagnostic
    assert (diagnostic.line, diagnostic.column) == (1, 5)
    assert editor_diagnostic_line(broken, diagnostic) == len(header) + 1


def test_inline_legacy_requires_explicit_selection():
    parser = U.UVIParser(U.UVILexer())
    with pytest.raises(U.UVISyntaxError):
        parser.parse_program(["@UVI", "~ 1 -> ! 2"])
    node, = parser.parse_program(["@UVI", "@SYNTAX LEGACY", "~ 1 -> ! 2"])
    assert isinstance(node, U.IfNode) and node.line == 1


def test_invalid_header_diagnostic_already_points_to_physical_line():
    parser = U.UVIParser(U.UVILexer())
    broken = ["@UVI", "@SYNTAX TYPO", "! 1"]
    with pytest.raises(U.UVISyntaxError) as error:
        parser.parse_program(broken)
    assert editor_diagnostic_line(broken, error.value.diagnostic) == 2
