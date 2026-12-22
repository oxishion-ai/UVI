"""Public synthetic fixtures only. No private lot, model or server."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import uvi_engine as e
import uvi_syntax as syntax
from shion_data.contract_runtime import parse_ok
from shion_data import def_while_diagnostic_runner as runner
from shion_data.def_while_observability import (
    FORMAT_CODES, PARSE_CODES, DETAIL_CODES, observe, format_code,
)

# All fixture scripts are invented here. None are the frozen diagnostic cases.
FORMAT_FIXTURES = [
    ("", "FORMAT_EMPTY"), ("\ud800", "FORMAT_ENCODING"),
    ("@UVI\n" + "#" * 8190, "FORMAT_SIZE"),
    ("```uvi\n@UVI\n! 1\n```", "FORMAT_FENCED"),
    ("@UVI\r\n! 1", "FORMAT_HEADER_LINE"),
    ("@UVI extra\n! 1", "FORMAT_HEADER_LINE"),
    ("prologue\n@UVI\n! 1", "FORMAT_HEADER_MISSING"),
    ("@UVI\n! 1", "FORMAT_OK"),
]
@pytest.mark.parametrize("source,code", FORMAT_FIXTURES)
def test_format(source, code):
    x = observe(source)
    assert x["format_code"] == code
    if code != "FORMAT_OK":
        assert x["parse"] == {"code":"PARSE_NOT_EVALUATED","line":None,"column":None,"detail_code":None}
    assert code in FORMAT_CODES

PARSER_FIXTURES = [
    ("@SYNTAX NO", "SOURCE_HEADER", 2, 1, None),
    ("\t! 1", "INDENT_TAB", 2, 1, None),
    ("  ! 1", "INDENT_WIDTH", 2, 3, None),
    ("    ! 1", "INDENT_UNEXPECTED", 2, 5, None),
    ("~ 1 ->\n    ! 1\n  ! 2", "INDENT_DEDENT", 4, 3, None),
    ("~ 1 ->", "BLOCK_BODY_EXPECTED", 2, 5, None),
    ("~ 1 -> ! 1", "BLOCK_HEADER_ARROW", 2, 8, None),
    ("|| ->\n    ! 1", "BLOCK_ELSE_ORPHAN", 2, 1, None),
    ("~ 1 ->\n    ! 1\n|| -> ! 2", "BLOCK_ELSE_HEADER", 4, 1, None),
    ("! 1 | ! 2", "BLOCK_INLINE_SEPARATOR", 2, 5, None),
    ("nonsense ->\n    ! 1", "BLOCK_HEADER_UNKNOWN", 2, 1, None),
    ("! 1+", "EXPR_EXPECTED", 2, 5, None),
    ("%% CALL abc() ->\n    ! 1", "EXPR_WHILE_CALL_UNSUPPORTED", 2, 4, None),
    ("! 1 2", "EXPR_UNEXPECTED_TOKEN", 2, 5, None),
    ("! TAB.LEN t 3", "EXPR_INVALID", 2, 3, None),
    ("! (1", "EXPR_UNCLOSED_PAREN", 2, 3, None),
    ("! 1)", "EXPR_UNMATCHED_PAREN", 2, 4, None),
    ('! "fixture', "EXPR_UNCLOSED_STRING", 2, 3, None),
    ("DEF f ->\n    ! 1", "INDENT_SYNTAX", 2, 1, "DEF_HEADER"),
    ("DEF f(2) ->\n    ! 1", "INDENT_SYNTAX", 2, 1, "DEF_PARAM_SYNTAX"),
    ("DEF f(x,x) ->\n    ! 1", "INDENT_SYNTAX", 2, 1, "DEF_PARAM_DUPLICATE"),
    ("CALL x", "INDENT_SYNTAX", 2, 1, "CALL_HEADER"),
    ("CALL 123(1)", "INDENT_SYNTAX", 2, 6, "CALL_NAME"),
    ("CALL f(1) -> 7", "INDENT_SYNTAX", 2, 11, "CALL_DESTINATION"),
    ("@admin 1 ->\n    ! 1", "INDENT_SYNTAX", 2, 1, "ADMIN_HEADER"),
    ("@UVI", "INDENT_SYNTAX", 2, 1, "MISPLACED_HEADER"),
    ("@STOP 2", "INDENT_SYNTAX", 2, 7, "STOP_ARGUMENT"),
    ("*test(x) ->\n    ! 1", "INDENT_SYNTAX", 2, 1, "ROUTINE_HEADER"),
    ("! 1\nunknown_command", "INDENT_SYNTAX", 3, 1, "UNKNOWN_STATEMENT"),
    ("MEM.ALLOC 2 -> a", "INDENT_SYNTAX", 2, 1, "OTHER_SYNTAX"),
    ("@SYNTAX LEGACY\nunknown_command", "PARSE_UNKNOWN_NODE", 3, None, None),
    ("@SYNTAX INDENT\n! 1+", "EXPR_EXPECTED", 3, 5, None),
    ("! 1", "PARSE_OK", None, None, None),
]
@pytest.mark.parametrize("body,code,line,column,detail", PARSER_FIXTURES)
def test_parser_exact_physical_position(body,code,line,column,detail):
    source = "@UVI\n" + body
    x = observe(source)
    assert x == {"schema":1,"format_code":"FORMAT_OK",
                 "parse":{"code":code,"line":line,"column":column,"detail_code":detail}}
    assert parse_ok(source)[0] == (code == "PARSE_OK")

@pytest.mark.parametrize("native,message,expected,detail", [
    ("INDENT_DEPTH","synthetic depth sentinel","INDENT_DEPTH",None),
    ("INDENT_SYNTAX","Caractère inattendu : PRIVATE_SENTINEL","INDENT_SYNTAX","UNEXPECTED_CHARACTER"),
    ("PRIVATE_SENTINEL","PRIVATE_SENTINEL","PARSE_OTHER_DIAGNOSTIC",None),
])
def test_mapping_fallbacks(native,message,expected,detail):
    # Inject structured diagnostics that are inaccessible under the 8192-byte
    # gate (INDENT_DEPTH) or not guaranteed to occur in pinned lexer.
    exc=e.UVISyntaxError(message,1,1,diagnostic=syntax.SourceDiagnostic(native,message,"PRIVATE_PATH",1,1))
    with patch.object(e.UVIParser,"parse_program",side_effect=exc):
        x=observe("@UVI\n! 1")
    assert x["parse"]["code"]==expected and x["parse"]["detail_code"]==detail
    assert "PRIVATE" not in json.dumps(x)
    if expected=="PARSE_OTHER_DIAGNOSTIC":
        assert x["parse"]["line"] is None and x["parse"]["column"] is None


def test_exception_secret_not_serialized():
    with patch.object(e.UVIParser,"parse_program",side_effect=RuntimeError("PRIVATE_SENTINEL")):
        x=observe("@UVI\n! 1")
    assert x["parse"]=={"code":"PARSE_EXCEPTION","line":None,"column":None,"detail_code":None}
    assert "PRIVATE" not in json.dumps(x)

def test_unknown_source_not_serialized_worker():
    s=runner.bounded_score({}, "@UVI\nPRIVATE_SENTINEL", 10)
    assert s["first_gap"]=="parse" and s["observation"]["parse"]["detail_code"]=="UNKNOWN_STATEMENT"
    assert "PRIVATE" not in json.dumps(s)

def test_format_no_parser_on_reject():
    with patch.object(e.UVIParser,"parse_program",side_effect=AssertionError("not reached")) as parse:
        s=runner.score_worker({}, "```PRIVATE_SENTINEL")
        assert s["first_gap"]=="raw_format"
        parse.assert_not_called()
    assert "PRIVATE" not in json.dumps(s)

def test_bounded_valid_fixture():
    source="""@UVI
DEF Fixture(n) ->
    k = 0
    %% k < n ->
        k = k + 1
    _retour = k
CALL Fixture(2) -> r
! r
CALL Fixture(4) -> r
! r
"""
    case={"function":"Fixture","params":["n"],
          "visible":[{"args":[2],"expected":2},{"args":[4],"expected":4}],
          "probes":[{"args":[0],"expected":0},{"args":[1],"expected":1},{"args":[3],"expected":3}]}
    s=runner.bounded_score(case,source,15)
    assert s["vm_faithful_dev"] is True and s["observation"]["parse"]["code"]=="PARSE_OK"
    assert s["full_compliance"] is None

def test_observation_survives_structure_rejection():
    case={"function":"Fixture","params":["n"],"visible":[],"probes":[]}
    s=runner.score_worker(case,"@UVI\n! 1")
    assert s["parse"] is True and s["structural_scope"] is False
    assert s["observation"]["parse"]["code"]=="PARSE_OK"

def test_missing_final_approval_does_not_open_lot_or_start_model():
    with patch.object(runner,"local_server",side_effect=AssertionError("model forbidden")) as srv, patch.object(runner,"load_and_validate",side_effect=AssertionError("lot forbidden")) as lot:
        with pytest.raises(ValueError,match="final_approval_required"):
            runner.run(SimpleNamespace())
        srv.assert_not_called();lot.assert_not_called()

def test_literal_gate_equivalence():
    for source,_ in FORMAT_FIXTURES:
        try:
            old=len(source.encode())<=8192 and source.startswith("@UVI\n") and "```" not in source
        except UnicodeError:
            old=False
        assert (format_code(source)=="FORMAT_OK")==old

def test_all_allowlisted_codes_covered():
    seen_parse={x[1] for x in PARSER_FIXTURES}|{"INDENT_DEPTH","PARSE_OTHER_DIAGNOSTIC","PARSE_EXCEPTION","PARSE_NOT_EVALUATED"}
    assert seen_parse==PARSE_CODES
    assert {x[1] for x in FORMAT_FIXTURES}==FORMAT_CODES
    assert {x[4] for x in PARSER_FIXTURES if x[4]}|{"UNEXPECTED_CHARACTER"}==DETAIL_CODES
