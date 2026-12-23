"""Model-free checks of grammar preview and independent UVI execution."""
import hashlib
import json

import pytest

from conftest import U
from shion_data.def_while_grammar_prep import GRAMMAR_PATH, prepare_constraint
from shion_data.def_while_grammar_fixtures import VALID, INVALID


def test_preview_is_inert_and_pinned():
    result = prepare_constraint()
    assert result["generation_authorized"] is False
    assert result["mode"] == "preparation_only"
    assert set(result["candidate_fields"]) == {"grammar"}
    assert result["grammar_sha256"] == hashlib.sha256(GRAMMAR_PATH.read_bytes()).hexdigest()
    assert json.loads(json.dumps(result)) == result
    assert "root ::= " in result["candidate_fields"]["grammar"]
    for witness in VALID:
        assert witness.script not in result["candidate_fields"]["grammar"]
        assert witness.label not in result["candidate_fields"]["grammar"]


@pytest.mark.parametrize("witness", VALID, ids=lambda witness: witness.label)
def test_independent_execution(witness):
    source = witness.script.splitlines()
    host = U.HeadlessHost()
    engine = U.UVIEngine(host, U.InMemoryVFS())
    engine.run_sequence(source)
    vm = U.compile_and_run(source, U.UVIParser(U.UVILexer()),
                           U.UVIBytecodeCompilerV2(), vfs=U.InMemoryVFS())
    assert not host.erreurs
    assert not vm.trapped
    assert tuple(host.sortie) == witness.output
    assert tuple(str(x) for x in vm.output) == witness.output
    assert engine.memoire == vm.variables


def test_fixtures_not_same_text():
    assert len({w.script for w in VALID} | set(INVALID.values())) == len(VALID) + len(INVALID)


def test_grammar_is_not_a_semantic_or_complete_parser_check():
    from shion_data.def_while_grammar_fixtures import LIMITS
    from shion_data.def_while_observability import observe
    duplicate = observe(LIMITS["duplicate_parameter"])
    assert duplicate["parse"]["detail_code"] == "DEF_PARAM_DUPLICATE"
    wrong = LIMITS["wrong_arithmetic"]
    assert observe(wrong)["parse"]["code"] == "PARSE_OK"
    vm = U.compile_and_run(wrong.splitlines(), U.UVIParser(U.UVILexer()),
                           U.UVIBytecodeCompilerV2(), vfs=U.InMemoryVFS())
    assert tuple(str(x) for x in vm.output) != VALID[0].output
