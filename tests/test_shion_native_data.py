"""The production UVI oracle and corpus need no Torch, network or GPU."""
from itertools import combinations
import sys

import pytest

from shion_native.sandbox import run_isolated
from shion_native.data import (
    build_corpus, evaluate, make_prompt, parse_source, run_pure, write_corpus,
)


def test_grouped_split_and_deterministic_manifest(tmp_path):
    a = build_corpus(scenarios=30)
    b = build_corpus(scenarios=30)
    assert a == b
    for left, right in combinations(a.values(), 2):
        for key in ("group", "prompt"):
            assert {row[key] for row in left}.isdisjoint(row[key] for row in right)
    assert write_corpus(tmp_path / "a", a) == write_corpus(tmp_path / "b", b)
    for split in a:
        assert (tmp_path / "a" / f"{split}.jsonl").read_bytes() == (
            tmp_path / "b" / f"{split}.jsonl").read_bytes()
    origins = {row.get("origin", "").split("#")[0] for row in a["train"]}
    assert "docs/MANUEL_UVI7.md" in origins
    assert "docs/examples/indent.uvi" in origins
    assert "tests/test_equivalence.py" in origins


@pytest.mark.parametrize("source", [
    '@UVI\n~ 0 ->\n    IO.WRITE "journal" -> "texte"',
    '@UVI\n&save "note.txt" -> "exemple"',
    '@UVI\n@admin ->\n    MEM.ALLOC 2 -> zone',
    '@UVI\nMODULE "std:text" -> txt',
    '@UVI\n? nom',
    '@UVI\nSHION.ASK "salut" -> texte',
    '@UVI\n! 2 ** 8',
])
def test_oracle_refuses_non_allowlisted_ast_before_vm(source, monkeypatch):
    nodes = parse_source(source)
    assert nodes  # Valid UVI can nonetheless require denied capabilities.

    def must_not_create_vm(*args, **kwargs):
        pytest.fail("L'AST doit être contrôlé avant de créer la VM")

    monkeypatch.setattr("uvi_engine.UVIVirtualMachine", must_not_create_vm)
    with pytest.raises(ValueError, match="sans capacités"):
        run_pure(source)


def test_pure_vm_limits_and_output():
    result = run_pure("@UVI\n% 3 ->\n    ! 2")
    assert result.trapped is None and result.output == [2] * 3
    result = run_pure("@UVI\n%% 1 ->\n    ! 2")
    assert result.trapped is not None and result.steps <= 351
    with pytest.raises(ValueError, match="budget"):
        run_pure("@UVI\n# " + ("u" * 2500))


def test_authored_solutions_pass_real_oracles_and_bad_outputs_do_not():
    rows = [r for r in build_corpus(scenarios=30)["test"]
            if r.get("origin", "").startswith("test-authored:")]
    answers = {r["prompt"]: r["answer"] for r in rows}
    assert len(rows) == 12
    scores = evaluate(rows, answers.__getitem__)
    assert set(scores) == {"chat", "generate", "explain", "diagnose", "repair", "optimize"}
    for task, tally in scores.items():
        expected = tally["total"]
        if sys.platform != "linux" and task in {"generate", "repair", "optimize"}:
            expected = 0  # Refuse to execute a neural candidate without the process bounds.
        assert tally["passed"] == expected
    assert all(tally["passed"] == 0 for tally in evaluate(rows, lambda _: "Bonjour.").values())


def test_parseable_constant_output_does_not_replace_requested_algorithm():
    row = next(r for r in build_corpus(scenarios=30)["test"]
               if r.get("origin") == "test-authored:randonnée" and r["task"] == "generate")
    score = evaluate([row], lambda _: "@UVI\n! 13")["generate"]
    assert score["total"] == 1 and score["passed"] == 0 and score["parser_valid"] == 1
    assert score.get("vm_completed", 0) == int(sys.platform == "linux")


def test_conversation_history_is_explicit_and_followup_is_last():
    history = (("user", "Je préfère les fonctions."), ("assistant", "C’est noté."))
    assert make_prompt("chat", "Quel exemple ?", history).endswith(
        "Utilisateur : Je préfère les fonctions.\nShion : C’est noté.\nUtilisateur : Quel exemple ?\nShion :"
    )

def test_candidate_process_guards():
    source = '@UVI\n! "OK"'
    if sys.platform == "linux":
        assert run_isolated(source).output == ["OK"]
        with pytest.raises(ValueError):
            run_isolated('@UVI\n@admin ->\n    MEM.ALLOC 2 -> mem')
    else:
        with pytest.raises(ValueError, match="plateforme"):
            run_isolated(source)
