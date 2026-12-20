"""Reproduce the two reported AST symptoms and scorer
false positives (Ylan, branche
ylan/ast-audit-diagnostic-guards @ 3788343, intégré sur
PR #13 avec le feu vert d'Axel du 2026-12-20 ; complémentaire
de la régression native tests/test_indent.py)."""

import ast
import re

import uvi_engine as U
from shion_data.dev_evaluator import extract_code
from shion_data.loop_failure_diagnostic_panel import (
    generate_panel as loops)
from shion_data.qwen_micro_comparison_evaluator import score
from shion_data.synthetic import verify_code
from shion_data.triplet_diagnostic_panel import (
    generate_panel as triplet, score_triplet)
from shion_gpu.python_bridge import translate


def _parse(code):
    return U.UVIParser(U.UVILexer()).parse_program(
        code.splitlines())


def test_bridge_preserves_nested_while_and_both_comparators():
    for op, cls, start, delta in (
            ("<", ast.Lt, 1, 1), (">", ast.Gt, 3, -1)):
        source = (f"def Probe(n):\n    while n {op} 2:\n"
                  f"        n = n + ({delta})\n    return n\n"
                  f"r = Probe({start})\nprint(r)")
        code = translate(source)
        fn = next(n for n in _parse(code)
                  if isinstance(n, U.DefNode))
        loop, result = fn.body
        assert isinstance(loop, U.WhileNode)
        assert len(loop.body) == 1 and isinstance(
            loop.body[0], U.AssignNode)
        assert result.var == "_retour"
        comparator = ast.parse(
            loop.condition, mode="eval").body
        assert type(comparator.ops[0]) is cls
        check = verify_code(code, ["2"])
        assert check["run"] and check["vm_agree"] \
            and check["output_match"]


def test_loop_parameter_controls_detect_all_nine_ignored_parameters():
    caught = 0
    for r in loops():
        code = extract_code(r["messages"][2]["content"])
        fn = next(n for n in _parse(code)
                  if isinstance(n, U.DefNode))
        loop = fn.body[1]
        assert isinstance(loop, (U.WhileNode, U.ForNode)) \
            and loop.body
        compare_node = loop if isinstance(
            loop, U.WhileNode) else loop.body[0]
        comparator = ast.parse(
            compare_node.condition, mode="eval").body
        assert type(comparator.ops[0]) is (
            ast.Gt if isinstance(loop, U.WhileNode) else ast.Lt)
        assert score(r, code)["full_compliance"]
        base_args = r["semantic_check"]["base_args"]
        for param, constant in zip(fn.params[1:],
                                   base_args[1:]):
            mutant = "\n".join(
                re.sub(rf"\b{param}\b", str(constant), line)
                if line.startswith("    ") else line
                for line in code.splitlines())
            check = verify_code(mutant, r["expected_output"])
            assert check["vm_agree"] and check["output_match"]
            row = score(r, mutant)
            assert not row["semantic_check_passed"] \
                and not row["full_compliance"]
            caught += 1
    assert caught == 9


def test_hard_coded_output_cannot_hide_a_wrong_call():
    caught = 0
    for r in triplet():
        code = extract_code(r["messages"][2]["content"])
        assert score_triplet(r, code)["full_compliance"]
        if r["category"] not in {"call_only",
                                 "triplet_combined"}:
            continue
        lines = code.splitlines()
        idx = next(i for i, line in enumerate(lines)
                   if line.startswith("CALL "))
        lines[idx] = re.sub(r"\(\d+,", "(1,", lines[idx],
                            count=1)
        lines[idx + 1] = "! " + r["expected_output"][0]
        row = score_triplet(r, "\n".join(lines))
        assert row["vm_faithful_dev"]
        assert not row["call_form"] \
            and not row["full_compliance"]
        caught += 1
    assert caught == 6
