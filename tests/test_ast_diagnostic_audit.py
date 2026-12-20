"""Reproduce the two reported AST symptoms and scorer false positives."""
import ast
import re

import uvi_engine as U
from shion_data.dev_evaluator import extract_code
from shion_data.loop_failure_diagnostic_panel import generate_panel as loops
from shion_data.qwen_micro_comparison_evaluator import score
from shion_data.synthetic import verify_code
from shion_data.triplet_diagnostic_panel import generate_panel as triplet, score_triplet
from shion_gpu.python_bridge import translate


def _parse(code):
    return U.UVIParser(U.UVILexer()).parse_program(code.splitlines())


def test_bridge_preserves_nested_while_and_both_comparators():
    for op, cls, start, delta in (("<", ast.Lt, 1, 1), (">", ast.Gt, 3, -1)):
        source = (f"def Probe(n):\n    while n {op} 2:\n"
                  f"        n = n + ({delta})\n    return n\n"
                  f"r = Probe({start})\nprint(r)")
        code = translate(source)
        fn = next(n for n in _parse(code) if isinstance(n, U.DefNode))
        loop, result = fn.body
        assert isinstance(loop, U.WhileNode)
        assert len(loop.body) == 1 and isinstance(loop.body[0], U.AssignNode)
        assert result.var == "_retour"
        comparator = ast.parse(loop.condition, mode="eval").body
        assert type(comparator.ops[0]) is cls
        check = verify_code(code, ["2"])
        assert check["run"] and check["vm_agree"] and check["output_match"]


def test_loop_parameter_controls_detect_all_nine_ignored_parameters():
    caught = 0
    for r in loops():
        code = extract_code(r["messages"][2]["content"])
        fn = next(n for n in _parse(code) if isinstance(n, U.DefNode))
        loop = fn.body[1]
        assert isinstance(loop, (U.WhileNode, U.ForNode)) and loop.body
        compare_node = loop if isinstance(loop, U.WhileNode) else loop.body[0]
        comparator = ast.parse(compare_node.condition, mode="eval").body
        assert type(comparator.ops[0]) is (ast.Gt if isinstance(loop, U.WhileNode) else ast.Lt)
        assert score(r, code)["full_compliance"]
        base_args = r["semantic_check"]["base_args"]
        for param, constant in zip(fn.params[1:], base_args[1:]):
            mutant = "\n".join(re.sub(rf"\b{param}\b", str(constant), line)
                               if line.startswith("    ") else line
                               for line in code.splitlines())
            check = verify_code(mutant, r["expected_output"])
            assert check["vm_agree"] and check["output_match"]
            row = score(r, mutant)
            assert not row["semantic_check_passed"] and not row["full_compliance"]
            caught += 1
    assert caught == 9


def test_hard_coded_output_cannot_hide_a_wrong_call():
    caught = 0
    for r in triplet():
        code = extract_code(r["messages"][2]["content"])
        assert score_triplet(r, code)["full_compliance"]
        if r["category"] not in {"call_only", "triplet_combined"}:
            continue
        lines = code.splitlines()
        idx = next(i for i, line in enumerate(lines) if line.startswith("CALL "))
        lines[idx] = re.sub(r"\(\d+,", "(1,", lines[idx], count=1)
        lines[idx + 1] = "! " + r["expected_output"][0]
        row = score_triplet(r, "\n".join(lines))
        assert row["vm_faithful_dev"]
        assert not row["call_form"] and not row["full_compliance"]
        caught += 1
    assert caught == 6


def test_all_nine_audit_variants_are_rejected_for_isolation_only():
    seen = set()
    for r in triplet():
        code = extract_code(r["messages"][2]["content"])
        category = r["category"]
        if category == "assignment_only":
            mutant = code.replace("    _retour = surface",
                                  "    _retour = 0\n    _retour = surface", 1)
        elif category == "retour_only":
            mutant = code.replace("    _retour = surface",
                                  "    surface = surface + 1\n    _retour = surface - 1", 1)
        elif category == "triplet_combined":
            mutant = re.sub(
                r"    surface = largeur \* hauteur\n    surface = surface \+ (\d+)\n"
                r"    _retour = surface",
                r"    inutile = largeur\n    _retour = largeur * hauteur + \1", code)
        else:
            continue
        assert mutant != code
        assert score_triplet(r, code)["component_isolated"]
        row = score_triplet(r, mutant)
        assert row["vm_faithful_dev"] and row["provided_parts_preserved"]
        assert not row["component_isolated"] and not row["component_diagnostic"]
        assert not row["full_compliance"]
        seen.add(r["id"])
    assert len(seen) == 9


def test_ordered_call_args_reject_all_six_swaps_without_reading_reference():
    seen = set()
    for r in triplet():
        if r["category"] not in {"call_only", "triplet_combined"}:
            continue
        code = extract_code(r["messages"][2]["content"])
        record = {**r, "messages": r["messages"][:2]}
        assert score_triplet(record, code)["full_compliance"]
        swapped = re.sub(r"(CALL \w+\()(\d+), (\d+)(\) -> aire)",
                         r"\1\3, \2\4", code)
        assert swapped != code
        row = score_triplet(record, swapped)
        assert row["vm_faithful_dev"]  # multiplication is commutative
        assert not row["call_form"] and not row["full_compliance"]
        record.pop("expected_call_args")
        assert not score_triplet(record, code)["full_compliance"]
        seen.add(r["id"])
    assert len(seen) == 6


def test_combined_allows_a_live_alias_but_not_overwritten_assignment():
    r = next(r for r in triplet() if r["category"] == "triplet_combined")
    code = extract_code(r["messages"][2]["content"])
    alias = code.replace("    _retour = surface",
                         "    final = surface\n    _retour = final", 1)
    assert score_triplet(r, alias)["full_compliance"]
    dead = code.replace("    surface = largeur", "    surface = 0\n    surface = largeur", 1)
    row = score_triplet(r, dead)
    assert row["vm_faithful_dev"] and not row["component_isolated"]
