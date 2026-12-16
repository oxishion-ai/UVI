from shion_native import cycle2_code, cycle3_code, cycle4_code
from shion_native.data import _nodes, parse_source
from shion_native.plan import lower_plan


def test_cycle4_plan_corpus_shape_and_frozen_source_boundaries():
    training = cycle4_code.training_rows()
    external = cycle4_code.external_rows()
    assert len(training) == 1024
    assert len(external) == 12
    assert training == cycle4_code.training_rows()
    assert external == cycle4_code.external_rows()
    previous_frozen = cycle2_code.external_rows() + cycle3_code.external_rows()
    assert {r["source"] for r in training + external}.isdisjoint(r["answer"] for r in previous_frozen)
    assert {r["prompt"] for r in training + external}.isdisjoint(r["prompt"] for r in previous_frozen)
    for field in ("prompt", "answer", "source", "group"):
        assert {r[field] for r in training}.isdisjoint(r[field] for r in external)
    for row in training + external:
        assert row["task"] == "plan"
        assert lower_plan(row["answer"]) == row["source"]
        parsed = {type(node).__name__ for node in _nodes(parse_source(row["source"]))}
        assert set(row["requires"]) <= parsed
