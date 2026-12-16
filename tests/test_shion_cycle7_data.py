from collections import Counter

from shion_native.cycle7_data import external_rows, training_rows
from shion_native.data import evaluate


def test_cycle7_gold_groups_and_overlap():
    train, external = training_rows(), external_rows()
    assert len({r["prompt"] for r in train}) == len(train)
    assert len({r["prompt"] for r in external}) == len(external)
    assert Counter(r["task"] for r in external) == {"generate": 30, "chat": 30}
    assert all(len({r["group"] for r in external if r["task"] == task}) == 10
               for task in ("generate", "chat"))
    for key in ("group", "prompt"):
        assert {r[key] for r in train}.isdisjoint(r[key] for r in external)
    assert {r["answer"] for r in train if r["task"] == "generate"}.isdisjoint(
        r["answer"] for r in external if r["task"] == "generate")
    gold = {r["prompt"]: r["answer"] for r in external}
    assert all(t["passed"] == t["total"] for t in evaluate(external, gold.__getitem__).values())
