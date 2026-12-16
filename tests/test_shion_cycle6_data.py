from collections import Counter

from shion_native import cycle5_data, cycle6_data
from shion_native.data import evaluate


def test_cycle6_split_and_gold():
    train, external = cycle6_data.training_rows(), cycle6_data.external_rows()
    earlier = cycle5_data.external_rows()
    assert len(train) >= 500
    assert Counter(row["task"] for row in external) == {"generate": 36, "chat": 36}
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in external)
    for task in ("generate", "chat"):
        assert len({r["group"] for r in external if r["task"] == task}) == 12

    train_prompts = {r["prompt"] for r in train}
    external_prompts = {r["prompt"] for r in external}
    assert len(train_prompts) == len(train) and len(external_prompts) == len(external)
    assert train_prompts.isdisjoint(external_prompts)
    assert (train_prompts | external_prompts).isdisjoint(r["prompt"] for r in earlier)
    assert {r["answer"] for r in train if r["task"] == "generate"}.isdisjoint(
        r["answer"] for r in external + earlier if r["task"] == "generate"
    )
    gold = {r["prompt"]: r["answer"] for r in external}
    scores = evaluate(external, gold.__getitem__)
    assert all(x["passed"] == x["total"] for x in scores.values())
    assert evaluate(external, lambda _: "")["chat"]["passed"] == 0
