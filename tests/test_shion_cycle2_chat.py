from shion_native.cycle2_chat import external_rows, training_rows
from shion_native.data import evaluate


def test_cycle2_dialogue_groups_and_reference_answers():
    train, external = training_rows(), external_rows()
    assert len(train) >= 400 and len(external) >= 12
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in external)
    assert {r["prompt"] for r in train}.isdisjoint(r["prompt"] for r in external)
    assert sum(r["turns"] > 1 for r in train) >= 60
    assert sum(r["origin"] == "cycle2-deterministic-train" for r in train) >= 300
    assert all(r["turns"] >= 5 and r["clues"] and r["check"] for r in external)
    answers = {r["prompt"]: r["answer"] for r in external}
    assert evaluate(external, answers.__getitem__)["chat"]["passed"] == len(external)
    assert evaluate(external, lambda _: "Bonjour.")["chat"]["passed"] == 0
