from shion_native import cycle2_chat, cycle2_code, cycle3_chat, cycle3_code, cycle4_code, cycle4_dialogue
from shion_native.cycle5_data import external_rows, training_rows
from shion_native.data import build_corpus, evaluate


def test_cycle5_gold_disjoint_from_frozen_benchmarks():
    train, external = training_rows(), external_rows()
    frozen = build_corpus()["test"]
    for module in (cycle2_chat, cycle2_code, cycle3_chat, cycle3_code, cycle4_code, cycle4_dialogue):
        frozen += module.external_rows()
    train_prompts = {r["prompt"] for r in train}
    external_prompts = {r["prompt"] for r in external}
    assert len(train) == len(train_prompts) == 360
    assert len(external) == len(external_prompts) == 75
    assert train_prompts.isdisjoint(external_prompts)
    assert (train_prompts | external_prompts).isdisjoint(r["prompt"] for r in frozen)
    gold = {r["prompt"]: r["answer"] for r in external}
    scores = evaluate(external, gold.__getitem__)
    assert len(scores) == 6 and all(s["total"] == s["passed"] for s in scores.values())
