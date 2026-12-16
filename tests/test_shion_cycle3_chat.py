from shion_native.cycle2_chat import external_rows as earlier_external
from shion_native.cycle3_chat import external_rows, training_rows
from shion_native.data import evaluate


def test_cycle3_rows_and_oracle():
    train, test = training_rows(), external_rows()
    assert len(train) >= 400 and len(test) == 12
    assert len({r["prompt"] for r in train}) == len(train)
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in test)
    assert {r["prompt"] for r in train}.isdisjoint(r["prompt"] for r in test + earlier_external())
    assert {r["prompt"] for r in test}.isdisjoint(r["prompt"] for r in earlier_external())
    assert all(r["turns"] == 5 and r["clues"] and r["forbidden"] for r in test)
    assert all(all(x.casefold() not in r["answer"].casefold() for x in r["forbidden"]) for r in test)
    answers = {r["prompt"]: r["answer"] for r in test}
    assert evaluate(test, answers.__getitem__)["chat"]["passed"] == len(test)
    assert evaluate(test, lambda _: "")["chat"]["passed"] == 0
