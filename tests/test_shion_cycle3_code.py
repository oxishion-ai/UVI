from shion_native import cycle2_code, cycle3_code
from shion_native.data import _nodes, parse_source


def test_cycle3_code_generation_oracles_reproducible_and_unseen():
    train = cycle3_code.training_rows()
    external = cycle3_code.external_rows()
    assert len(train) == 1024
    assert len(external) == 11
    assert train == cycle3_code.training_rows()
    assert external == cycle3_code.external_rows()
    for key in ("group", "prompt", "answer"):
        assert {r[key] for r in train}.isdisjoint(r[key] for r in external)
        assert {r[key] for r in train + external}.isdisjoint(
            r[key] for r in cycle2_code.external_rows())
    for key in ("prompt", "answer"):
        assert len({r[key] for r in train + external}) == len(train) + len(external)
    for row in train + external:
        assert row["task"] == "generate"
        assert all(isinstance(value, str) for value in row["output"])
        nodes = {type(node).__name__ for node in _nodes(parse_source(row["answer"]))}
        assert set(row["requires"]) <= nodes
        assert len(row["requires"]) >= 1
        assert nodes.isdisjoint({"AdminBlockNode", "TextIONode", "InputNode", "ModuleNode",
                                 "ImportNode", "ShionNode", "DiskNode"})
