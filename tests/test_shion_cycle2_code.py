from shion_native.cycle2_code import external_rows, training_rows
from shion_native.data import _nodes, parse_source


def test_cycle2_generation_corpus_is_reproducible_and_disjoint():
    training = training_rows()
    external = external_rows()
    assert training == training_rows()
    assert external == external_rows()
    assert len(training) == 1800
    assert len(external) == 8
    for field in ("prompt", "answer", "group"):
        left = {row[field] for row in training}
        right = {row[field] for row in external}
        assert left.isdisjoint(right), field
        if field != "group":
            assert len(left) == len(training)
            assert len(right) == len(external)


def test_cycle2_generation_uses_real_ast_without_host_capabilities():
    required = set()
    for row in training_rows() + external_rows():
        assert row["task"] == "generate"
        assert isinstance(row["output"], list)
        assert all(isinstance(value, str) for value in row["output"])
        assert row["answer"].startswith("@UVI\n")
        nodes = {type(node).__name__ for node in _nodes(parse_source(row["answer"]))}
        assert set(row["requires"]) <= nodes
        assert not nodes.intersection({"AdminBlockNode", "TextIONode", "InputNode", "ModuleNode",
                                       "ImportNode", "ShionNode", "DiskNode"})
        required |= set(row["requires"])
    assert required == {"TabNode", "IfNode", "ForNode", "DefNode", "CallNode", "WhileNode", "StrNode"}
