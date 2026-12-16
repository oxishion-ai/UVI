from shion_native.constrained import PlanConstraint


def test_partial_real_parser_uses_scratch_without_leaking_it():
    c = PlanConstraint()
    assert c.accepts(b"IF 1\n")
    assert not c.finish(b"IF 1\n")
    assert not c.accepts(b"IF 1\nEND")
    assert not c.accepts(b"IF 1\nELSE")
    assert c.accepts(b"IF 1\nOUT 2\nELSE\n")
    assert not c.accepts(b"IF 1\nOUT 2\nELSE\nEND")
    complete = b"IF 1\nOUT 2\nELSE\nOUT 3\nEND"
    assert c.accepts(complete)
    assert c.finish(complete) == complete.decode()


def test_incremental_parser_masks_bad_order_expression_and_indent():
    c = PlanConstraint()
    for proposed in (b"END", b"ELSE", b"  OUT 5", b"OUT 2 +\n", b"REP 3\n\n",
                     b"OUT x.__class__\n", b"OUT 2\t", b"OUT 1\nADMIN"):
        assert not c.accepts(proposed), proposed
        assert not c.finish(proposed), proposed


def test_bound_numbers_and_utf8_require_valid_completion():
    c = PlanConstraint({"NUMREF00": "42"})
    assert c.accepts(b"OUT NUMREF00\n")
    assert c.finish(b"OUT NUMREF00") == "OUT 42"
    assert not c.accepts(b"OUT NUMREF01\n")
    assert not c.finish(b"OUT NUMREF01")
    assert c.accepts(b'OUT "\xc3')
    assert not c.finish(b'OUT "\xc3')
    assert not c.accepts(b"\xc3")
    assert c.finish('OUT "été"'.encode()) == 'OUT "été"'
