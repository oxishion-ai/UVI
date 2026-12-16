from shion_native.data import evaluate, make_prompt


def test_same_console_trace_does_not_replace_required_state_or_structure():
    p=make_prompt("generate","Stocke 7 dans b puis affiche 4.")
    rows=[{"task":"generate","prompt":p,"output":["4"],
           "expected_state":{"b":7},"requires_counts":{"AssignNode":1}}]
    assert evaluate(rows,lambda _:'@UVI\nb = 7\n! 4')["generate"]["passed"]==1
    assert evaluate(rows,lambda _:'@UVI\n! 4')["generate"]["passed"]==0
    assert evaluate(rows,lambda _:'@UVI\nb = 7\nb = 7\n! 4')["generate"]["passed"]==0
