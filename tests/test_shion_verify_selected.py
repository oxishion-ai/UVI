"""Explicit UVI selection reaches only the existing isolated VM."""
import sys

import pytest

from shion_gpu import verify_selected as verify


@pytest.mark.parametrize(("selection", "status"), [
    ([], "missing"),
    (["@UVI\n! 4", "@UVI\n! 9"], "ambiguous"),
    (["! 8"], "header"),
    ([None], "budget"),
    (["@UVI\n" + " " * 2500], "budget"),
    (["@UVI\n~ True ->\n! 8"], "syntax"),
    (["@UVI\n&save brouillon -> \"ne pas écrire\""], "capability_refused"),
])
def test_preflight_refuses_without_calling_the_vm(monkeypatch, selection, status):
    def never(_):
        pytest.fail("L'entrée refusée ne doit pas atteindre la VM")
    monkeypatch.setattr(verify, "run_isolated", never)
    result = verify.verify_selected(selection)
    assert result.status == status
    assert verify.render(result)
    if status == "syntax":
        assert type(result.line) is int and result.line >= 1


def test_a_string_is_not_a_valid_selection():
    with pytest.raises(TypeError):
        verify.verify_selected("@UVI\n! 8")


def test_unbounded_iterable_is_not_read_past_two():
    def selection():
        yield "@UVI\n! 16"
        yield "@UVI\n! 19"
        pytest.fail("Au plus deux références de sélection doivent être lues")
    assert verify.verify_selected(selection()).status == "ambiguous"


@pytest.mark.parametrize(("source", "status", "outputs"), [
    ("@UVI\r\n! 44\r\n! \"rose\"", "verified", ("44", "rose")),
    ("@UVI\nrepere = 5", "verified", ()),
    ("@UVI\n! 19\n! 2 / 0", "runtime", ("19",)),
    ("@UVI\n% 16 ->\n    ! 2", "trace_budget", ()),
])
def test_verification_on_the_declared_platform(source, status, outputs):
    result = verify.verify_selected([source])
    if sys.platform != "linux" or getattr(sys, "frozen", False):
        assert result.status == "unavailable"
        assert not result.outputs
        return
    assert result.status == status
    assert result.outputs == outputs
    if status == "runtime":
        assert result.code == "DIVISION_BY_ZERO"
    if result.outputs and status == "verified":
        assert verify.render(result) == "\n".join(outputs)


def test_reports_unavailable_without_fabricating_output(monkeypatch):
    def unavailable(_):
        raise ValueError("VM unavailable")
    monkeypatch.setattr(verify, "run_isolated", unavailable)
    result = verify.verify_selected(["@UVI\n! 1"])
    assert result.status == "unavailable" and not result.outputs
