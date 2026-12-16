from types import SimpleNamespace

import pytest

from shion_native import cycle7_decode as mod


def test_bad_variable_real_vm_rejects_but_alternate_is_admitted():
    guide = mod.AdmittingConstraint(max_executions=2)
    assert guide.accepts(b"OUT absent + 1")
    assert guide.finish(b"OUT absent + 1") == ""
    assert guide.finish(b"OUT 4") == "OUT 4"
    assert guide.stats.trapped == 1
    assert guide.stats.admitted == 1


def test_execution_cap_dedup_and_prefixes_do_not_execute(monkeypatch):
    seen = []
    def vm(source):
        seen.append(source)
        return SimpleNamespace(trapped=None)
    monkeypatch.setattr(mod, "run_isolated", vm)
    guide = mod.AdmittingConstraint(max_executions=1)
    assert guide.accepts(b"IF 1\n")
    for bad in (b"IF 1\n", b"MODULE test", b"@admin", b"IO.WRITE port"):
        assert not guide.finish(bad)
    assert not seen
    assert guide.finish(b"OUT 4") == "OUT 4"
    assert guide.finish(b"OUT 4\n") == "OUT 4"
    assert not guide.finish(b"OUT 5")
    assert len(seen) == guide.stats.executed == 1
    assert guide.stats.cache_hits == guide.stats.budget_refused == 1


def test_isolated_vm_failure_never_falls_back(monkeypatch):
    def failed(_source):
        raise ValueError("plateforme non supportée")
    monkeypatch.setattr(mod, "run_isolated", failed)
    guide = mod.AdmittingConstraint()
    assert not guide.finish(b"OUT 2")
    assert not guide.finish(b"OUT 2")
    assert guide.stats.executed == guide.stats.refused == guide.stats.cache_hits == 1
    with pytest.raises(ValueError):
        mod.AdmittingConstraint(max_executions=9)


def test_beam_returns_valid_lower_probability_branch():
    from shion_native.plan_search import _search
    answers = {(): [(4,-0.1),(5,-1.0)], (4,): [(3,-0.1)], (5,): [(3,-0.1)]}
    guide = mod.AdmittingConstraint(max_executions=2)
    result = _search(guide, lambda keys, cache, n: (answers.get(keys, []), None),
                     (b"OUT introuvable + 1", b"OUT 9"), eos=3, base=4, max_tokens=5,
                     beam_width=2, max_forwards=5, branch_width=2, candidate_limit=4)
    assert result.plan == "OUT 9"
    assert guide.stats.executed == 2
