"""Tests du rescorage v6 (protocole Ylan 7853782208)."""
from shion_data.v6_rescore import aggregate, coverage_tasks


def _result(**kw):
    base = {"category": "composed_instructions", "parse": True,
            "run": True, "output_match": False, "vm_faithful": False,
            "passed": False, "structural_compliance": None,
            "variant_output_match": None, "final_state_checked": 0,
            "final_state_match": None, "state_preserved": None,
            "vm_state_preserved": None}
    base.update(kw)
    return base


def test_aggregate_structural_and_discrepancies():
    results = [
        _result(structural_compliance=False),
        _result(structural_compliance=True, output_match=True,
                vm_faithful=True, passed=True),
        _result(category="state_conservation",
                structural_compliance=False,
                final_state_checked=3, final_state_match=False,
                variant_output_match=False),
        _result(parse=False, run=False),
        _result(run=False),
    ]
    agg = aggregate(results)
    assert agg["totals"]["n"] == 5
    assert agg["totals"]["vm_faithful"] == 1
    assert agg["totals"]["structural_required"] == 3
    assert agg["totals"]["structural_compliant"] == 1
    d = agg["discrepancies"]
    assert d["construct_missing"] == 2
    assert d["output_mismatch_run_ok"] == 2
    assert d["variant_output_mismatch"] == 1
    assert d["state_checked"] == 1
    assert d["state_mismatch"] == 1
    assert d["parse_fail"] == 1
    assert d["run_fail_after_parse"] == 1


def test_coverage_tasks_apart_from_used_ids():
    tasks = [{"id": "%s-%d" % (cat, i), "category": cat}
             for cat in ("a_cat", "b_cat", "c_cat")
             for i in range(4)]
    used = {"a_cat-0", "b_cat-0", "c_cat-0"}
    extra = coverage_tasks(tasks, used, 6)
    assert len(extra) == 6
    assert not {t["id"] for t in extra} & used
    assert [t["id"] for t in extra] == [
        "a_cat-1", "b_cat-1", "c_cat-1",
        "a_cat-2", "b_cat-2", "c_cat-2"]
