"""Porte dev stricte préenregistrée (revue Ylan 6423671788)."""
import pytest

from shion_data.dev_gate import PREREGISTRATION, strict_dev_gate


def _rows(n=60, vm=3, structural=60, run=58, parse=60,
          imposed_ok=10, imposed_n=10, vm_structural_overlap=None):
    rows = []
    overlap = vm if vm_structural_overlap is None \
        else vm_structural_overlap
    for i in range(n):
        rows.append({
            "parse": i < parse,
            "run": i < run,
            "vm_faithful_dev": i < vm,
            # les `overlap` premiers cas VM sont aussi structuraux ;
            # le reste de la structure suit
            "structural_compliance": i < overlap or (
                i >= vm and i - vm < structural - overlap),
            "imposed_name_compliance": (
                i < imposed_ok) if i < imposed_n else None,
        })
    return rows


def test_preregistration_frozen_thresholds():
    assert PREREGISTRATION["min_intersection"] == 4
    assert PREREGISTRATION["min_dev_n"] == 60
    assert PREREGISTRATION["min_imposed_name_n"] == 10


def test_passes_only_when_everything_holds():
    baseline = _rows(vm=3, structural=60, run=58)
    after = _rows(vm=5, structural=60, run=58)
    gate = strict_dev_gate(baseline, after)
    assert gate["passed"] and gate["frozen_opening_allowed"]
    assert gate["after"]["intersection_vm_structural"] == 5


def test_structure_up_vm_down_refused():
    # le cas signalé par Ylan : structure monte, fidélité recule
    baseline = _rows(vm=3, structural=20, run=48, parse=58)
    after = _rows(vm=0, structural=60, run=58)
    gate = strict_dev_gate(baseline, after)
    assert not gate["passed"]
    assert gate["checks"]["vm_not_below"] is False
    assert gate["checks"]["intersection_strictly_up"] is False


def test_vm_up_structure_down_refused():
    baseline = _rows(vm=3, structural=60)
    after = _rows(vm=6, structural=30)
    gate = strict_dev_gate(baseline, after)
    assert not gate["passed"]
    assert gate["checks"]["structural_not_below"] is False


def test_intersection_counts_same_case_not_aggregates():
    # 5 VM et 60 structurels en agrégat, mais aucun cas commun
    baseline = _rows(vm=3, structural=60)
    after = _rows(vm=5, structural=55, vm_structural_overlap=0)
    gate = strict_dev_gate(baseline, after)
    assert gate["after"]["intersection_vm_structural"] == 0
    assert not gate["passed"]


def test_execution_regression_refused():
    baseline = _rows(vm=3, run=58)
    after = _rows(vm=5, run=57)
    gate = strict_dev_gate(baseline, after)
    assert not gate["passed"]
    assert gate["checks"]["run_not_below"] is False


def test_imposed_name_must_be_full():
    baseline = _rows(vm=3)
    after = _rows(vm=5, imposed_ok=9)
    gate = strict_dev_gate(baseline, after)
    assert not gate["passed"]
    assert gate["checks"]["imposed_name_full"] is False


def test_aggregate_only_refused_fail_closed():
    with pytest.raises(ValueError, match="fail-closed"):
        strict_dev_gate([], _rows())
    with pytest.raises(ValueError, match="champ"):
        strict_dev_gate(_rows(), [{"parse": True}] * 60)
