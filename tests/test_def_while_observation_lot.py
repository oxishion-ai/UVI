"""Public synthetic schema tests; no private lot, server or model."""
import copy
import pytest
from shion_data.def_while_diagnostic_runner import validate_observation_lot, run

def fixture():
    cases=[]
    for i in range(4):
        cases.append(dict(id=f"dummy{i}",family="synthetic",function=f"F{i}",params=["n"],
                          instruction="Synthetic schema test only.",
                          visible=[dict(args=[2],expected=2),dict(args=[3],expected=3)],
                          probes=[dict(args=[0],expected=0),dict(args=[1],expected=1),
                                  dict(args=[4],expected=4),dict(args=[5],expected=5)]))
    return dict(schema=1,lot_id="def-while-observation-fixture",cases=cases)

def test_new_namespace():
    lot=fixture()
    assert validate_observation_lot(lot) is lot

@pytest.mark.parametrize("old",["def-while-fresh-dec22","", "def-while-observation-", "def-while-observation-fixture/unsafe",None])
def test_reject_retired_or_malformed_id(old):
    lot=fixture(); lot["lot_id"]=old
    with pytest.raises(ValueError,match="lot_id"): validate_observation_lot(lot)

def test_reject_boolean_schema():
    lot=fixture(); lot["schema"]=True
    with pytest.raises(ValueError,match="lot_id"): validate_observation_lot(lot)

def test_reject_duplicate_cases():
    lot=fixture(); lot["cases"][1]=copy.deepcopy(lot["cases"][0])
    with pytest.raises(ValueError,match="duplicate_or_invalid_id"): validate_observation_lot(lot)

def test_reject_nondiscriminating_parameter():
    lot=fixture()
    for row in lot["cases"][0]["probes"]:
        row["expected"]=0
    with pytest.raises(ValueError,match="missing_discriminating_parameter_control"): validate_observation_lot(lot)

def test_preparation_lock_precedes_args_access():
    with pytest.raises(ValueError,match="observability_preparation_only"): run(None)
