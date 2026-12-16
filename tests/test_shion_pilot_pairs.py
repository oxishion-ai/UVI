from collections import Counter, defaultdict

from shion_native.pilot_pairs import contrastive_rows
from shion_native.plan_v2 import lower_plan_v2


def test_native_contrasts_are_unique_paired_and_canonically_valid():
    rows = contrastive_rows()
    assert len(rows) == 736
    assert len({r["prompt"] for r in rows}) == len(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
        if row["task"] == "generate":
            assert lower_plan_v2(row["plan_answer"]) == row["answer"]
    assert {len(group) for group in groups.values()} == {2}
    assert set(Counter(r["contrast"] for r in rows)) == {
        "value","order","condition","construct","evidence","quote"}


def test_only_equal_boundary_separates_condition_pair():
    a,b = [r for r in contrastive_rows() if r["group"] == "pilot-contrast:000:condition"]
    matrix = list(zip(a["behavior_cases"],b["behavior_cases"]))
    assert all(x["inputs"] == y["inputs"] for x,y in matrix)
    assert [x["output"] == y["output"] for x,y in matrix] == [True,False,True]
