from collections import Counter

from shion_gpu.contrast_scope import _alternative_witness, export, pair_groups
from shion_gpu.corpus import _verify


def test_partition_stays_by_scenario_and_pairs_are_balanced():
    groups=list(pair_groups())
    seen={}
    kinds=Counter()
    for split,(a,b) in groups:
        stem=a["group"].rsplit(":",1)[0]
        assert seen.setdefault(stem,split)==split
        assert a["group"]==b["group"]
        assert a["task"]==b["task"]
        assert a["answer"]!=b["answer"]
        assert a["prompt"]!=b["prompt"]
        kinds[a["contrast"]]+=1
    assert len(seen)==16 and set(seen.values())=={"train","validation"}
    assert set(kinds.values())=={16}


def test_one_complete_scenario_has_vm_witnesses_both_ways():
    for _,pair in list(pair_groups())[:4]:
        for row,other in (pair,pair[::-1]):
            _verify(row)
            assert _alternative_witness(row,other)


def test_exports_pin_splits_and_no_vm_probes_in_user_messages(tmp_path):
    import json
    from hashlib import sha256
    root=tmp_path/"export"
    manifest=export(root)
    assert manifest["train"]["rows"]==104
    assert manifest["validation"]["rows"]==24
    for split in ("train","validation"):
        content=(root/f"{split}.jsonl").read_bytes()
        assert sha256(content).hexdigest()==manifest[split]["sha256"]
        for line in content.splitlines():
            row=json.loads(line)
            assert "behavior_cases" not in row
            assert row["messages"][-1]["role"]=="assistant"
            assert row["supervised_message_indices"]==[len(row["messages"])-1]
