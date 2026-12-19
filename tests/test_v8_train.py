"""Lanceur v8 : garde-fous Ylan PR #12 (6422481057)."""
import argparse
import json

import pytest

from shion_data.v8_train import group_split, preflight


def _args(tmp_path, **kw):
    base = dict(count=120, epochs=2.0, lr=2e-4,
                out=str(tmp_path / "out"),
                resume=str(tmp_path / "absent.npz"),
                resume_mode="phase",
                merges=str(tmp_path / "absent_merges.json"),
                dev_baseline=str(tmp_path / "absent_baseline.json"))
    base.update(kw)
    return argparse.Namespace(**base)


def test_group_split_never_shares_groups():
    records = [{"contrast_group": "g%d" % (i // 3), "i": i}
               for i in range(90)]
    train_records, val = group_split(records, val_fraction=0.1)
    assert train_records and val
    assert not ({r["contrast_group"] for r in train_records}
                & {r["contrast_group"] for r in val})
    assert len(train_records) + len(val) == 90


def test_preflight_refuses_without_dev_baseline(tmp_path):
    with pytest.raises(ValueError, match="introuvable"):
        preflight(_args(tmp_path))


def test_preflight_refuses_baseline_without_ast(tmp_path):
    baseline = tmp_path / "dev_baseline.json"
    baseline.write_text(json.dumps({"results": {
        "v5_reference_T0.2": {"parse": 60},
        "greedy": {"parse": 56}}}), encoding="utf-8")
    resume = tmp_path / "state.npz"
    resume.write_bytes(b"x")
    merges = tmp_path / "merges.json"
    merges.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="AST"):
        preflight(_args(tmp_path, dev_baseline=str(baseline),
                        resume=str(resume), merges=str(merges)))


def test_core_train_resume_modes_are_validated_ones():
    """Le coeur shion/train.py est celui validé PR #11 : reprise
    exacte par défaut, phase déclarée pour v5 -> v8. Le lanceur v8
    ne modifie pas le coeur."""
    import inspect
    from shion.train import train
    sig = inspect.signature(train)
    assert sig.parameters["resume_mode"].default == "exact"
    import shion_data.v8_train as v8
    src = inspect.getsource(v8.main)
    assert 'default="phase"' in src


def test_exact_remainder_transmits_reliquat_not_phase(tmp_path):
    import numpy as np
    from shion_data.v8_train import exact_remainder
    state = tmp_path / "state.npz"
    meta = {"config": {}, "run": {"planned_total_steps": 16}}
    np.savez(state, step=np.array([4]),
             meta_json=np.array([json.dumps(meta)]))
    assert exact_remainder(str(state)) == 12
    meta["run"]["planned_total_steps"] = 4
    np.savez(state, step=np.array([4]),
             meta_json=np.array([json.dumps(meta)]))
    with pytest.raises(ValueError, match="reliquat"):
        exact_remainder(str(state))
