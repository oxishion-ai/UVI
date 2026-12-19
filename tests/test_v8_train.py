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


def test_exact_resume_refuses_legacy_state_without_fingerprint(
        tmp_path):
    import numpy as np
    from shion.config import MICRO
    from shion.model import init_params
    from shion.train import OffloadedAdam, _load_training_state
    from dataclasses import replace
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True,
                  tokenizer="bpe", tokenizer_merges_sha256="abc")
    rng = np.random.default_rng(0)
    params = init_params(cfg, rng)
    opt = OffloadedAdam({k: v.shape for k, v in params.items()},
                        str(tmp_path / "opt"), lr=1e-3)
    meta = {"name": cfg.name, "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model, "n_layer": cfg.n_layer,
            "use_rope": True, "tokenizer": "bpe",
            "tokenizer_merges_sha256": "abc"}
    arrays = {"step": np.array([7]), "opt_t": np.array([3]),
              "meta_json": np.array([json.dumps(meta)])}
    for name, arr in params.items():
        arrays["param::" + name] = np.asarray(arr, dtype=np.float32)
        arrays["m::" + name] = np.zeros_like(
            np.asarray(arr, dtype=np.float32))
        arrays["v::" + name] = np.zeros_like(
            np.asarray(arr, dtype=np.float32))
    state = tmp_path / "training_state.npz"
    np.savez(str(state), **arrays)
    with pytest.raises(ValueError, match="exact refusée"):
        _load_training_state(str(state), params, opt, cfg,
                             resume_mode="exact",
                             dataset_sha256="deadbeef")
    step = _load_training_state(str(state), params, opt, cfg,
                                resume_mode="phase",
                                dataset_sha256="deadbeef")
    assert step == 7
