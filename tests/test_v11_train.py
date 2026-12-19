"""Lanceur v11 (revue Ylan 6424635006) : prévol fail-closed.

Le dry-run ne suffit pas : identité v5/tokenizer réels vs baseline,
empreinte panel, empreintes des deux splits, zéro écarté à 384
avec le BPE v5 chargé, budget 1350/675 réellement planifié.
Aucun entraînement dans ces tests (--preflight-only).
"""
import argparse
import json
import os
import shutil

import pytest

from shion_data import v11_train

CKPT = os.path.expanduser("~/workspace/runs/track-b-v5-micro")
BASELINE = os.path.expanduser(
    "~/workspace/runs/track-b-v10-dev/"
    "baseline_v5_manifest71f36896.json")
REAL = os.path.isfile(os.path.join(CKPT, "training_state.npz")) \
    and os.path.isfile(BASELINE)


def _args(**over):
    base = dict(out="/tmp/v11-test-out", checkpoint_dir=CKPT,
                resume=os.path.join(CKPT, "training_state.npz"),
                resume_mode="phase",
                merges=os.path.join(CKPT, "bpe_merges.json"),
                baseline=BASELINE, preflight_only=True)
    base.update(over)
    return argparse.Namespace(**base)


def test_launcher_constants_match_plan_384():
    assert v11_train.SEQ_LEN == 384  # pas le 256 du lanceur v9
    assert (v11_train.BATCH_SIZE, v11_train.ACCUMULATION,
            v11_train.EPOCHS, v11_train.LR_PEAK) == (4, 2, 2.0, 2e-4)


@pytest.mark.skipif(not REAL, reason="checkpoint v5/baseline absents")
def test_preflight_real_v5_identity_splits_budget_zero_discarded():
    checked = v11_train.preflight(_args())
    assert checked["checkpoint_identity"]["weight_files"] == 116
    assert checked["panel_manifest_sha256"] == \
        v11_train.PANEL_MANIFEST_SHA256
    assert checked["lengths"]["train"]["skipped_too_long"] == 0
    assert checked["lengths"]["val"]["skipped_too_long"] == 0
    assert checked["lengths"]["train"]["kept"] == 2700
    assert checked["lengths"]["val"]["kept"] == 300
    assert checked["plan"]["micro_steps"] == 1350
    assert checked["plan"]["optimizer_steps"] == 675
    assert checked["plan"]["records_seen"] == 5400
    assert checked["plan"]["records_seen_exact"] is True
    for split in ("train", "val"):
        assert set(checked["split_hashes"][split]) == {
            "prompt_sha256", "code_sha256",
            "expected_output_sha256", "normalized_code_sha256",
            "normalized_prompt_sha256"}
    assert checked["split_hashes"]["train"] != \
        checked["split_hashes"]["val"]


@pytest.mark.skipif(not REAL, reason="checkpoint v5/baseline absents")
def test_preflight_refuses_committed_merges_copy(tmp_path):
    # Le dry-run mesurait avec les fusions commitées : refusé ici,
    # seul le tokenizer du dossier v5 fait foi.
    other = tmp_path / "bpe_merges.json"
    shutil.copy(os.path.join(CKPT, "bpe_merges.json"), other)
    with pytest.raises(ValueError, match="tokenizer du checkpoint"):
        v11_train.preflight(_args(merges=str(other)))


@pytest.mark.skipif(not REAL, reason="checkpoint v5/baseline absents")
def test_preflight_refuses_tampered_baseline_identity(tmp_path):
    with open(BASELINE, encoding="utf-8") as handle:
        baseline = json.load(handle)
    baseline["identity"]["checkpoint_identity"]["weights_sha256"] = \
        "0" * 64
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="identité checkpoint"):
        v11_train.preflight(_args(baseline=str(path)))


@pytest.mark.skipif(not REAL, reason="checkpoint v5/baseline absents")
def test_preflight_refuses_wrong_panel_anchor(tmp_path):
    with open(BASELINE, encoding="utf-8") as handle:
        baseline = json.load(handle)
    baseline["identity"]["manifest_sha256"] = "0" * 64
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="manifeste panel"):
        v11_train.preflight(_args(baseline=str(path)))
