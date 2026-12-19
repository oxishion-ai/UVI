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


# --- Fixtures publiques (Ylan 6424671402) : aucun checkpoint réel
# requis, refus vérifiés dans un checkout frais. ---

def _synthetic_baseline():
    """Rapport synthétique conforme à la référence figée."""
    from shion_data.dev_evaluator import load_anchor
    manifest = load_anchor()["manifest"]
    rows = []
    # Reproduit l'agrégat de référence par catégorie.
    for case in manifest["cases"]:
        cat = case["family"].split("/")[-1]
        rows.append({"id": case["id"], "category": cat,
                     "parse": False, "run": False,
                     "protected_state_preserved": True,
                     "vm_faithful_dev": False,
                     "structural_compliance": False,
                     "imposed_name_compliance":
                         False if case["imposed_name_applicable"]
                         else None})
    for cat, expected in \
            v11_train.EXPECTED_BASELINE_BY_CATEGORY.items():
        cat_rows = [r for r in rows if r["category"] == cat]
        for i in range(expected["parse"]):
            cat_rows[i]["parse"] = True
        for i in range(expected["run"]):
            cat_rows[i]["run"] = True
        for i in range(expected["structural_compliance"]):
            cat_rows[i]["structural_compliance"] = True
    return {"manifest": manifest, "rows": rows}, manifest


def test_public_baseline_report_exact_aggregate_ok():
    baseline, manifest = _synthetic_baseline()
    aggregate = v11_train.validate_baseline_report(baseline, manifest)
    assert aggregate == v11_train.EXPECTED_BASELINE_AGGREGATE


def test_public_baseline_duplicated_ids_refused():
    baseline, manifest = _synthetic_baseline()
    baseline["rows"] = [dict(baseline["rows"][0]) for _ in range(90)]
    with pytest.raises(ValueError, match="IDs baseline"):
        v11_train.validate_baseline_report(baseline, manifest)


def test_public_baseline_tampered_aggregate_refused():
    baseline, manifest = _synthetic_baseline()
    row = next(r for r in baseline["rows"] if not r["parse"])
    row["parse"] = True
    with pytest.raises(ValueError, match="agrégat baseline"):
        v11_train.validate_baseline_report(baseline, manifest)


def _synthetic_export(tmp_path):
    """Mini export + état NPZ lié, parité de production incluse."""
    import numpy as np

    from shion.quantization import quantize
    rng = np.random.default_rng(0)
    meta = {"name": "synthetic", "vocab_size": 8, "d_model": 4,
            "n_layer": 1, "use_rope": True, "d_ff": 8,
            "quant_bits": 4, "quant_group": 64,
            "tokenizer": "bpe",
            "tokenizer_merges_sha256": "f" * 64}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    tensors = v11_train._expected_tensors(meta)
    arrays = {"step": np.array([7]), "opt_t": np.array([3])}
    for name, shape in tensors.items():
        param = rng.normal(size=shape).astype(np.float32)
        arrays["param::" + name] = param
        arrays["m::" + name] = np.zeros(shape, np.float32)
        arrays["v::" + name] = np.zeros(shape, np.float32)
        if name == "final_norm":
            np.save(tmp_path / "final_norm.npy", param)
        elif name == "embed" or name.rsplit(".", 1)[-1] in (
                "attn_wq", "attn_wk", "attn_wv", "attn_wo",
                "mlp_win", "mlp_wout"):
            if name == "embed":
                prefix = tmp_path / "embed"
            else:
                layer = tmp_path / "layer_000"
                layer.mkdir(exist_ok=True)
                prefix = layer / name.split(".")[2]
            qt = quantize(param, 4, 64)
            np.save(str(prefix) + ".packed.npy", qt.packed)
            np.save(str(prefix) + ".scales.npy", qt.scales)
        else:
            layer = tmp_path / "layer_000"
            layer.mkdir(exist_ok=True)
            np.save(layer / (name.split(".")[2] + ".npy"), param)
    flat = {"name": "synthetic", "vocab_size": 8, "d_model": 4,
            "n_layer": 1, "use_rope": True, "tokenizer": "bpe",
            "tokenizer_merges_sha256": "f" * 64,
            "batch_size": 4, "completion_only": True}
    arrays["meta_json"] = np.array([json.dumps(flat)])
    state = tmp_path / "training_state.npz"
    np.savez(state, **arrays)
    return state, arrays


def test_public_bound_state_ok(tmp_path):
    state, _ = _synthetic_export(tmp_path)
    binding = v11_train.validate_training_state(
        str(state), str(tmp_path), "f" * 64,
        expected_sha256=v11_train._sha256_file(str(state)),
        expected_step=7, expected_opt_t=3)
    assert binding["step"] == 7


def test_public_unbound_state_refused(tmp_path):
    # Même export, autre NPZ : empreinte != provenance figée.
    state, arrays = _synthetic_export(tmp_path)
    import numpy as np
    arrays = dict(arrays)
    arrays["param::embed"] = arrays["param::embed"] + 1.0
    np.savez(state, **arrays)
    with pytest.raises(ValueError, match="état non lié"):
        v11_train.validate_training_state(
            str(state), str(tmp_path), "f" * 64,
            expected_sha256="0" * 64,
            expected_step=7, expected_opt_t=3)


def test_public_incomplete_state_refused(tmp_path):
    state, arrays = _synthetic_export(tmp_path)
    import numpy as np
    arrays = {k: v for k, v in arrays.items()
              if k != "m::embed"}
    np.savez(state, **arrays)
    with pytest.raises(ValueError, match="incomplet"):
        v11_train.validate_training_state(
            str(state), str(tmp_path), "f" * 64,
            expected_sha256=v11_train._sha256_file(str(state)),
            expected_step=7, expected_opt_t=3)


def test_public_state_parity_mismatch_refused(tmp_path):
    # NPZ complet et empreinte déclarée conforme, mais paramètres
    # divergents de l'export évalué : parité refusée.
    state, arrays = _synthetic_export(tmp_path)
    import numpy as np
    arrays = dict(arrays)
    arrays["param::final_norm"] = \
        arrays["param::final_norm"] + 1.0
    np.savez(state, **arrays)
    with pytest.raises(ValueError, match="parité export"):
        v11_train.validate_training_state(
            str(state), str(tmp_path), "f" * 64,
            expected_sha256=v11_train._sha256_file(str(state)),
            expected_step=7, expected_opt_t=3)


def test_public_split_change_refused():
    committed = json.load(open(os.path.join(
        os.path.dirname(v11_train.__file__), "data",
        "v11_trial_plan_manifest.json"), encoding="utf-8"))
    anchors = committed["split_hashes"]
    assert v11_train.validate_split_anchors(anchors, committed)
    changed = json.loads(json.dumps(anchors))
    changed["val"]["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="split val"):
        v11_train.validate_split_anchors(changed, committed)
    swapped = {"train": anchors["val"], "val": anchors["train"]}
    with pytest.raises(ValueError, match="split train"):
        v11_train.validate_split_anchors(swapped, committed)


def test_public_exact_mode_and_nonfresh_output_refused(tmp_path):
    with pytest.raises(ValueError, match="phase seule"):
        v11_train.preflight(_args(resume_mode="exact"))
    (tmp_path / "old.json").write_text("{}")
    with pytest.raises(ValueError, match="sortie neuve"):
        v11_train.validate_new_output(str(tmp_path))
