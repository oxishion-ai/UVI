"""Lot mixte v9 + baseline liée (revue Ylan 6422957154)."""
import hashlib
import json

import pytest

from shion_data.synthetic_v9_mixed import (
    balanced_split, build_mixed_pool, exact_group_split,
    generate_imposed_name_pairs)
from shion_data.v8_train import (
    EXPECTED_BASELINE_SETTINGS, validate_bound_baseline)
from shion_data.v9_train import dev_gate


def test_mixed_pool_balanced_and_separated():
    records, stats = build_mixed_pool(
        v5_count=120, imposed_count=60, v8_count=120)
    assert len(records) == 300
    assert stats["eval_prompt_collisions"] == 0
    assert stats["internal_duplicates"] == 0
    sources = [r["source_pool"] for r in records]
    assert sources.count("v5") == 120
    assert sources.count("imposed_name") == 60
    assert sources.count("v8") == 120
    for key in ("id", "prompt_sha256", "code_sha256"):
        assert len({r[key] for r in records}) == 300
    train_records, val, per_source = balanced_split(records)
    assert per_source == {"v5": {"train": 108, "val": 12},
                          "imposed_name": {"train": 54, "val": 6},
                          "v8": {"train": 108, "val": 12}}
    assert not ({r["contrast_group"] for r in train_records}
                & {r["contrast_group"] for r in val})


def test_exact_group_split_refuses_unreachable():
    records = [{"contrast_group": "g%d" % (i // 2)}
               for i in range(10)]
    with pytest.raises(ValueError, match="exact impossible"):
        exact_group_split(records, 3)


def test_dev_gate_declared():
    baseline = {"parse": 58, "run": 48, "exact_trace": 0,
                "vm_faithful_dev": 0, "structural_compliance": 20}
    after = {"parse": 60, "run": 60, "exact_trace": 2,
             "vm_faithful_dev": 2, "structural_compliance": 60}
    assert dev_gate(baseline, after)["passed"]
    regressed = dict(after, run=47)
    gate = dev_gate(baseline, regressed)
    assert not gate["passed"]
    assert gate["checks"]["run_not_below"] is False
    flat = dict(after, structural_compliance=20)
    assert not dev_gate(baseline, flat)["passed"]


def _dev_records():
    return [{"id": "v8dev-x-%04d" % i,
             "prompt_sha256": hashlib.sha256(
                 ("prompt-%d" % i).encode()).hexdigest()}
            for i in range(60)]


def _baseline(tmp_path, dev, state_bytes=b"state-v5",
              inference_bytes=b"weights-v5"):
    origin = tmp_path / "origin"
    origin.mkdir(exist_ok=True)
    (origin / "training_state.npz").write_bytes(state_bytes)
    (origin / "meta.json").write_bytes(inference_bytes)
    (origin / "bpe_merges.json").write_bytes(b"merges")
    inference = {
        "training_state.npz": hashlib.sha256(state_bytes).hexdigest(),
        "meta.json": hashlib.sha256(inference_bytes).hexdigest(),
        "bpe_merges.json": hashlib.sha256(b"merges").hexdigest()}
    rows = [{"id": r["id"], "parse": True, "run": True,
             "output_match": False, "vm_faithful_dev": False,
             "structural_compliance": False,
             "imposed_name_compliance": (True if i < 10 else None)}
            for i, r in enumerate(dev)]
    results = {}
    for label, settings in EXPECTED_BASELINE_SETTINGS.items():
        results[label] = {
            "settings": dict(settings), "parse": 60, "run": 60,
            "exact_trace": 0, "vm_faithful_dev": 0,
            "structural_compliance": 0,
            "imposed_name_compliance": 10, "imposed_name_n": 10,
            "n": 60,
            "rows": [dict(r) for r in rows]}
    baseline = {
        "checkpoint": str(origin), "dev_n": 60,
        "binding": {
            "checkpoint_state_sha256": hashlib.sha256(
                state_bytes).hexdigest(),
            "inference_files_sha256": dict(inference),
            "dev_prompt_hashes_sha256": hashlib.sha256(
                "\n".join(sorted(r["prompt_sha256"]
                                  for r in dev)).encode()
            ).hexdigest(),
            "dev_seed": 20261226, "generation_seed": 1234},
        "results": results}
    path = tmp_path / "dev_baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    return baseline, str(path), str(origin / "training_state.npz")


def test_bound_baseline_phase_accepts_origin(tmp_path):
    dev = _dev_records()
    baseline, path, resume = _baseline(tmp_path, dev)
    summary = validate_bound_baseline(
        baseline, path, dev, resume, "phase",
        str(tmp_path / "v9_manifest.json"), 20261226)
    assert summary["origin_state_sha256"] == \
        baseline["binding"]["checkpoint_state_sha256"]


def test_bound_baseline_phase_rejects_other_resume(tmp_path):
    """Contre-exemple Ylan : baseline liée à l'état v5, --resume
    pointant sur un autre état."""
    dev = _dev_records()
    baseline, path, _resume = _baseline(tmp_path, dev)
    other = tmp_path / "other"
    other.mkdir()
    (other / "training_state.npz").write_bytes(b"state-v8")
    (other / "meta.json").write_bytes(b"weights-v5")
    (other / "bpe_merges.json").write_bytes(b"merges")
    with pytest.raises(ValueError, match="autre état"):
        validate_bound_baseline(
            baseline, path, dev,
            str(other / "training_state.npz"), "phase",
            str(tmp_path / "v9_manifest.json"), 20261226)


def test_bound_baseline_rejects_n1_and_nonsense_settings(tmp_path):
    dev = _dev_records()
    baseline, path, resume = _baseline(tmp_path, dev)
    baseline["results"]["v5_reference_T0.2"]["settings"] = {
        "nonsense": True}
    with pytest.raises(ValueError, match="réglages attendus"):
        validate_bound_baseline(
            baseline, path, dev, resume, "phase",
            str(tmp_path / "v9_manifest.json"), 20261226)
    baseline, path, resume = _baseline(tmp_path, dev)
    baseline["dev_n"] = 1
    with pytest.raises(ValueError, match="60 cas"):
        validate_bound_baseline(
            baseline, path, dev, resume, "phase",
            str(tmp_path / "v9_manifest.json"), 20261226)


def test_bound_baseline_exact_checks_manifest_origin(tmp_path):
    dev = _dev_records()
    baseline, path, resume = _baseline(tmp_path, dev)
    summary = validate_bound_baseline(
        baseline, path, dev, resume, "phase",
        str(tmp_path / "v9_manifest.json"), 20261226)
    manifest = tmp_path / "v9_manifest.json"
    manifest.write_text(json.dumps(
        {"baseline_binding": summary}), encoding="utf-8")
    # Exact : le checkpoint courant diffère, l'origine du
    # manifeste fait foi.
    current = tmp_path / "current_state.npz"
    current.write_bytes(b"state-v9-intermediate")
    again = validate_bound_baseline(
        baseline, path, dev, str(current), "exact",
        str(manifest), 20261226)
    assert again == summary
    # Baseline échangée après coup : refus avant réécriture.
    tampered = json.loads(json.dumps(baseline))
    tampered["binding"]["checkpoint_state_sha256"] = "0" * 64
    path_t = tmp_path / "tampered.json"
    path_t.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="manifeste"):
        validate_bound_baseline(
            tampered, str(path_t), dev, str(current), "exact",
            str(manifest), 20261226)
    # Exact sans manifeste : refus.
    with pytest.raises(ValueError, match="sans manifeste"):
        validate_bound_baseline(
            baseline, path, dev, str(current), "exact",
            str(tmp_path / "absent_manifest.json"), 20261226)


def test_core_train_untouched_by_v9_launcher():
    import inspect
    from shion.train import train
    sig = inspect.signature(train)
    assert sig.parameters["resume_mode"].default == "exact"
    import shion_data.v9_train as v9
    assert 'default="phase"' in inspect.getsource(v9.main)


def test_imposed_pairs_differ_only_by_name():
    records, stats = generate_imposed_name_pairs(40)
    assert stats["pairs"] == 20
    groups = {}
    for record in records:
        groups.setdefault(record["contrast_group"], []).append(record)
    assert len(groups) == 20
    for pair in groups.values():
        assert len(pair) == 2
        first, second = pair
        name_a = first["imposed_function_name"]
        name_b = second["imposed_function_name"]
        assert name_a != name_b
        # Même gabarit/paramètres/corps : remplacer le nom imposé
        # par un marqueur rend consigne et code identiques.
        for field in ("user", "assistant"):
            idx = 1 if field == "user" else 2
            text_a = first["messages"][idx]["content"].replace(
                name_a, "<FN>")
            text_b = second["messages"][idx]["content"].replace(
                name_b, "<FN>")
            assert text_a == text_b
        assert name_a in first["messages"][1]["content"]
