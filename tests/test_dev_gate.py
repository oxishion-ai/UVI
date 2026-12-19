"""Porte dev stricte v2 fail-closed (Ylan 6423671788, 6424057408)."""
import copy
import hashlib
import json

import pytest

from shion_data.dev_gate import (EXPECTED_EFFECTIVE_SETTINGS,
                                 PREREGISTRATION, checkpoint_identity,
                                 manifest_sha256,
                                 require_frozen_opening,
                                 strict_dev_gate)

_CKPT = {"weights_sha256": "a" * 64, "tokenizer_sha256": "b" * 64,
         "weight_files": 3}
_CKPT_BASE = {"weights_sha256": "c" * 64,
              "tokenizer_sha256": "b" * 64, "weight_files": 3}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _manifest(n=60, imposed_n=10):
    return {
        "version": "dev-manifest-test",
        "sampling_plan": {"families": ["fam_a", "fam_b"],
                          "per_family": n // 2, "seed": 7},
        "cases": [{
            "id": "dev-%03d" % i,
            "family": "fam_a" if i < n // 2 else "fam_b",
            "prompt_sha256": _sha("prompt-%d" % i),
            "code_sha256": _sha("code-%d" % i),
            "structural_applicable": True,
            "imposed_name_applicable": i < imposed_n,
        } for i in range(n)],
    }


def _rows(manifest, vm=3, structural=60, run=58, parse=60,
          imposed_ok=10, vm_structural_overlap=None):
    overlap = vm if vm_structural_overlap is None \
        else vm_structural_overlap
    rows = []
    for i, case in enumerate(manifest["cases"]):
        rows.append({
            "id": case["id"],
            "parse": i < parse,
            "run": i < run,
            "vm_faithful_dev": i < vm,
            "structural_compliance": i < overlap or (
                i >= vm and i - vm < structural - overlap),
            "imposed_name_compliance": (
                i < imposed_ok)
            if case["imposed_name_applicable"] else None,
        })
    return rows


def _identity(manifest, **over):
    ident = {
        **EXPECTED_EFFECTIVE_SETTINGS,
        "manifest_sha256": manifest_sha256(manifest),
        "preregistration_version": PREREGISTRATION["version"],
        "checkpoint_identity": dict(_CKPT),
    }
    ident.update(over)
    return ident


def _gate(manifest, baseline, after, **kw):
    return strict_dev_gate(
        baseline, after, manifest=manifest,
        baseline_identity=kw.get(
            "base_id", _identity(
                manifest, checkpoint_identity=dict(_CKPT_BASE))),
        after_identity=kw.get("after_id", _identity(manifest)))


def test_preregistration_frozen_thresholds():
    assert PREREGISTRATION["min_intersection"] == 4
    assert PREREGISTRATION["min_dev_n"] == 60
    assert PREREGISTRATION["paired_manifest_required"] is True


def test_passes_only_when_everything_holds():
    m = _manifest()
    gate = _gate(m, _rows(m, vm=3), _rows(m, vm=5))
    assert gate["passed"] and gate["frozen_opening_allowed"]
    assert gate["after"]["intersection_vm_structural"] == 5
    assert gate["after"]["intersection_by_family"]["fam_a"][
        "intersection_vm_structural"] == 5


def test_structure_up_vm_down_refused():
    m = _manifest()
    gate = _gate(m, _rows(m, vm=3, structural=20, run=48, parse=58),
                 _rows(m, vm=0, structural=60))
    assert not gate["passed"]
    assert gate["checks"]["vm_not_below"] is False


def test_intersection_counts_same_case_not_aggregates():
    m = _manifest()
    gate = _gate(m, _rows(m, vm=3),
                 _rows(m, vm=5, structural=55,
                       vm_structural_overlap=0))
    assert gate["after"]["intersection_vm_structural"] == 0
    assert not gate["passed"]


def test_execution_and_imposed_name_regressions_refused():
    m = _manifest()
    assert not _gate(m, _rows(m, vm=3, run=58),
                     _rows(m, vm=5, run=57))["passed"]
    assert not _gate(m, _rows(m, vm=3),
                     _rows(m, vm=5, imposed_ok=9))["passed"]


# --- Cas Ylan 6424057408 -------------------------------------------

def test_unpaired_panel_refused():
    m = _manifest()
    after = _rows(m, vm=5)
    for row in after:
        row["id"] = "other-" + row["id"]
    with pytest.raises(ValueError, match="hors manifeste"):
        _gate(m, _rows(m, vm=3), after)


def test_sixty_copies_of_same_row_refused():
    m = _manifest()
    after = [copy.deepcopy(_rows(m, vm=5)[0]) for _ in range(60)]
    with pytest.raises(ValueError, match="dupliqué"):
        _gate(m, _rows(m, vm=3), after)


def test_string_false_is_not_a_boolean():
    m = _manifest()
    after = _rows(m, vm=5)
    after[0]["vm_faithful_dev"] = "false"
    with pytest.raises(ValueError, match="non-booléen strict"):
        _gate(m, _rows(m, vm=3), after)
    after = _rows(m, vm=5)
    after[0]["parse"] = 1  # int n'est pas un booléen strict
    with pytest.raises(ValueError, match="non-booléen strict"):
        _gate(m, _rows(m, vm=3), after)


def test_imposed_name_denominator_cannot_disappear():
    m = _manifest()
    after = _rows(m, vm=5)
    for row in after[:10]:
        row["imposed_name_compliance"] = None
    with pytest.raises(ValueError, match="applicable"):
        _gate(m, _rows(m, vm=3), after)


def test_applicability_mismatch_refused():
    m = _manifest()
    after = _rows(m, vm=5)
    after[20]["imposed_name_compliance"] = True  # non applicable
    with pytest.raises(ValueError, match="non applicable"):
        _gate(m, _rows(m, vm=3), after)


def test_implications_parse_run_fidelity():
    m = _manifest()
    after = _rows(m, vm=5)
    after[59].update(parse=False, run=True,
                     structural_compliance=False)
    with pytest.raises(ValueError, match="run sans parse"):
        _gate(m, _rows(m, vm=3), after)
    after = _rows(m, vm=5)
    after[59].update(parse=True, run=False, vm_faithful_dev=True,
                     structural_compliance=False)
    with pytest.raises(ValueError, match="fidélité sans run"):
        _gate(m, _rows(m, vm=3), after)


def test_manifest_must_be_frozen_and_unique():
    m = _manifest()
    m["cases"][1]["id"] = m["cases"][0]["id"]
    with pytest.raises(ValueError, match="dupliqué"):
        _gate(m, _rows(_manifest(), vm=3), _rows(_manifest(), vm=5))
    m = _manifest()
    del m["sampling_plan"]
    with pytest.raises(ValueError, match="échantillonnage"):
        _gate(m, _rows(m, vm=3), _rows(m, vm=5))
    m = _manifest()
    m["cases"][0]["prompt_sha256"] = "xyz"
    with pytest.raises(ValueError, match="empreinte"):
        _gate(m, _rows(m, vm=3), _rows(m, vm=5))


def test_report_identities_must_match():
    m = _manifest()
    base, after = _rows(m, vm=3), _rows(m, vm=5)
    for over in ({"seed": 999},
                 {"decoding_settings": {"temperature": 0.0}},
                 {"versions": {"harness": "other"}},
                 {"manifest_sha256": "0" * 64}):
        with pytest.raises(ValueError, match="fail-closed"):
            _gate(m, base, after, after_id=_identity(m, **over))
    with pytest.raises(ValueError, match="fail-closed"):
        strict_dev_gate(base, after)  # sans manifeste ni identités


def test_aggregate_only_refused_fail_closed():
    m = _manifest()
    with pytest.raises(ValueError, match="fail-closed"):
        _gate(m, [], _rows(m))
    with pytest.raises(ValueError, match="fail-closed"):
        _gate(m, _rows(m), [{"parse": True}] * 60)


def _report(m, base_vm=3, after_vm=5):
    return {"manifest": m,
            "baseline_rows": _rows(m, vm=base_vm),
            "after_rows": _rows(m, vm=after_vm),
            "baseline_identity": _identity(
                m, checkpoint_identity=dict(_CKPT_BASE)),
            "after_identity": _identity(m)}


def _anchored(m, report):
    return require_frozen_opening(
        report, expected_manifest_sha256=manifest_sha256(m),
        effective_settings=EXPECTED_EFFECTIVE_SETTINGS,
        candidate_checkpoint_identity=dict(_CKPT))


def test_require_frozen_opening_recomputes_and_refuses():
    m = _manifest()
    assert _anchored(m, _report(m))["passed"]
    failing = _report(m, after_vm=3)  # intersection 3 < 4
    failing["passed"] = True  # booléen précalculé jamais cru
    with pytest.raises(ValueError, match="banc figé fermé"):
        _anchored(m, failing)
    with pytest.raises(ValueError, match="fermé par défaut"):
        require_frozen_opening(None)


# --- Cas Ylan 6424085705 : ancrage -------------------------------

def test_self_declared_manifest_without_anchor_refused():
    m = _manifest()
    with pytest.raises(ValueError, match="ancre manifeste"):
        require_frozen_opening(
            _report(m),
            effective_settings=EXPECTED_EFFECTIVE_SETTINGS,
            candidate_checkpoint_identity=dict(_CKPT))
    with pytest.raises(ValueError, match="ancre enregistrée"):
        require_frozen_opening(
            _report(m), expected_manifest_sha256="0" * 64,
            effective_settings=EXPECTED_EFFECTIVE_SETTINGS,
            candidate_checkpoint_identity=dict(_CKPT))


def test_arbitrary_settings_refused_even_if_concordant():
    m = _manifest()
    bad = {"decoding_settings": {"temperature": 99,
                                 "max_new_tokens": 1},
           "seed": 42, "versions": {"harness": "arbitrary"}}
    report = _report(m)
    report["baseline_identity"].update(bad)
    report["after_identity"].update(bad)
    with pytest.raises(ValueError, match="réglages effectifs"):
        _anchored(m, report)


def test_candidate_checkpoint_mismatch_refused():
    m = _manifest()
    other = dict(_CKPT, weights_sha256="d" * 64)
    with pytest.raises(ValueError, match="checkpoint candidat"):
        require_frozen_opening(
            _report(m),
            expected_manifest_sha256=manifest_sha256(m),
            effective_settings=EXPECTED_EFFECTIVE_SETTINGS,
            candidate_checkpoint_identity=other)
    with pytest.raises(ValueError, match="identité checkpoint"):
        require_frozen_opening(
            _report(m),
            expected_manifest_sha256=manifest_sha256(m),
            effective_settings=EXPECTED_EFFECTIVE_SETTINGS)


def test_checkpoint_identity_computed_from_dir(tmp_path):
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    (tmp_path / "bpe_merges.json").write_text("[]",
                                              encoding="utf-8")
    (tmp_path / "w.npy").write_bytes(b"weights-1")
    ident = checkpoint_identity(str(tmp_path))
    assert ident["weight_files"] == 2
    (tmp_path / "w.npy").write_bytes(b"weights-2")
    assert checkpoint_identity(str(tmp_path))[
        "weights_sha256"] != ident["weights_sha256"]
    (tmp_path / "bpe_merges.json").unlink()
    with pytest.raises(ValueError, match="bpe_merges"):
        checkpoint_identity(str(tmp_path))


def test_frozen_launcher_refuses_without_valid_gate(tmp_path):
    from shion_data.v8_frozen_measure import main
    bad = tmp_path / "gate.json"
    bad.write_text(json.dumps(_report(_manifest(), after_vm=3)),
                   encoding="utf-8")
    with pytest.raises(SystemExit, match="Banc figé fermé"):
        main(["--checkpoint-dir", str(tmp_path),
              "--out", str(tmp_path / "out.json"),
              "--dev-gate-report", str(bad),
              "--expected-dev-manifest-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="Banc figé fermé"):
        main(["--checkpoint-dir", str(tmp_path),
              "--out", str(tmp_path / "out.json"),
              "--dev-gate-report", str(tmp_path / "absent.json"),
              "--expected-dev-manifest-sha256", "0" * 64])
    with pytest.raises(SystemExit):  # argument désormais requis
        main(["--checkpoint-dir", str(tmp_path),
              "--out", str(tmp_path / "out.json")])
