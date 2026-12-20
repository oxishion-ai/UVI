"""Témoin à blanc WHILE : journal par sonde (Ylan 6432484048)."""
import copy
import re

import pytest

from shion_data.while_lock_diagnostic_dry_run import (
    load_while_panel, run_dry_run, write_report)


def _code(record):
    return re.search(r"```uvi\n(.*?)```",
                     record["messages"][2]["content"],
                     re.S).group(1)


def _reference_backend(records):
    by_id = {r["id"]: r for r in records}

    def backend(request):
        record = by_id[request["case_id"]]
        return {"stop_reason": "fake_stop", "tokens": 1,
                "text": record["messages"][2]["content"]}
    return backend


def test_fake_witness_references_24_of_24_probes_compliant():
    records, anchor = load_while_panel()
    report = run_dry_run(
        records, anchor, backend=_reference_backend(records))
    assert report["fake_backend"] is True
    assert report["generation_performed"] is False
    assert report["model_score"] is False
    assert report["scheduled_generations"] == 24
    assert report["generations"] == 24
    assert report["generations_not_sent"] == 0
    assert report["aggregate"]["total"]["full_compliance"] == 24
    for entry in report["journal"]:
        diag = entry["diagnostics"]
        assert diag["vm_behavior_class"] == "compliant"
        assert diag["semantic_failed_probe"] is None
        probes = diag["semantic_probe_diagnostics"]
        labels = [p["probe"] for p in probes]
        assert labels[0] == "base"
        assert labels[-2:] == ["zero_turn", "one_turn"]
        assert all(label.startswith("parameter_")
                   for label in labels[1:-2])
        assert all(p["passed"]
                   and p["behavior_class"] == "compliant"
                   and p["vm_error_code"] is None
                   and p["tree_walker_error_code"] is None
                   and p["first_output_gap_index"] is None
                   for p in probes)


def test_fake_witness_empty_zero():
    records, anchor = load_while_panel()
    report = run_dry_run(records, anchor)
    assert report["aggregate"]["total"]["full_compliance"] == 0
    assert all(
        p["behavior_class"] == "not_parsed"
        for entry in report["journal"]
        for p in entry["diagnostics"]
        ["semantic_probe_diagnostics"])


def _zero_turn_mutant(record, body):
    code = _code(record)
    return code.replace(
        "    %% reste >= pas ->\n",
        "    ~ reste < pas ->\n        %s\n"
        "    %%%% reste >= pas ->\n" % body)


def test_zero_turn_both_engines_stop_vs_wrong_output_journal():
    # Ylan 6432484048 : les deux cas rejetés sur la seule
    # sonde zero_turn ne doivent plus partager
    # contract_mismatch sans codes dans le journal.
    records, anchor = load_while_panel()
    record = records[0]
    assert record["category"] == "while_boundary_steps_named"
    mutants = {
        "stop": _zero_turn_mutant(
            record, "tours = 10 / (reste - reste)"),
        "wrong": _zero_turn_mutant(record, "tours = 1"),
    }
    seen = {}
    for name, mutant in mutants.items():
        def backend(request, mutant=mutant):
            if request["case_id"] == record["id"]:
                return {"stop_reason": "fake_stop",
                        "tokens": 1,
                        "text": "```uvi\n" + mutant + "```"}
            return {"stop_reason": "fake_stop", "tokens": 0,
                    "text": ""}
        report = run_dry_run(records, anchor, backend=backend)
        entries = [e for e in report["journal"]
                   if e["case_id"] == record["id"]]
        assert len(entries) == 2
        for entry in entries:
            diag = entry["diagnostics"]
            # Appels affichés conformes : le global reste
            # contract_mismatch, le journal par sonde tranche.
            assert diag["vm_behavior_class"] == \
                "contract_mismatch"
            assert diag["semantic_failed_probe"] == "zero_turn"
            probes = {p["probe"]: p for p in diag[
                "semantic_probe_diagnostics"]}
            assert probes["base"]["passed"]
            assert probes["one_turn"]["passed"]
            seen[name] = probes["zero_turn"]
    stop, wrong = seen["stop"], seen["wrong"]
    assert not stop["passed"] and not wrong["passed"]
    assert stop["behavior_class"] == \
        "both_engines_execution_stop"
    assert stop["vm_error_code"] == "DIVISION_BY_ZERO"
    assert stop["tree_walker_error_code"] == "DIVISION_BY_ZERO"
    assert stop["first_output_gap_index"] == 2
    assert wrong["behavior_class"] == "trace_mismatch"
    assert wrong["vm_error_code"] is None
    assert wrong["tree_walker_error_code"] is None
    assert wrong["first_output_gap_index"] == 2


def test_anchor_and_schedule_fail_closed_zero_calls():
    records, anchor = load_while_panel()
    calls = []

    def backend(request):
        calls.append(request)
        return {"stop_reason": "fake_stop", "tokens": 0,
                "text": ""}

    bad_anchor = copy.deepcopy(anchor)
    bad_anchor["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        run_dry_run(records, bad_anchor, backend=backend)
    bad_schedule = copy.deepcopy(anchor)
    bad_schedule["manifest"]["condition_schedule"][0][
        "condition"] = "grouped_plus_invariant"
    # Ancre recalculée sur le manifeste falsifié : le
    # calendrier régénéré doit encore refuser.
    from shion_data.while_lock_diagnostic_panel import (
        manifest_sha256)
    bad_schedule["manifest_sha256"] = manifest_sha256(
        bad_schedule["manifest"])
    with pytest.raises(ValueError):
        run_dry_run(records, bad_schedule, backend=backend)
    assert calls == []


def test_write_report_exclusive_and_protected(tmp_path):
    records, anchor = load_while_panel()
    report = run_dry_run(records, anchor)
    out = tmp_path / "while_fake.json"
    write_report(report, str(out))
    with pytest.raises(FileExistsError):
        write_report(report, str(out))
    with pytest.raises(ValueError):
        write_report(
            report,
            str(tmp_path
                / "while_lock_diagnostic_panel_manifest.json"))
