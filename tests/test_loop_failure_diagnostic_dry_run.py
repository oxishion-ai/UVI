import copy
import hashlib
import json
import os

import pytest

from shion_data.loop_failure_diagnostic_dry_run import (
    DEFAULT_OUT, load_loop_panel, run_dry_run, write_journal)
from shion_data.loop_failure_diagnostic_panel import (
    SYNTAX_REMINDERS)
from shion_data.synthetic import SYSTEM_PROMPT


def _no_score_keys(node):
    if isinstance(node, dict):
        assert not any(
            key in node for key in (
                "score", "rows", "aggregate", "parse", "run",
                "full_compliance", "vm_faithful_dev"))
        for value in node.values():
            _no_score_keys(value)
    elif isinstance(node, list):
        for value in node:
            _no_score_keys(value)


def test_fake_journal_twelve_manifest_order_no_score():
    # Ylan 6426774743 : journal factice des 12 requêtes
    # ordonnées par manifeste, empreinte du prompt
    # réellement transmis, arrêt/jetons factices, sans score.
    records, anchor = load_loop_panel()
    sent = []

    def capturing_fake(request):
        sent.append(copy.deepcopy(request))
        return {"stop_reason": "fake_stop", "tokens": 7,
                "text": "factice, jamais scoré"}

    report = run_dry_run(records, anchor,
                         backend=capturing_fake)
    schedule = anchor["manifest"]["condition_schedule"]
    assert report["fake_backend"] is True
    assert report["scored"] is False
    assert report["generations"] == 12
    assert report["manifest_sha256"] == anchor["manifest_sha256"]
    _no_score_keys(report)
    assert len(sent) == len(report["journal"]) == 12
    by_id = {r["id"]: r for r in records}
    for sequence, (entry, request, row) in enumerate(
            zip(schedule, sent, report["journal"]), start=1):
        assert row["sequence"] == sequence
        assert row["case_id"] == entry["case_id"]
        assert row["category"] == entry["category"]
        assert row["condition"] == entry["condition"]
        assert row["position_in_case"] == \
            entry["position_in_case"]
        assert row["stop_reason"] == "fake_stop"
        assert row["tokens"] == 7
        assert row["fake"] is True and row["scored"] is False
        # Prompt réellement transmis : système distinct,
        # utilisateur = base (+ rappel du bras seulement).
        assert request["messages"][0] == {
            "role": "system", "content": SYSTEM_PROMPT}
        prompt = request["messages"][1]["content"]
        base = by_id[entry["case_id"]]["messages"][1]["content"]
        if entry["condition"] == "syntax_reminder":
            assert prompt == base + SYNTAX_REMINDERS[
                entry["category"]]
        else:
            assert prompt == base
        assert row["prompt_sha256"] == hashlib.sha256(
            prompt.encode()).hexdigest()
        assert row["prompt_sha256"] == entry["prompt_sha256"]


def test_incoherent_manifest_or_schedule_refused_before_call():
    records, anchor = load_loop_panel()
    calls = []

    def fake(request):
        calls.append(request)
        return {"stop_reason": "fake_stop", "tokens": 0}

    tampered_hash = copy.deepcopy(anchor)
    tampered_hash["manifest"]["condition_schedule"][0][
        "prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fail-closed"):
        run_dry_run(records, tampered_hash, backend=fake)

    swapped = copy.deepcopy(anchor)
    schedule = swapped["manifest"]["condition_schedule"]
    schedule[0], schedule[1] = schedule[1], schedule[0]
    with pytest.raises(ValueError, match="fail-closed"):
        run_dry_run(records, swapped, backend=fake)

    short = copy.deepcopy(anchor)
    short["manifest"]["condition_schedule"] = \
        short["manifest"]["condition_schedule"][:11]
    with pytest.raises(ValueError, match="fail-closed"):
        run_dry_run(records, short, backend=fake)

    assert calls == []


def test_fake_reply_with_score_refused():
    records, anchor = load_loop_panel()
    with pytest.raises(ValueError, match="aucun score"):
        run_dry_run(
            records, anchor,
            backend=lambda request: {
                "stop_reason": "fake_stop", "tokens": 0,
                "full_compliance": True})


def test_write_refuses_existing_and_protected_outputs(tmp_path):
    records, anchor = load_loop_panel()
    report = run_dry_run(records, anchor)
    # Sortie distincte de l'ancien rapport scellé / panel 24.
    assert "dry_run_fake" in os.path.basename(DEFAULT_OUT)
    assert "qwen_micro" not in os.path.basename(DEFAULT_OUT)

    sealed = tmp_path / "ancien_rapport_scelle.json"
    sealed.write_text('{"sealed": true}\n', encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_journal(report, str(sealed))
    assert json.loads(sealed.read_text(encoding="utf-8")) == {
        "sealed": True}

    for name in ("qwen_micro_comparison_report.json",
                 "loop_failure_diagnostic_panel_manifest.json"):
        with pytest.raises(ValueError, match="protégée"):
            write_journal(report, str(tmp_path / name))
        assert not (tmp_path / name).exists()

    out = tmp_path / "journal_factice.json"
    assert write_journal(report, str(out)) == str(out)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["generations"] == 12
    _no_score_keys(written)
    with pytest.raises(FileExistsError):
        write_journal(report, str(out))


def test_direct_anchor_validation_before_call():
    # Audit §5 : ancre fausse refusée à l'appel direct.
    records, anchor = load_loop_panel()
    calls = []

    def fake(request):
        calls.append(request)
        return {"stop_reason": "fake_stop", "tokens": 0}

    wrong = copy.deepcopy(anchor)
    wrong["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="ancre"):
        run_dry_run(records, wrong, backend=fake)
    assert calls == []
