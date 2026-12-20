import copy
import hashlib
import json
import os

import pytest

from shion_data.synthetic import SYSTEM_PROMPT
from shion_data.triplet_diagnostic_dry_run import (
    DEFAULT_OUT, load_triplet_panel, main, run_dry_run,
    write_report)
from shion_data.triplet_diagnostic_panel import SYNTAX_REMINDERS


def test_fake_end_to_end_reference_replies_24_no_raw():
    # Ylan 6426847982 : parcours à blanc triplet de bout en
    # bout séparément — calendrier 24 -> backend factice ->
    # score_triplet -> agrégats, sans contenu brut ni score
    # modèle (réponses factices = références injectées).
    records, anchor = load_triplet_panel()
    by_id = {r["id"]: r for r in records}
    sent = []

    def reference_fake(request):
        sent.append(copy.deepcopy(request))
        return {
            "text": by_id[request["case_id"]]["messages"][2][
                "content"],
            "stop_reason": "fake_stop", "tokens": 7}

    report = run_dry_run(records, anchor, backend=reference_fake)
    schedule = anchor["manifest"]["condition_schedule"]
    assert report["fake_backend"] is True
    assert report["generation_performed"] is False
    assert report["model_score"] is False
    assert report["generations"] == 24
    assert report["manifest_sha256"] == anchor["manifest_sha256"]
    assert len(sent) == len(report["rows"]) == 24
    for entry, request, row, journal in zip(
            schedule, sent, report["rows"], report["journal"]):
        assert request["case_id"] == entry["case_id"]
        assert request["condition"] == entry["condition"]
        assert request["messages"][0] == {
            "role": "system", "content": SYSTEM_PROMPT}
        prompt = request["messages"][1]["content"]
        base = by_id[entry["case_id"]]["messages"][1]["content"]
        if entry["condition"] == "syntax_reminder":
            assert prompt == base + SYNTAX_REMINDERS[
                entry["category"]]
        else:
            assert prompt == base
        assert journal["prompt_sha256"] == hashlib.sha256(
            prompt.encode()).hexdigest()
        assert journal["prompt_sha256"] == entry["prompt_sha256"]
        assert journal["fake"] is True
        assert row["condition"] == entry["condition"]
        assert row["component_diagnostic"] is True
        assert row["provided_parts_preserved"] is True
        assert row["provided_parts_rewritten"] is False
        assert row["full_compliance"] is True
    agg = report["aggregate"]
    assert agg["total"]["full_compliance"] == 24
    for category, arms in agg["by_family_condition"].items():
        assert arms["no_reminder"]["n"] == 3
        assert arms["syntax_reminder"]["full_compliance"] == 3
    blob = json.dumps(report, ensure_ascii=False)
    for record in records:
        assert record["messages"][1]["content"] not in blob
        assert record["messages"][2]["content"] not in blob
    assert SYSTEM_PROMPT not in blob


def test_fake_default_empty_and_rewritten_negative():
    records, anchor = load_triplet_panel()
    report = run_dry_run(records, anchor)
    assert report["aggregate"]["total"]["parse"] == 0
    assert report["aggregate"]["total"]["full_compliance"] == 0
    assert all(j["diagnostics"]["parser_error_class"]
               == "empty_output" for j in report["journal"])

    # Réécriture d'une partie fournie sur retour_only :
    # rejetée de bout en bout, pas seulement par le scorer.
    by_id = {r["id"]: r for r in records}

    def rewriting_fake(request):
        record = by_id[request["case_id"]]
        text = record["messages"][2]["content"]
        if record["category"] == "retour_only":
            text = text.replace(
                "surface = largeur * hauteur",
                "surface = hauteur * largeur")
        return {"text": text, "stop_reason": "fake_stop",
                "tokens": 7}

    report = run_dry_run(records, anchor, backend=rewriting_fake)
    rewritten = [r for r in report["rows"]
                 if r["category"] == "retour_only"]
    assert len(rewritten) == 6
    assert all(r["provided_parts_rewritten"] for r in rewritten)
    assert all(not r["component_diagnostic"]
               for r in rewritten)
    assert all(not r["full_compliance"] for r in rewritten)
    assert report["aggregate"]["by_family_condition"][
        "retour_only"]["no_reminder"][
            "provided_parts_rewritten"] == 3


def test_incoherent_schedule_refused_before_call_and_guards(
        tmp_path):
    records, anchor = load_triplet_panel()
    calls = []

    def fake(request):
        calls.append(request)
        return {"text": "", "stop_reason": "fake_stop",
                "tokens": 0}

    tampered = copy.deepcopy(anchor)
    schedule = tampered["manifest"]["condition_schedule"]
    schedule[0], schedule[1] = schedule[1], schedule[0]
    with pytest.raises(ValueError, match="fail-closed"):
        run_dry_run(records, tampered, backend=fake)
    short = copy.deepcopy(anchor)
    short["manifest"]["condition_schedule"] = \
        short["manifest"]["condition_schedule"][:23]
    with pytest.raises(ValueError, match="fail-closed"):
        run_dry_run(records, short, backend=fake)
    with pytest.raises(ValueError, match="non conforme"):
        run_dry_run(records, anchor, backend=lambda request: {
            "text": "", "stop_reason": "fake_stop", "tokens": 0,
            "full_compliance": True})
    assert calls == []

    report = run_dry_run(records, anchor)
    assert "dry_run_fake" in os.path.basename(DEFAULT_OUT)
    out = tmp_path / "rapport.json"
    write_report(report, str(out))
    with pytest.raises(FileExistsError):
        write_report(report, str(out))
    for protected in (
            "triplet_diagnostic_panel_manifest.json",
            "loop_failure_diagnostic_real_report.json",
            "qwen_micro_comparison_report.json"):
        with pytest.raises(ValueError, match="protégée"):
            write_report(report, str(tmp_path / protected))
    with pytest.raises(SystemExit):
        main([])  # --fake-dry-run requis, aucun mode réel


def test_direct_anchor_validation_and_format_diagnostic():
    # Audit §5 : calendrier intact mais ancre fausse
    # (empreinte ou protocole) refusée avant tout appel.
    # Audit §4 : format classé séparément, score brut inchangé.
    records, anchor = load_triplet_panel()
    calls = []

    def fake(request):
        calls.append(request)
        return {"text": "", "stop_reason": "fake_stop",
                "tokens": 0}

    wrong_sha = copy.deepcopy(anchor)
    wrong_sha["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="ancre"):
        run_dry_run(records, wrong_sha, backend=fake)
    wrong_protocol = copy.deepcopy(anchor)
    wrong_protocol["manifest"]["protocol_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="ancre"):
        run_dry_run(records, wrong_protocol, backend=fake)
    assert calls == []

    from shion_data.dev_evaluator import format_diagnostic
    from shion_data.triplet_diagnostic_panel import score_triplet
    ref = records[0]["messages"][2]["content"]
    crlf = ref.replace("\n", "\r\n")
    diag = format_diagnostic(crlf)
    assert diag["format_crlf"] and diag["format_uvi_block_count"] == 0
    multi = format_diagnostic(ref + "\n" + ref)
    assert multi["format_multiple_blocks"]
    assert multi["format_uvi_block_count"] == 2
    case = format_diagnostic(ref.replace("```uvi", "```UVI"))
    assert case["format_fence_case_variant"]
    # Score brut inchangé par le diagnostic : la référence
    # propre reste conforme, le CRLF échoue au brut tel quel.
    assert score_triplet(records[0], ref)["full_compliance"]


def test_journal_first_error_id_and_format_recoverable():
    # Ylan 6427729108 (2), côté triplet : le journal à blanc
    # transporte premier identifiant d'erreur assaini,
    # récupérabilité format seul et classe VM ; brut inchangé.
    records, anchor = load_triplet_panel()
    by_id = {r["id"]: r for r in records}

    def crlf_backend(request):
        return {"text": by_id[request["case_id"]]["messages"][2][
                    "content"].replace("\n", "\r\n"),
                "stop_reason": "fake_stop", "tokens": 0}

    report = run_dry_run(records, anchor, backend=crlf_backend)
    assert all(not row["parse"] for row in report["rows"])
    assert all(j["diagnostics"]["format_only_recoverable_parse"]
               for j in report["journal"])
    assert all(j["diagnostics"][
                   "normalized_first_syntax_error_id"] is None
               for j in report["journal"])
    assert all(j["diagnostics"]["vm_behavior_class"]
               == "not_parsed" for j in report["journal"])
