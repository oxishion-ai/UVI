import copy
import hashlib
import json
import os

import pytest

from shion_data.loop_failure_diagnostic_dry_run import (
    load_loop_panel)
from shion_data.loop_failure_diagnostic_panel import (
    SYNTAX_REMINDERS)
from shion_data.loop_failure_diagnostic_real import (
    BUDGET, PINNED_SETTINGS, expected_loop_provenance,
    llama_loop_backend, main, pinned_settings,
    preflight_loop_real, run_loop_real, write_report)
from shion_data.qwen_micro_comparison_evaluator import (
    LLAMA_CPP_BUILD, LLAMA_CPP_COMMIT, QWEN_ALIAS,
    QWEN_ARTIFACT)
from shion_data.synthetic import SYSTEM_PROMPT


def _reference_backend(records, sent):
    by_id = {r["id"]: r for r in records}

    def backend(request, settings):
        sent.append((copy.deepcopy(request), dict(settings)))
        return {
            "text": by_id[request["id"]]["messages"][2]["content"],
            "stop_reason": "stop", "tokens": 42}
    return backend


def test_fake_injected_backend_twelve_schedule_no_raw():
    # Ylan 6426847982 : point d'entrée réel distinct, même
    # calendrier, identités/budget épinglés, journal sans
    # contenu brut. Exercé à blanc seulement (backend
    # injecté rendant les références) : aucun score modèle.
    records, anchor = load_loop_panel()
    sent = []
    report = run_loop_real(
        records, anchor, _reference_backend(records, sent),
        provenance=expected_loop_provenance(8123))
    schedule = anchor["manifest"]["condition_schedule"]
    assert report["generations"] == 12
    assert report["budget"] == BUDGET
    assert report["settings"] == PINNED_SETTINGS
    assert report["settings"] == pinned_settings()
    assert report["fake_backend"] is False
    prov = report["provenance"]
    assert prov["artifact"] == QWEN_ARTIFACT
    assert prov["llama_cpp_build"] == LLAMA_CPP_BUILD
    assert prov["llama_cpp_commit"] == LLAMA_CPP_COMMIT
    assert prov["model_alias"] == QWEN_ALIAS
    assert prov["parallel_slots"] == 1
    assert prov["context_tokens_per_slot"] == 2048
    assert prov["warmup"] is False
    assert prov["gpu_layers"] == 0
    assert len(sent) == 12
    by_id = {r["id"]: r for r in records}
    for entry, (request, settings), row, journal in zip(
            schedule, sent, report["rows"], report["journal"]):
        assert settings == PINNED_SETTINGS
        assert request["id"] == entry["case_id"]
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
        assert journal["stop_reason"] == "stop"
        assert journal["tokens"] == 42
        assert journal["diagnostics"][
            "parser_error_class"] == "none"
        assert row["condition"] == entry["condition"]
        assert row["full_compliance"] is True
    agg = report["aggregate"]
    assert agg["by_condition"]["no_reminder"][
        "full_compliance"] == 6
    assert agg["by_condition"]["syntax_reminder"][
        "full_compliance"] == 6
    assert agg["paired_reminder_effect"]["parse"] == {
        "gained_with_reminder": 0, "lost_with_reminder": 0,
        "n_cases": 6}
    # Aucun contenu brut : ni prompt ni sortie dans le rapport.
    blob = json.dumps(report, ensure_ascii=False)
    for record in records:
        assert record["messages"][1]["content"] not in blob
        assert record["messages"][2]["content"] not in blob
    assert SYSTEM_PROMPT not in blob


def test_infra_failure_and_wall_clock_no_retry():
    records, anchor = load_loop_panel()
    calls = []

    def broken(request, settings):
        calls.append(request["id"])
        raise RuntimeError("panne factice")

    report = run_loop_real(
        records, anchor, broken,
        provenance=expected_loop_provenance(8123))
    assert len(calls) == 12  # aucune reprise
    assert report["aggregate"]["total"]["infra_failure"] == 12
    assert all(not row["parse"] for row in report["rows"])
    assert all(j["status"] == "infra_failure"
               for j in report["journal"])

    ticks = iter([0.0] + [10000.0] * 20)
    calls.clear()
    report = run_loop_real(
        records, anchor,
        _reference_backend(records, []),
        provenance=expected_loop_provenance(8123),
        monotonic=lambda: next(ticks))
    assert report["aggregate"]["total"]["infra_failure"] == 12
    assert all(j["stop_reason"] == "wall_clock_budget_exceeded"
               for j in report["journal"])


def test_bad_provenance_or_schedule_refused_before_call():
    records, anchor = load_loop_panel()
    calls = []

    def backend(request, settings):
        calls.append(request)
        return {"text": "", "stop_reason": "stop", "tokens": 0}

    prov = expected_loop_provenance(8123)
    prov["artifact"] = dict(prov["artifact"], sha256="0" * 64)
    with pytest.raises(ValueError, match="provenance"):
        run_loop_real(records, anchor, backend, provenance=prov)
    tampered = copy.deepcopy(anchor)
    schedule = tampered["manifest"]["condition_schedule"]
    schedule[0], schedule[1] = schedule[1], schedule[0]
    with pytest.raises(ValueError, match="fail-closed"):
        run_loop_real(records, tampered, backend,
                      provenance=expected_loop_provenance(8123))
    assert calls == []


def test_llama_transport_with_pinned_size_sparse(tmp_path):
    gguf = tmp_path / "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    with open(gguf, "wb") as handle:
        handle.write(b"GGUF")
        handle.truncate(QWEN_ARTIFACT["byte_size"])
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    seen = {}

    class FakeChild:
        def poll(self):
            return None

        def terminate(self):
            seen["terminated"] = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            seen["killed"] = True

    def fake_request(port, endpoint, payload, api_key, timeout):
        seen.setdefault("calls", []).append(
            (port, endpoint, payload, timeout))
        if endpoint == "/v1/models":
            return {"data": [{"id": QWEN_ALIAS}]}
        return {"choices": [{
                    "message": {"content": "sortie factice"},
                    "finish_reason": "length"}],
                "usage": {"completion_tokens": 192}}

    with llama_loop_backend(
            str(gguf), str(server), port=8124,
            version_runner=lambda path: "version: 13525 "
                                        "(a902b6a89)",
            mem_reader=lambda: 8 << 30,
            hash_fn=lambda path: QWEN_ARTIFACT["sha256"],
            popen=lambda command, **kw: seen.update(
                command=command) or FakeChild(),
            request_json=fake_request,
            checkout_fn=lambda: {"checkout_sha256": "a" * 64,
                                 "tracked_files": 1,
                                 "clean": True}) as backend:
        reply = backend(
            {"messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "user"}]},
            pinned_settings())
        assert reply == {"text": "sortie factice",
                         "stop_reason": "length",
                         "tokens": 192}
        assert backend.provenance == expected_loop_provenance(
            8124)
        # Plafond transport (Ylan 6433033131) : transmis
        # tel quel sous le timeout épinglé, refusé au-delà.
        backend(
            {"messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "user"}]},
            pinned_settings(), timeout_seconds=37.5)
        assert seen["calls"][-1][3] == 37.5
        for bad in (0, -1, 181, "180"):
            with pytest.raises(ValueError,
                               match="timeout transport"):
                backend(
                    {"messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "user"}]},
                    pinned_settings(), timeout_seconds=bad)
    command = seen["command"]
    assert "--parallel" in command
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("--ctx-size") + 1] == "2048"
    assert "--no-warmup" in command
    assert command[command.index("--n-gpu-layers") + 1] == "0"
    payload = seen["calls"][1][2]
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 192
    assert payload["seed"] == 1234
    assert seen["calls"][1][3] == 180
    assert seen.get("terminated") is True


def test_cli_refuses_without_confirmation_and_write_guards(
        tmp_path):
    with pytest.raises(SystemExit, match="non confirmée"):
        main(["--run-qwen-loop", "--gguf", "x",
              "--llama-server", "y"])
    with pytest.raises(SystemExit, match="non confirmé"):
        main(["--preflight-qwen", "--gguf", "x",
              "--llama-server", "y"])
    records, anchor = load_loop_panel()
    report = run_loop_real(
        records, anchor, _reference_backend(records, []),
        provenance=expected_loop_provenance(8123))
    out = tmp_path / "rapport.json"
    write_report(report, str(out))
    with pytest.raises(FileExistsError):
        write_report(report, str(out))
    for protected in (
            "loop_failure_diagnostic_panel_manifest.json",
            "loop_failure_diagnostic_dry_run_fake_journal.json",
            "qwen_micro_comparison_report.json"):
        with pytest.raises(ValueError, match="protégée"):
            write_report(report, str(tmp_path / protected))
    assert os.path.exists(out)


def test_output_reserved_before_backend_zero_call_witness(
        tmp_path):
    # Ylan 6427729108 (1) : destination neuve réservée avant
    # d'ouvrir le backend ; sortie existante/protégée = refus
    # avec témoin zéro appel (loader, factory, runner).
    calls = {"loader": 0, "factory": 0, "runner": 0}

    def loader():
        calls["loader"] += 1
        return load_loop_panel()

    class FakeBackend:
        provenance = expected_loop_provenance(8123)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def factory(*args, **kwargs):
        calls["factory"] += 1
        return FakeBackend()

    def runner(records, anchor, backend, provenance=None):
        calls["runner"] += 1
        # La destination est déjà réservée pendant la mesure.
        assert os.path.exists(out)
        return {"mode": "loop_diagnostic_real",
                "generations": 12,
                "aggregate": {"by_condition": {}}}

    existing = tmp_path / "rapport.json"
    existing.write_text("{}\n", encoding="utf-8")
    for out in (existing,
                tmp_path / "qwen_micro_comparison_report.json",
                tmp_path
                / "loop_failure_diagnostic_panel_manifest.json"):
        with pytest.raises(SystemExit, match="avant tout appel"):
            main(["--run-qwen-loop",
                  "--confirm-real-generation",
                  "--gguf", "x", "--llama-server", "y",
                  "--out", str(out)],
                 backend_factory=factory, panel_loader=loader,
                 runner=runner)
    assert calls == {"loader": 0, "factory": 0, "runner": 0}
    assert existing.read_text(encoding="utf-8") == "{}\n"

    out = tmp_path / "neuf.json"
    assert main(["--run-qwen-loop",
                 "--confirm-real-generation",
                 "--gguf", "x", "--llama-server", "y",
                 "--out", str(out)],
                backend_factory=factory, panel_loader=loader,
                runner=runner) == 0
    assert calls == {"loader": 1, "factory": 1, "runner": 1}
    assert json.loads(out.read_text(encoding="utf-8"))[
        "generations"] == 12


def test_journal_first_error_id_format_and_vm_classes():
    # Ylan 6427729108 (2) : deux vraies erreurs syntaxiques
    # distinctes ne sont plus regroupées sous parser_error ;
    # unique bloc CRLF/casse récupérable en diagnostic seul
    # (score brut inchangé) ; vraie syntaxe en CRLF reste
    # une erreur ; classes VM arrêt/trace/contrat séparées.
    from shion_data.dev_evaluator import response_diagnostic
    from shion_data.qwen_micro_comparison_evaluator import (
        score)
    records, anchor = load_loop_panel()
    record = records[0]
    ref = record["messages"][2]["content"]

    def diag(text):
        row = score(record, text)
        return row, response_diagnostic(record, text, row=row)

    _, block = diag("```uvi\n@UVI\n@SYNTAX INDENT\n"
                    "IF x > 1 ->\n    ! 1\n```")
    _, paren = diag("```uvi\n@UVI\n@SYNTAX INDENT\n"
                    "x = (1 + 2\n! x\n```")
    assert block["raw_first_syntax_error_id"] == \
        "BLOCK_HEADER_UNKNOWN"
    assert paren["raw_first_syntax_error_id"] == \
        "EXPR_UNCLOSED_PAREN"
    assert block["parser_error_class"] == \
        paren["parser_error_class"] == "parser_error"

    for variant in (ref.replace("\n", "\r\n"),
                    ref.replace("```uvi", "```UVI")):
        row, found = diag(variant)
        assert row["parse"] is False  # brut inchangé
        assert row["full_compliance"] is False
        assert found["format_only_recoverable_parse"] is True
        assert found["normalized_first_syntax_error_id"] \
            is None
        assert found["vm_behavior_class"] == "not_parsed"

    broken_crlf = ref.replace("\n", "\r\n").replace(
        "restant > 0", "restant >")
    row, found = diag(broken_crlf)
    assert row["parse"] is False
    assert found["format_only_recoverable_parse"] is False
    assert found["normalized_first_syntax_error_id"] == \
        "EXPR_EXPECTED"

    _, multi = diag(ref + "\n" + ref)
    assert multi["format_multiple_blocks"] is True
    assert multi["format_only_recoverable_parse"] is False
    assert multi["normalized_first_syntax_error_id"] is None

    _, stop = diag("```uvi\n@UVI\n@SYNTAX INDENT\n"
                   "x = 1 / 0\n! x\n```")
    assert stop["vm_behavior_class"] == "execution_stop"
    _, trace = diag("```uvi\n@UVI\n@SYNTAX INDENT\n"
                    "! 999\n```")
    assert trace["vm_behavior_class"] == "trace_mismatch"
    renamed = ref.replace("ViderBac", "AutreNom")
    row, contract = diag(renamed)
    assert row["parse"] and not row["full_compliance"]
    assert contract["vm_behavior_class"] == \
        "contract_mismatch"
    # Aucun message d'erreur (texte libre) journalisé.
    for found in (block, paren, stop, trace, contract):
        assert all(not isinstance(v, str) or " " not in v
                   for v in found.values())

    # Le journal réel transporte ces diagnostics (backend
    # injecté CRLF : 12 lignes brutes non parsées mais
    # récupérables en format seul).
    def crlf_backend(request, settings):
        by_id = {r["id"]: r for r in records}
        return {"text": by_id[request["id"]]["messages"][2][
                    "content"].replace("\n", "\r\n"),
                "stop_reason": "stop", "tokens": 42}

    report = run_loop_real(
        records, anchor, crlf_backend,
        provenance=expected_loop_provenance(8123))
    assert all(not row["parse"] for row in report["rows"])
    assert all(j["diagnostics"][
                   "format_only_recoverable_parse"]
               for j in report["journal"])
    assert all(j["diagnostics"]["vm_behavior_class"]
               == "not_parsed" for j in report["journal"])
