import contextlib
import copy
import hashlib
import json
import os

import pytest

from shion_data.loop_failure_diagnostic_real import (
    PINNED_SETTINGS)
from shion_data.qwen_micro_comparison_evaluator import (
    LLAMA_CPP_BUILD, LLAMA_CPP_COMMIT, QWEN_ALIAS,
    QWEN_ARTIFACT)
from shion_data.synthetic import SYSTEM_PROMPT
from shion_data.triplet_diagnostic_dry_run import (
    load_triplet_panel)
from shion_data.triplet_diagnostic_panel import SYNTAX_REMINDERS
from shion_data.triplet_diagnostic_real import (
    BUDGET, expected_triplet_provenance,
    llama_triplet_backend, main, pinned_settings,
    preflight_triplet_real, run_triplet_real,
    scorer_identity, write_report)


def _fake_provenance():
    # Backend injecté = factice (Ylan 6430645868) :
    # provenance factice explicite, jamais l'artefact réel.
    return expected_triplet_provenance(fake_backend=True)


def _denominators(arm):
    return (arm["scheduled"], arm["attempted"],
            arm["completed"], arm["not_sent"], arm["n"])


def _reference_backend(records, sent):
    by_id = {r["id"]: r for r in records}

    def backend(request, settings):
        sent.append((copy.deepcopy(request), dict(settings)))
        return {
            "text": by_id[request["id"]]["messages"][2][
                "content"],
            "stop_reason": "stop", "tokens": 42}
    return backend


def test_fake_injected_backend_24_schedule_no_raw():
    # Ylan 7879196153 : lanceur réel triplet distinct,
    # prévol relu séparément, aucune relance du lot boucles.
    # Exercé à blanc seulement (références injectées) :
    # aucun score modèle, aucune génération.
    records, anchor = load_triplet_panel()
    sent = []
    report = run_triplet_real(
        records, anchor, _reference_backend(records, sent),
        provenance=_fake_provenance())
    schedule = anchor["manifest"]["condition_schedule"]
    assert report["mode"] == "triplet_diagnostic_real"
    assert report["generations"] == 24
    assert report["budget"] == BUDGET
    assert report["settings"] == PINNED_SETTINGS
    assert report["settings"] == pinned_settings()
    # Backend injecté : marqueur vrai et provenance
    # factice, séparés du rapport réel (Ylan 6430645868).
    assert report["fake_backend"] is True
    assert report["manifest_sha256"] == \
        anchor["manifest_sha256"]
    assert report["scorer_sha256"] == scorer_identity()
    assert report["provenance"] == {
        "mode": "fake", "backend": "qwen2_5_coder_7b",
        "environment": "local_fake"}
    # Le gabarit réel épinglé reste distinct et inchangé.
    prov = expected_triplet_provenance(8123)
    assert prov["artifact"] == QWEN_ARTIFACT
    assert prov["llama_cpp_build"] == LLAMA_CPP_BUILD
    assert prov["llama_cpp_commit"] == LLAMA_CPP_COMMIT
    assert prov["model_alias"] == QWEN_ALIAS
    assert prov["parallel_slots"] == 1
    assert prov["context_tokens_per_slot"] == 2048
    assert prov["warmup"] is False
    assert prov["gpu_layers"] == 0
    assert prov != report["provenance"]
    assert len(sent) == 24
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
        assert journal["prompt_sha256"] == \
            entry["prompt_sha256"]
        assert journal["stop_reason"] == "stop"
        assert journal["tokens"] == 42
        assert journal["diagnostics"][
            "parser_error_class"] == "none"
        assert row["condition"] == entry["condition"]
        assert row["component_diagnostic"] is True
        assert row["provided_parts_preserved"] is True
        assert row["full_compliance"] is True
        assert row["infra_failure"] is False
    agg = report["aggregate"]
    assert agg["total"]["full_compliance"] == 24
    assert agg["by_condition"]["no_reminder"][
        "full_compliance"] == 12
    assert agg["by_condition"]["syntax_reminder"][
        "full_compliance"] == 12
    # Dénominateurs complets quand tout est terminé :
    # scheduled = attempted = completed = n, not_sent = 0.
    assert (agg["total"]["scheduled"],
            agg["total"]["attempted"],
            agg["total"]["completed"],
            agg["total"]["not_sent"],
            agg["total"]["n"]) == (24, 24, 24, 0, 24)
    for condition in ("no_reminder", "syntax_reminder"):
        arm = agg["by_condition"][condition]
        assert (arm["scheduled"], arm["attempted"],
                arm["completed"], arm["not_sent"],
                arm["n"]) == (12, 12, 12, 0, 12)
    for category, arms in agg["by_family_condition"].items():
        for condition in ("no_reminder",
                          "syntax_reminder"):
            arm = arms[condition]
            assert (arm["scheduled"], arm["attempted"],
                    arm["completed"], arm["not_sent"],
                    arm["n"]) == (3, 3, 3, 0, 3)
        assert arms["syntax_reminder"][
            "component_diagnostic"] == 3
    assert agg["paired_reminder_effect"][
        "full_compliance"] == {
            "gained_with_reminder": 0,
            "lost_with_reminder": 0, "n_cases": 12,
            "n_complete_pairs": 12,
            "n_incomplete_pairs": 0,
            "incomplete_case_ids": []}
    blob = json.dumps(report, ensure_ascii=False)
    for record in records:
        assert record["messages"][1]["content"] not in blob
        assert record["messages"][2]["content"] not in blob
    assert SYSTEM_PROMPT not in blob


def test_infra_failure_and_wall_clock_no_retry():
    records, anchor = load_triplet_panel()
    calls = []

    def broken(request, settings):
        calls.append(request["id"])
        raise RuntimeError("panne factice")

    report = run_triplet_real(
        records, anchor, broken,
        provenance=_fake_provenance())
    assert len(calls) == 24  # aucune reprise
    assert report["fake_backend"] is True
    assert report["aggregate"]["total"]["infra_failure"] == 24
    # Tentées mais aucune mesurable : n = 0, pas 24/12.
    total = report["aggregate"]["total"]
    assert (total["scheduled"], total["attempted"],
            total["completed"], total["not_sent"],
            total["n"]) == (24, 24, 0, 0, 0)
    for arm in report["aggregate"]["by_condition"].values():
        assert (arm["scheduled"], arm["attempted"],
                arm["completed"], arm["not_sent"],
                arm["n"]) == (12, 12, 0, 0, 0)
    assert all(not row["parse"] for row in report["rows"])
    assert all(not row["full_compliance"]
               for row in report["rows"])
    assert all(j["status"] == "infra_failure"
               for j in report["journal"])

    ticks = iter([0.0] + [10000.0] * 40)
    report = run_triplet_real(
        records, anchor, _reference_backend(records, []),
        provenance=_fake_provenance(),
        monotonic=lambda: next(ticks))
    # Échéance avant envoi : résumé sans panne.
    assert report["fake_backend"] is True
    assert report["aggregate"]["total"]["infra_failure"] == 0
    total = report["aggregate"]["total"]
    assert (total["scheduled"], total["attempted"],
            total["completed"], total["not_sent"],
            total["n"]) == (24, 0, 0, 24, 0)
    for arm in report["aggregate"]["by_condition"].values():
        assert (arm["scheduled"], arm["attempted"],
                arm["completed"], arm["not_sent"],
                arm["n"]) == (12, 0, 0, 12, 0)
    assert report["generations_not_sent"] == 24
    assert report["generations_infra_failure"] == 0
    assert all(j["stop_reason"] ==
               "wall_clock_budget_exceeded"
               for j in report["journal"])


def test_bad_provenance_or_anchor_refused_before_call():
    records, anchor = load_triplet_panel()
    calls = []

    def backend(request, settings):
        calls.append(request)
        return {"text": "", "stop_reason": "stop",
                "tokens": 0}

    # Backend injecté + provenance réelle : refusé, le
    # marqueur factice par défaut ne se mélange pas au réel.
    with pytest.raises(ValueError, match="provenance"):
        run_triplet_real(
            records, anchor, backend,
            provenance=expected_triplet_provenance(8123))
    # Backend injecté se déclarant réel, même avec la
    # provenance réelle exacte : refusé sans l'étiquette
    # de llama_triplet_backend.
    with pytest.raises(ValueError, match="injecté"):
        run_triplet_real(
            records, anchor, backend,
            provenance=expected_triplet_provenance(8123),
            fake_backend=False)
    # Provenance factice altérée et marqueur non booléen.
    prov = dict(_fake_provenance(), environment="real")
    with pytest.raises(ValueError, match="provenance"):
        run_triplet_real(records, anchor, backend,
                         provenance=prov)
    with pytest.raises(ValueError, match="booléen strict"):
        run_triplet_real(records, anchor, backend,
                         provenance=_fake_provenance(),
                         fake_backend="false")
    tampered = copy.deepcopy(anchor)
    schedule = tampered["manifest"]["condition_schedule"]
    schedule[0], schedule[1] = schedule[1], schedule[0]
    with pytest.raises(ValueError, match="fail-closed"):
        run_triplet_real(
            records, tampered, backend,
            provenance=_fake_provenance())
    assert calls == []


def test_llama_triplet_backend_tags_real_without_generation(
        monkeypatch):
    # Seul le chemin llama étiquette fake_backend=False ;
    # transport remplacé, aucun serveur, aucune génération.
    import shion_data.loop_failure_diagnostic_real as loop_real

    def plain_backend(request, settings):
        raise AssertionError("aucun appel attendu")

    @contextlib.contextmanager
    def fake_transport(*args, **kwargs):
        yield plain_backend

    monkeypatch.setattr(
        loop_real, "llama_loop_backend", fake_transport)
    with llama_triplet_backend("x.gguf", "llama-server") \
            as backend:
        assert backend is plain_backend
        assert backend.fake_backend is False


def test_preflight_no_generation_sparse(tmp_path):
    gguf = tmp_path / "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    with open(gguf, "wb") as handle:
        handle.write(b"GGUF")
        handle.truncate(QWEN_ARTIFACT["byte_size"])
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    records, anchor = load_triplet_panel()
    result = preflight_triplet_real(
        str(gguf), str(server),
        checkout_fn=lambda: {"checkout_sha256": "a" * 64,
                             "tracked_files": 1,
                             "clean": True},
        version_runner=lambda path: "version: 13525 "
                                    "(a902b6a89)",
        mem_reader=lambda: 8 << 30,
        hash_fn=lambda path: QWEN_ARTIFACT["sha256"])
    assert result["generation_performed"] is False
    assert result["schedule_generations"] == 24
    assert result["manifest_sha256"] == \
        anchor["manifest_sha256"]
    assert result["settings"] == PINNED_SETTINGS
    assert result["budget"] == BUDGET
    assert result["scorer_sha256"] == scorer_identity()


def test_cli_refuses_without_confirmation_and_write_guards(
        tmp_path):
    with pytest.raises(SystemExit, match="non confirmée"):
        main(["--run-qwen-triplet", "--gguf", "x",
              "--llama-server", "y"])
    with pytest.raises(SystemExit, match="non confirmé"):
        main(["--preflight-qwen", "--gguf", "x",
              "--llama-server", "y"])
    records, anchor = load_triplet_panel()
    report = run_triplet_real(
        records, anchor, _reference_backend(records, []),
        provenance=_fake_provenance())
    out = tmp_path / "rapport.json"
    write_report(report, str(out))
    with pytest.raises(FileExistsError):
        write_report(report, str(out))
    for protected in (
            "triplet_diagnostic_panel_manifest.json",
            "triplet_diagnostic_dry_run_fake_report.json",
            "loop_failure_diagnostic_real_report.json",
            "qwen_micro_comparison_report.json"):
        with pytest.raises(ValueError, match="protégée"):
            write_report(report, str(tmp_path / protected))
    assert os.path.exists(out)


def test_output_reserved_before_backend_zero_call_witness(
        tmp_path, capsys):
    # Même garde que les boucles (Ylan 6427729108) :
    # destination réservée avant backend ; existante ou
    # protégée = zéro appel loader/factory/runner.
    calls = {"loader": 0, "factory": 0, "runner": 0}

    def loader():
        calls["loader"] += 1
        return load_triplet_panel()

    class FakeBackend:
        provenance = _fake_provenance()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def factory(*args, **kwargs):
        calls["factory"] += 1
        return FakeBackend()

    def runner(records, anchor, backend, provenance=None,
               fake_backend=None):
        calls["runner"] += 1
        assert os.path.exists(out)
        # Chemin injecté : la CLI impose le factice.
        assert fake_backend is True
        assert provenance == _fake_provenance()
        arm = {"scheduled": 12, "attempted": 12,
               "completed": 12, "not_sent": 0, "n": 12}
        family_arm = {"scheduled": 3, "attempted": 3,
                      "completed": 3, "not_sent": 0, "n": 3}
        return {"mode": "triplet_diagnostic_real",
                "fake_backend": fake_backend,
                "scheduled_generations": 24,
                "generations": 24,
                "generations_attempted": 24,
                "generations_completed": 24,
                "generations_not_sent": 0,
                "generations_infra_failure": 0,
                "aggregate": {
                    "by_condition": {
                        "no_reminder": dict(arm),
                        "syntax_reminder": dict(arm)},
                    "by_family_condition": {
                        "assignment_only": {
                            "no_reminder":
                                dict(family_arm),
                            "syntax_reminder":
                                dict(family_arm)}}}}

    existing = tmp_path / "rapport.json"
    existing.write_text("{}\n", encoding="utf-8")
    for out in (existing,
                tmp_path / "qwen_micro_comparison_report.json",
                tmp_path
                / "triplet_diagnostic_panel_manifest.json",
                tmp_path
                / "loop_failure_diagnostic_real_report.json"):
        with pytest.raises(SystemExit,
                           match="avant tout appel"):
            main(["--run-qwen-triplet",
                  "--confirm-real-generation",
                  "--gguf", "x", "--llama-server", "y",
                  "--out", str(out)],
                 backend_factory=factory, panel_loader=loader,
                 runner=runner)
    assert calls == {"loader": 0, "factory": 0, "runner": 0}
    assert existing.read_text(encoding="utf-8") == "{}\n"

    out = tmp_path / "neuf.json"
    assert main(["--run-qwen-triplet",
                 "--confirm-real-generation",
                 "--gguf", "x", "--llama-server", "y",
                 "--out", str(out)],
                backend_factory=factory, panel_loader=loader,
                runner=runner) == 0
    assert calls == {"loader": 1, "factory": 1, "runner": 1}
    assert json.loads(out.read_text(encoding="utf-8"))[
        "generations"] == 24
    summary = json.loads(capsys.readouterr().out)
    # Injecté : la CLI annonce vrai, pas false.
    assert summary["fake_backend"] is True
    assert summary["generations_attempted"] == 24
    assert summary["generations_not_sent"] == 0
    assert summary["generations_infra_failure"] == 0
    assert summary["aggregate"]["by_condition"][
        "no_reminder"]["scheduled"] == 12
    assert summary["aggregate"]["by_family_condition"][
        "assignment_only"]["syntax_reminder"][
            "completed"] == 3

    # Un runner injecté rendant fake_backend=False est
    # refusé avant écriture : la réservation reste vide.
    def lying_runner(records, anchor, backend,
                     provenance=None, fake_backend=None):
        return {"mode": "triplet_diagnostic_real",
                "fake_backend": False}

    refused = tmp_path / "refuse.json"
    with pytest.raises(SystemExit, match="fake_backend"):
        main(["--run-qwen-triplet",
              "--confirm-real-generation",
              "--gguf", "x", "--llama-server", "y",
              "--out", str(refused)],
             backend_factory=factory, panel_loader=loader,
             runner=lying_runner)
    assert refused.read_text(encoding="utf-8") == ""


def test_deadline_witness_counters_and_incomplete_pairs():
    # Ylan 6430578074 : 1 appel réel au backend factice,
    # 23 jamais envoyés, mais 24 déclarés tentés.
    records, anchor = load_triplet_panel()
    sent = []
    ticks = iter([0.0, 0.0] + [10000.0] * 40)
    report = run_triplet_real(
        records, anchor, _reference_backend(records, sent),
        provenance=_fake_provenance(),
        monotonic=lambda: next(ticks))
    assert len(sent) == 1
    assert report["scheduled_generations"] == 24
    assert report["generations"] == 1
    assert report["generations_attempted"] == 1
    assert report["generations_completed"] == 1
    assert report["generations_not_sent"] == 23
    assert report["generations_infra_failure"] == 0
    journal = report["journal"]
    assert journal[0]["sent"] is True
    assert journal[0]["attempt"] == 1
    assert journal[0]["status"] == "completed"
    assert all(j["sent"] is False and j["attempt"] == 0
               and j["status"] == "not_sent_wall_clock"
               for j in journal[1:])
    # Résumé affiché : les 23 non envoyées ne sont pas
    # des pannes (rejeu Ylan, 107 tests).
    assert report["aggregate"]["total"][
        "infra_failure"] == 0
    assert all(
        report["aggregate"]["by_condition"][condition][
            "infra_failure"] == 0
        for condition in ("no_reminder", "syntax_reminder"))
    assert all(row["infra_failure"] is False
               for row in report["rows"][1:])
    paired = report["aggregate"]["paired_reminder_effect"][
        "full_compliance"]
    assert paired["n_complete_pairs"] == 0
    assert paired["n_incomplete_pairs"] == 12
    assert paired["n_cases"] == 0
    assert paired["gained_with_reminder"] == 0
    assert paired["lost_with_reminder"] == 0
    assert len(paired["incomplete_case_ids"]) == 12
    # Ylan 6430645868 : aucun bras n'annonce n=12 avec une
    # seule réponse mesurable. Premier cas du calendrier :
    # assignment_only / syntax_reminder.
    assert report["fake_backend"] is True
    agg = report["aggregate"]
    assert _denominators(agg["total"]) == (24, 1, 1, 23, 1)
    assert _denominators(
        agg["by_condition"]["syntax_reminder"]) == \
        (12, 1, 1, 11, 1)
    assert _denominators(
        agg["by_condition"]["no_reminder"]) == \
        (12, 0, 0, 12, 0)
    for category, arms in agg["by_family_condition"].items():
        for condition, arm in arms.items():
            expected = (3, 1, 1, 2, 1) if (
                category == "assignment_only"
                and condition == "syntax_reminder") \
                else (3, 0, 0, 3, 0)
            assert _denominators(arm) == expected, (
                category, condition)


def test_deadline_exception_variant_no_measurable_response():
    # Variante exception (Ylan 6430645868) : 1 tentée en
    # panne, 23 non envoyées, 0 réponse mesurable. Tentée
    # != terminée != n, par bras et par famille.
    records, anchor = load_triplet_panel()
    calls = []

    def broken(request, settings):
        calls.append(request["id"])
        raise RuntimeError("panne factice")

    ticks = iter([0.0, 0.0] + [10000.0] * 40)
    report = run_triplet_real(
        records, anchor, broken,
        provenance=_fake_provenance(),
        monotonic=lambda: next(ticks))
    assert len(calls) == 1
    assert report["fake_backend"] is True
    assert report["scheduled_generations"] == 24
    assert report["generations_attempted"] == 1
    assert report["generations_completed"] == 0
    assert report["generations_not_sent"] == 23
    assert report["generations_infra_failure"] == 1
    agg = report["aggregate"]
    assert _denominators(agg["total"]) == (24, 1, 0, 23, 0)
    assert agg["total"]["infra_failure"] == 1
    assert _denominators(
        agg["by_condition"]["syntax_reminder"]) == \
        (12, 1, 0, 11, 0)
    assert agg["by_condition"]["syntax_reminder"][
        "infra_failure"] == 1
    assert _denominators(
        agg["by_condition"]["no_reminder"]) == \
        (12, 0, 0, 12, 0)
    assert agg["by_condition"]["no_reminder"][
        "infra_failure"] == 0
    for category, arms in agg["by_family_condition"].items():
        for condition, arm in arms.items():
            hit = category == "assignment_only" \
                and condition == "syntax_reminder"
            expected = (3, 1, 0, 2, 0) if hit \
                else (3, 0, 0, 3, 0)
            assert _denominators(arm) == expected, (
                category, condition)
            assert arm["infra_failure"] == (1 if hit else 0)
    paired = agg["paired_reminder_effect"]["full_compliance"]
    assert paired["n_complete_pairs"] == 0
    assert paired["n_incomplete_pairs"] == 12
    assert paired["n_cases"] == 0
