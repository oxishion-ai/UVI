"""Passage réel simulé WHILE (Ylan 6432595148).

Rejeu 90a1d9d 81/81 à blanc ; mode réel absent donc non
validé. Témoins simulés uniquement (backend injecté,
aucun modèle, aucune génération) : arrêt partiel avec
tentatives, réponses mesurées, échecs techniques,
non-envoyés et paires complètes décomptés séparément ;
réservation avant activation ; motifs d'arrêt reconnus
seulement, motif brut jamais journalisé.
"""
import contextlib
import json

import pytest

from shion_data.while_lock_diagnostic_dry_run import (
    load_while_panel)
from shion_data.while_lock_diagnostic_real import (
    BUDGET, expected_while_provenance, main,
    run_while_real, scorer_identity)


def _fake_provenance():
    return expected_while_provenance(fake_backend=True)


def _reference_backend(records, calls):
    by_id = {r["id"]: r for r in records}

    def backend(request, settings):
        calls.append(request["case_id"])
        return {
            "text": by_id[request["case_id"]]["messages"][2][
                "content"],
            "stop_reason": "stop", "tokens": 42}
    return backend


def test_simulated_real_nominal_24_measured_12_pairs():
    records, anchor = load_while_panel()
    calls = []
    report = run_while_real(
        records, anchor, _reference_backend(records, calls),
        provenance=_fake_provenance())
    assert report["mode"] == "while_lock_diagnostic_real"
    assert report["fake_backend"] is True
    assert report["generation_performed"] is False
    assert report["model_score"] is False
    assert report["budget"] == BUDGET
    assert report["scorer_sha256"] == scorer_identity()
    assert report["provenance"] == {
        "mode": "fake", "backend": "qwen2_5_coder_7b",
        "environment": "local_fake"}
    assert len(calls) == 24
    assert report["scheduled_generations"] == 24
    assert report["generations_attempted"] == 24
    assert report["generations_completed"] == 24
    assert report["generations_measured"] == 24
    assert report["generations_not_sent"] == 0
    assert report["generations_infra_failure"] == 0
    assert report["complete_pairs"] == 12
    assert report["incomplete_pairs"] == 0
    agg = report["aggregate"]
    assert agg["total"]["full_compliance"] == 24
    assert agg["total"]["n"] == 24
    for condition in ("grouped_reminder",
                      "grouped_plus_invariant"):
        arm = agg["by_condition"][condition]
        assert (arm["scheduled"], arm["attempted"],
                arm["completed"], arm["measured"],
                arm["infra_failure"], arm["not_sent"],
                arm["n"]) == (12, 12, 12, 12, 0, 0, 12)
    paired = agg["paired_invariant_effect"]["full_compliance"]
    assert paired["n_complete_pairs"] == 12
    assert paired["n_incomplete_pairs"] == 0
    assert paired["incomplete_case_ids"] == []
    for entry in report["journal"]:
        assert entry["attempt"] == 1
        assert entry["status"] == "completed"
        assert entry["stop_reason"] == "stop"
        probes = entry["diagnostics"][
            "semantic_probe_diagnostics"]
        assert probes[-2]["probe"] == "zero_turn"
        assert probes[-1]["probe"] == "one_turn"


def test_simulated_partial_stop_counters_separate():
    # Arrêt partiel simulé : 5 réponses mesurées, 1 échec
    # technique (exception), 1 motif d'arrêt non reconnu
    # (échec technique, brut jamais journalisé), puis
    # échéance murale : le reste est non-envoyé.
    records, anchor = load_while_panel()
    by_id = {r["id"]: r for r in records}
    calls = []

    def backend(request, settings):
        calls.append(request["case_id"])
        n = len(calls)
        if n == 6:
            raise RuntimeError("panne simulée")
        if n == 7:
            return {"text": by_id[request["case_id"]][
                        "messages"][2]["content"],
                    "stop_reason": "motif-brut-secret-xyz",
                    "tokens": 10}
        return {"text": by_id[request["case_id"]][
                    "messages"][2]["content"],
                "stop_reason": "length" if n == 5 else "stop",
                "tokens": 42}

    ticks = {"t": 0.0}

    def monotonic():
        # Échéance atteinte après 7 tentatives : les
        # contrôles avant requête 8+ dépassent le budget.
        if len(calls) >= 7:
            return BUDGET["wall_clock_max_seconds"] + 1.0
        return ticks["t"]

    report = run_while_real(
        records, anchor, backend,
        provenance=_fake_provenance(), monotonic=monotonic)
    assert len(calls) == 7
    assert report["scheduled_generations"] == 24
    assert report["generations_attempted"] == 7
    assert report["generations_completed"] == 5
    assert report["generations_measured"] == 5
    assert report["generations_infra_failure"] == 2
    assert report["generations_not_sent"] == 17
    # 2 paires complètes (4 premières requêtes), le reste
    # incomplet et listé, jamais dans gagné/perdu.
    assert report["complete_pairs"] == 2
    assert report["incomplete_pairs"] == 10
    agg = report["aggregate"]
    assert agg["total"]["n"] == 5
    assert agg["total"]["full_compliance"] == 5
    assert agg["total"]["infra_failure"] == 2
    paired = agg["paired_invariant_effect"]["full_compliance"]
    assert paired["n_cases"] == 2
    assert len(paired["incomplete_case_ids"]) == 10
    journal = report["journal"]
    assert [j["status"] for j in journal[:7]] == (
        ["completed"] * 5 + ["infra_failure"] * 2)
    assert journal[4]["stop_reason"] == "length"
    assert all(j["status"] == "not_sent_wall_clock"
               and j["attempt"] == 0
               and j["stop_reason"]
               == "wall_clock_budget_exceeded"
               for j in journal[7:])
    rows = report["rows"]
    assert all(r["infra_failure"] is False
               for r in rows[7:])
    assert [r["infra_failure"] for r in rows[5:7]] == \
        [True, True]
    # Motif brut et texte de réponse jamais journalisés.
    dumped = json.dumps(report, ensure_ascii=False)
    assert "motif-brut-secret-xyz" not in dumped
    assert "panne simulée" not in dumped


def test_injected_backend_cannot_claim_real():
    records, anchor = load_while_panel()
    calls = []
    with pytest.raises(ValueError):
        run_while_real(
            records, anchor,
            _reference_backend(records, calls),
            provenance=expected_while_provenance(8123),
            fake_backend=False)
    assert calls == []
    with pytest.raises(ValueError):
        run_while_real(
            records, anchor,
            _reference_backend(records, calls),
            provenance={"mode": "fake"})
    assert calls == []


def test_cli_reservation_before_activation_zero_call(tmp_path):
    # Sortie existante ou protégée : refus avant chargement
    # du panel et ouverture du backend, zéro activation.
    existing = tmp_path / "report.json"
    existing.write_text("{}", encoding="utf-8")
    for out in (str(existing),
                str(tmp_path
                    / "while_lock_diagnostic_panel_manifest.json")):
        opened = []

        @contextlib.contextmanager
        def factory(gguf, server, port=0):
            opened.append(True)
            yield None

        with pytest.raises(SystemExit):
            main(["--run-qwen-while",
                  "--confirm-real-generation",
                  "--gguf", "x.gguf",
                  "--llama-server", "llama-server",
                  "--out", out],
                 backend_factory=factory,
                 panel_loader=lambda: opened.append("panel"))
        assert opened == []


def test_cli_simulated_passage_writes_fake_report(tmp_path):
    records, anchor = load_while_panel()
    calls = []

    @contextlib.contextmanager
    def factory(gguf, server, port=0):
        backend = _reference_backend(records, calls)
        backend.provenance = _fake_provenance()
        yield backend

    out = tmp_path / "simulated.json"
    assert main(["--run-qwen-while",
                 "--confirm-real-generation",
                 "--gguf", "x.gguf",
                 "--llama-server", "llama-server",
                 "--out", str(out)],
                backend_factory=factory) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["fake_backend"] is True
    assert report["generation_performed"] is False
    assert report["generations_measured"] == 24
    assert report["complete_pairs"] == 12
    assert len(calls) == 24


def test_cli_without_confirmation_no_activation(tmp_path):
    opened = []

    @contextlib.contextmanager
    def factory(gguf, server, port=0):
        opened.append(True)
        yield None

    with pytest.raises(SystemExit):
        main(["--run-qwen-while", "--gguf", "x.gguf",
              "--llama-server", "llama-server",
              "--out", str(tmp_path / "r.json")],
             backend_factory=factory)
    assert opened == []
    assert not (tmp_path / "r.json").exists()
