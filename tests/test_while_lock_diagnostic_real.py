"""Passage réel simulé WHILE (Ylan 6432595148, 6433033131,
6433141594).

Rejeu 90a1d9d 81/81 à blanc ; mode réel absent donc non
validé. Témoins simulés uniquement (backend injecté,
aucun modèle, aucune génération) : arrêt partiel avec
tentatives, réponses mesurées, échecs techniques,
non-envoyés et paires complètes décomptés séparément ;
réservation avant activation ; motifs d'arrêt reconnus
seulement, motif brut jamais journalisé ; publication
atomique des instantanés (interruption pendant la
publication, SIGKILL réel inclus, laisse le précédent
instantané intact) ; export checkpoint hors-cloud par
requête vers un répertoire fourni par l'opérateur
(Axel 2026-12-21, aucun envoi externe, échec = arrêt
avant la requête suivante).
"""
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys

import pytest

from shion_data.while_lock_diagnostic_dry_run import (
    load_while_panel)
from shion_data.while_lock_diagnostic_real import (
    BUDGET, CHECKPOINT_EXPORT_ENV_VAR, _dump_report,
    expected_while_provenance, main, reserve_output,
    run_while_real, scorer_identity,
    validate_checkpoint_export_dir)


@pytest.fixture(autouse=True)
def _no_ambient_checkpoint_export(monkeypatch):
    # Isolation : un export configuré dans l'environnement
    # de l'opérateur ne doit pas fuiter dans les témoins.
    monkeypatch.delenv(
        CHECKPOINT_EXPORT_ENV_VAR, raising=False)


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

    ticks = {"t": 0.0, "after_seventh": 0}

    def monotonic():
        # Échéance atteinte après 7 tentatives rendues :
        # le contrôle post-réponse de la 7e est encore dans
        # le budget, les contrôles avant requête 8+
        # dépassent le budget (non-envoyées).
        if len(calls) >= 7:
            ticks["after_seventh"] += 1
            if ticks["after_seventh"] > 1:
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


def test_cli_invalid_anchor_zero_activation_zero_call(tmp_path):
    # Ylan 6433033131 point 1 : ancre invalide fournie par
    # le chargeur simulé -> validation finale avant
    # ouverture du backend, 0 activation, 0 appel.
    import copy
    records, anchor = load_while_panel()
    tampered = copy.deepcopy(anchor)
    tampered["manifest_sha256"] = "0" * 64
    opened, calls = [], []

    @contextlib.contextmanager
    def factory(gguf, server, port=0):
        opened.append(True)
        backend = _reference_backend(records, calls)
        backend.provenance = _fake_provenance()
        yield backend

    out = tmp_path / "invalid-anchor.json"
    with pytest.raises(SystemExit, match="avant activation"):
        main(["--run-qwen-while",
              "--confirm-real-generation",
              "--gguf", "x.gguf",
              "--llama-server", "llama-server",
              "--out", str(out)],
             backend_factory=factory,
             panel_loader=lambda: (records, tampered))
    assert opened == []
    assert calls == []


def test_in_flight_overrun_not_measured_timeout_capped():
    # Ylan 6433033131 point 2 : réponse rendue après
    # l'échéance (5 500 s > 5 400 s) non mesurée,
    # dépassement en vol distinct, reste non-envoyé ;
    # timeout transport plafonné au budget restant.
    records, anchor = load_while_panel()
    by_id = {r["id"]: r for r in records}
    caps, calls = [], []
    clock = {"t": 0.0}

    def backend(request, settings, timeout_seconds=None):
        calls.append(request["case_id"])
        caps.append(timeout_seconds)
        if len(calls) == 1:
            clock["t"] += 5300.0
        else:
            clock["t"] += 150.0
        return {"text": by_id[request["case_id"]][
                    "messages"][2]["content"],
                "stop_reason": "stop", "tokens": 42}

    report = run_while_real(
        records, anchor, backend,
        provenance=_fake_provenance(),
        monotonic=lambda: clock["t"])
    # 1re requête : plafond épinglé 180 s ; 2e : budget
    # restant 100 s seulement.
    assert caps == [180, 100.0]
    assert report["partial"] is False
    assert report["generations_attempted"] == 2
    assert report["generations_measured"] == 1
    assert report["generations_wall_clock_overrun"] == 1
    assert report["generations_infra_failure"] == 0
    assert report["generations_not_sent"] == 22
    assert report["complete_pairs"] == 0
    journal = report["journal"]
    assert journal[0]["status"] == "completed"
    assert journal[1]["status"] == \
        "wall_clock_overrun_in_flight"
    assert journal[1]["stop_reason"] == \
        "wall_clock_budget_exceeded_in_flight"
    assert journal[1]["attempt"] == 1
    assert journal[1]["completed"] is False
    assert all(j["status"] == "not_sent_wall_clock"
               for j in journal[2:])
    agg = report["aggregate"]["total"]
    assert agg["n"] == 1
    assert agg["wall_clock_overrun"] == 1
    assert agg["infra_failure"] == 0
    assert agg["not_sent"] == 22
    # Texte de la réponse en dépassement écarté du score.
    assert report["rows"][1]["full_compliance"] is False
    assert report["rows"][1]["infra_failure"] is False


def test_in_flight_timeout_exception_is_overrun_not_infra():
    records, anchor = load_while_panel()
    clock = {"t": 0.0}

    def backend(request, settings, timeout_seconds=None):
        clock["t"] = BUDGET["wall_clock_max_seconds"] + 100.0
        raise TimeoutError("transport simulé")

    report = run_while_real(
        records, anchor, backend,
        provenance=_fake_provenance(),
        monotonic=lambda: clock["t"])
    assert report["generations_attempted"] == 1
    assert report["generations_measured"] == 0
    assert report["generations_wall_clock_overrun"] == 1
    assert report["generations_infra_failure"] == 0
    assert report["generations_not_sent"] == 23
    assert "transport simulé" not in json.dumps(report)


def test_cli_partial_report_durable_on_interruption(tmp_path):
    # Interruption pendant la 3e requête : la réservation
    # contient le rapport partiel récupérable (2 mesurées,
    # 1 en cours tentée, reste non-envoyé), pas un vide.
    records, anchor = load_while_panel()
    by_id = {r["id"]: r for r in records}
    calls = []

    def backend(request, settings, timeout_seconds=None):
        calls.append(request["case_id"])
        if len(calls) == 3:
            raise KeyboardInterrupt
        return {"text": by_id[request["case_id"]][
                    "messages"][2]["content"],
                "stop_reason": "stop", "tokens": 42}

    backend.provenance = _fake_provenance()

    @contextlib.contextmanager
    def factory(gguf, server, port=0):
        yield backend

    out = tmp_path / "partial.json"
    with pytest.raises(KeyboardInterrupt):
        main(["--run-qwen-while",
              "--confirm-real-generation",
              "--gguf", "x.gguf",
              "--llama-server", "llama-server",
              "--out", str(out)],
             backend_factory=factory)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["partial"] is True
    assert report["fake_backend"] is True
    assert report["scheduled_generations"] == 24
    assert report["generations_attempted"] == 3
    assert report["generations_measured"] == 2
    assert report["generations_in_flight"] == 1
    assert report["generations_not_sent"] == 21
    assert report["journal"][2]["status"] == "in_flight"
    assert report["journal"][2]["attempt"] == 1
    assert all(j["status"] == "not_sent_partial_snapshot"
               for j in report["journal"][3:])


def test_atomic_publication_successive_partial_then_final(tmp_path):
    # Ylan 6433141594 : publications successives nominales
    # (partiel puis final) sur la destination réservée,
    # aucun temporaire résiduel, réservation exclusive
    # toujours refusée sur le même chemin (destination
    # existante) même après remplacement atomique.
    out = tmp_path / "report.json"
    with reserve_output(str(out)) as destination:
        assert destination == str(out)
        _dump_report({"partial": True, "snapshot": 1},
                     destination)
        assert json.loads(out.read_text(
            encoding="utf-8")) == {
                "partial": True, "snapshot": 1}
        with pytest.raises(FileExistsError):
            with reserve_output(str(out)):
                pass
        _dump_report({"partial": False, "snapshot": 2},
                     destination)
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "partial": False, "snapshot": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "report.json"]


def test_atomic_publication_failure_keeps_previous_snapshot(
        tmp_path, monkeypatch):
    # Interruption simulée pendant la publication du 2e
    # instantané : écriture partielle du temporaire puis
    # échec. Le 1er instantané reste lisible et intact
    # (octets identiques) à la destination, le temporaire
    # est nettoyé, et une publication ultérieure réussit.
    out = tmp_path / "report.json"
    with reserve_output(str(out)) as destination:
        _dump_report({"partial": True, "snapshot": 1},
                     destination)
        published = out.read_bytes()

        def failing_dump(obj, handle, **kwargs):
            handle.write('{"partial": false, "snapshot": 2')
            handle.flush()
            raise OSError("interruption simulée en "
                          "publication")

        monkeypatch.setattr(
            "shion_data.while_lock_diagnostic_real"
            ".json.dump", failing_dump)
        with pytest.raises(OSError):
            _dump_report({"partial": False, "snapshot": 2},
                         destination)
        monkeypatch.undo()
        assert out.read_bytes() == published
        assert json.loads(out.read_text(
            encoding="utf-8")) == {
                "partial": True, "snapshot": 1}
        assert sorted(p.name for p in tmp_path.iterdir()) \
            == ["report.json"]
        _dump_report({"partial": False, "snapshot": 2},
                     destination)
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "partial": False, "snapshot": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "report.json"]


def test_atomic_publication_sigkill_keeps_previous_snapshot(
        tmp_path):
    # Témoin processus réel (Ylan 6433141594) : SIGKILL
    # pendant l'écriture du temporaire de la 2e
    # publication (déclenché déterministiquement dans
    # json.dump, après écriture partielle du temporaire).
    # Le 1er instantané reste intact et lisible à la
    # destination ; l'orphelin éventuel est distinct de la
    # destination et jamais relu ; pas de relance sur le
    # même chemin (réservation toujours refusée).
    out = tmp_path / "report.json"
    repo = os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))
    child = (
        "import json, os, signal, sys\n"
        "from shion_data.while_lock_diagnostic_real "
        "import reserve_output, _dump_report\n"
        "out = sys.argv[1]\n"
        "with reserve_output(out) as destination:\n"
        "    _dump_report({'partial': True, 'snapshot': 1},"
        " destination)\n"
        "    def dying(obj, handle, **kwargs):\n"
        "        handle.write('{\"partial\": false, "
        "\"snapshot\": 2')\n"
        "        handle.flush()\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    json.dump = dying\n"
        "    _dump_report({'partial': False, "
        "'snapshot': 2}, destination)\n")
    env = dict(os.environ, PYTHONPATH=repo)
    proc = subprocess.run(
        [sys.executable, "-c", child, str(out)],
        cwd=repo, env=env, capture_output=True, text=True,
        timeout=60)
    assert proc.returncode == -signal.SIGKILL, proc.stderr
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "partial": True, "snapshot": 1}
    leftovers = [p.name for p in tmp_path.iterdir()
                 if p.name != "report.json"]
    # Orphelin après SIGKILL acceptable seulement s'il est
    # distinct de la destination (temporaire voisin), et
    # la destination ne contient jamais son contenu partiel.
    assert all(name.startswith(".report.json.")
               and name.endswith(".tmp")
               for name in leftovers)
    with pytest.raises(FileExistsError):
        with reserve_output(str(out)):
            pass


def _export_cli_factory(records, calls, opened=None):
    @contextlib.contextmanager
    def factory(gguf, server, port=0):
        if opened is not None:
            opened.append(True)
        backend = _reference_backend(records, calls)
        backend.provenance = _fake_provenance()
        yield backend
    return factory


def _run_cli(out, factory, *extra):
    return main(
        ["--run-qwen-while", "--confirm-real-generation",
         "--gguf", "x.gguf", "--llama-server", "llama-server",
         "--out", str(out), *extra],
        backend_factory=factory)


def test_checkpoint_export_nominal_per_request(tmp_path):
    # Export nominal simulé : in_flight avant chaque appel
    # + après chaque entrée + final = 49 checkpoints,
    # séquence monotone, sidecars sha256 exacts, dernier
    # checkpoint octet pour octet égal à la destination.
    records, anchor = load_while_panel()
    calls = []
    export_dir = tmp_path / "external"
    export_dir.mkdir()
    out = tmp_path / "report.json"
    assert _run_cli(
        out, _export_cli_factory(records, calls),
        "--checkpoint-export-dir", str(export_dir)) == 0
    assert len(calls) == 24
    manifest = json.loads((
        export_dir / "report.json.checkpoint-manifest.json"
    ).read_text(encoding="utf-8"))
    assert manifest["mode"] == "while_lock_checkpoint_export"
    assert manifest["fake_backend"] is True
    assert manifest["latest_sequence"] == 49
    entries = manifest["checkpoints"]
    assert [e["sequence"] for e in entries] == \
        list(range(1, 50))
    for entry in entries:
        data = (export_dir / entry["file"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert entry["sha256"] == digest
        assert entry["bytes"] == len(data)
        sidecar = (export_dir
                   / (entry["file"] + ".sha256")).read_text(
                       encoding="utf-8")
        assert sidecar == "%s  %s\n" % (digest, entry["file"])
    # 1 = in_flight de la 1re requête, 2 = après la 1re
    # entrée, 49 = rapport final non partiel.
    assert (entries[0]["partial"],
            entries[0]["generations_attempted"],
            entries[0]["generations_completed"],
            entries[0]["generations_in_flight"]) == \
        (True, 1, 0, 1)
    assert (entries[1]["generations_attempted"],
            entries[1]["generations_completed"],
            entries[1]["generations_in_flight"]) == (1, 1, 0)
    assert entries[-1]["partial"] is False
    assert entries[-1]["generations_completed"] == 24
    assert (export_dir / entries[-1]["file"]).read_bytes() \
        == out.read_bytes()
    # Aucun temporaire résiduel, aucun texte brut de
    # référence dans le manifeste d'export.
    assert not [p.name for p in export_dir.iterdir()
                if p.name.endswith(".tmp")]
    reference = records[0]["messages"][2]["content"]
    assert reference not in json.dumps(manifest)


def test_checkpoint_export_refusals_before_activation(
        tmp_path):
    # Chemin dans le checkout, confondu avec la
    # destination, la contenant, inexistant (montage
    # absent) ou lien vers le checkout : refus avant
    # réservation/panel/backend, destination non brûlée.
    records, anchor = load_while_panel()
    repo = os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))
    inside_repo = os.path.join(repo, "shion_data", "data")
    link = tmp_path / "link-to-repo"
    link.symlink_to(inside_repo, target_is_directory=True)
    cases = []
    out = tmp_path / "report.json"
    cases.append((inside_repo, out))
    cases.append((str(link), out))
    cases.append((str(tmp_path), out))  # = dir destination
    cases.append((str(tmp_path / "absent-mount"), out))
    nested_out = tmp_path / "sub" / "report.json"
    cases.append((str(tmp_path), nested_out))  # contient dest
    for export_dir, destination in cases:
        opened, calls = [], []
        with pytest.raises(SystemExit):
            _run_cli(
                destination,
                _export_cli_factory(records, calls, opened),
                "--checkpoint-export-dir", export_dir)
        assert opened == []
        assert calls == []
        assert not destination.exists()
    # La sonde de validation ne laisse aucun fichier.
    clean = tmp_path / "clean"
    clean.mkdir()
    assert validate_checkpoint_export_dir(
        str(clean), str(out)) == str(clean)
    assert list(clean.iterdir()) == []


def test_real_run_without_checkpoint_export_refused(
        tmp_path):
    # Sans injection (chemin réel) et sans export explicite :
    # refus avant réservation et chargement du modèle.
    out = tmp_path / "real.json"
    with pytest.raises(SystemExit, match="checkpoint-export"):
        main(["--run-qwen-while",
              "--confirm-real-generation",
              "--gguf", "x.gguf",
              "--llama-server", "llama-server",
              "--out", str(out)])
    assert not out.exists()


def test_checkpoint_export_env_and_divergence(
        tmp_path, monkeypatch):
    records, anchor = load_while_panel()
    export_dir = tmp_path / "external"
    export_dir.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv(
        CHECKPOINT_EXPORT_ENV_VAR, str(export_dir))
    # CLI divergent de l'environnement : refus, zéro appel.
    opened, calls = [], []
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="divergent"):
        _run_cli(out, _export_cli_factory(
            records, calls, opened),
            "--checkpoint-export-dir", str(other))
    assert opened == [] and calls == []
    assert not out.exists()
    # Environnement seul : export appliqué.
    calls = []
    assert _run_cli(
        out, _export_cli_factory(records, calls)) == 0
    manifest = json.loads((
        export_dir / "report.json.checkpoint-manifest.json"
    ).read_text(encoding="utf-8"))
    assert manifest["latest_sequence"] == 49


def test_checkpoint_export_failure_stops_before_next(
        tmp_path, monkeypatch):
    # Échec d'export simulé : (a) sur l'in_flight de la 2e
    # requête (checkpoint 3) = 2e requête jamais envoyée ;
    # (b) après la 1re entrée (checkpoint 2) = arrêt aussi,
    # manifeste arrêté au dernier export validé.
    import shion_data.while_lock_diagnostic_real as real
    records, anchor = load_while_panel()
    original = real._atomic_write_bytes
    for failing, expected_calls, latest in (
            ("checkpoint-0003", 1, 2),
            ("checkpoint-0002", 1, 1)):
        def flaky(directory, basename, data,
                  _failing=failing):
            if _failing in basename:
                raise OSError("montage simulé perdu")
            return original(directory, basename, data)
        monkeypatch.setattr(
            real, "_atomic_write_bytes", flaky)
        export_dir = tmp_path / ("external-" + failing)
        export_dir.mkdir()
        out = tmp_path / (
            "report-%s.json" % failing[-4:])
        calls = []
        with pytest.raises(SystemExit, match="export"):
            _run_cli(
                out, _export_cli_factory(records, calls),
                "--checkpoint-export-dir", str(export_dir))
        monkeypatch.undo()
        assert len(calls) == expected_calls
        manifest = json.loads((
            export_dir
            / (out.name + ".checkpoint-manifest.json")
        ).read_text(encoding="utf-8"))
        assert manifest["latest_sequence"] == latest
        # La destination locale garde le dernier instantané
        # publié (in_flight 2 pour (a), 1 mesurée pour (b)).
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["partial"] is True
        assert report["generations_attempted"] == \
            (2 if failing.endswith("0003") else 1)
        assert report["generations_completed"] == 1


def test_checkpoint_export_refuses_mixing_runs(tmp_path):
    # Checkpoints d'un run précédent pour la même
    # destination : refus avant activation, pas d'écrasement.
    records, anchor = load_while_panel()
    export_dir = tmp_path / "external"
    export_dir.mkdir()
    stale = export_dir / "report.json.checkpoint-0001.json"
    stale.write_text("{}", encoding="utf-8")
    opened, calls = [], []
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="mélanger"):
        _run_cli(out, _export_cli_factory(
            records, calls, opened),
            "--checkpoint-export-dir", str(export_dir))
    assert opened == [] and calls == []
    assert not out.exists()
    assert stale.read_text(encoding="utf-8") == "{}"
