"""Point d'entrée réel distinct du lot verrou WHILE.

Ylan 6432595148 (20 déc. 2026, 22:23 Paris) : rejeu
``90a1d9d`` 81/81, index VM seule et refus de la
destination avant tout appel confirmés à blanc ; mode
réel absent, donc non validé. Prochaine vérification
demandée : passage réel simulé — arrêt partiel avec
tentatives, réponses mesurées, échecs techniques,
non-envoyés et paires complètes décomptés séparément,
même réservation avant activation et motifs d'arrêt
assainis, avant toute inférence. Ce module est cette
préparation : calendrier apparié du manifeste (12 cas,
24 requêtes, rappel groupé / rappel + invariant WHILE
alternés), identités et budget épinglés identiques aux
lots boucles/triplet, journal par sonde sémantique sans
contenu brut. Aucune génération n'est lancée par cette
préparation, aucun entraînement, banc figé fermé, anciens
lots non recyclés, Shion désactivé. Le 7B reste une
référence externe, pas une dépendance du runtime UVI.

Distinct du témoin à blanc
``while_lock_diagnostic_dry_run`` (aucun mode réel
là-bas) ; seul le transport llama-server CPU local
épinglé et les identités du comparatif sont réutilisés,
sans relancer les lots boucles ni triplet.

Compteurs séparés (arrêt partiel) : planifiées !=
tentées (envoyées, ``attempt=1``) != mesurées
(terminées, dénominateur ``n`` des scores) ; échecs
techniques (exception, réponse non conforme, motif
d'arrêt non reconnu) comptés à part, jamais confondus
avec les non-envoyés (échéance murale, ``attempt=0``) ;
paires complètes seulement dans l'effet apparié,
paires incomplètes listées. Motifs d'arrêt assainis :
seuls ``stop`` et ``length`` (finish_reason
llama-server) sont journalisés tels quels ; tout autre
motif brut est un échec technique et n'est jamais
recopié dans le journal ou le rapport. Backend injecté
= rapport factice explicite (``fake_backend`` vrai,
provenance factice, aucune génération) ; le rapport
réel exige le backend llama étiqueté. Destination
réservée en exclusif avant chargement du panel,
ouverture/activation du backend et tout appel ;
sorties protégées refusées.

Ylan 6433033131 (21 déc. 2026, 00:02 Paris) : rejeu
``78f37e1`` 87/87, compteurs d'arrêt partiel et motifs
assainis confirmés ; deux points avant de charger le
7B, traités ici sans génération : (1) validation finale
ancre/calendrier du runner AVANT ouverture du backend
au CLI (ancre invalide = 0 activation, 0 appel, même si
le chargeur injecté la fournit) ; (2) budget mural
effectif sur la requête en cours : timeout transport
plafonné au budget restant (et au timeout épinglé par
cas), réponse ou échec rendus après l'échéance comptés
``wall_clock_overrun`` distincts (tentée, non mesurée,
pas un échec technique), reste non-envoyé, et rapport
partiel durable écrit dans la réservation avant chaque
appel (entrée ``in_flight``) puis après chaque entrée,
récupérable si le processus est interrompu — un timeout
externe seul ne laisse plus la réservation vide.

Ylan 6433141594 (21 déc. 2026, 00:24 Paris) : rejeu
``ea42bc9`` 91/91, validations avant démarrage et réponse
hors délai confirmées ; reste la publication du rapport :
un SIGKILL pendant la deuxième sauvegarde (après
``truncate()``, réécriture en place) effaçait le
précédent instantané pourtant fsync, rapport final
0 octet. Publication atomique ici, sans génération :
chaque instantané partiel et le rapport final sont
écrits dans un temporaire voisin exclusif (même
répertoire), flush + fsync, ``os.replace`` atomique sur
la destination réservée, fsync du répertoire ; un
échec ou un SIGKILL pendant l'écriture du temporaire
laisse le dernier instantané publié intact à la
destination (temporaire nettoyé en échec ordinaire,
orphelin distinct et jamais relu après SIGKILL — pas
de relance depuis un fichier partiel). La réservation
exclusive de la destination avant chargement du
panel/activation du backend est inchangée : destination
existante ou protégée = refus, zéro activation/appel.

Sauvegarde hors-cloud par requête (Axel, 21 déc. 2026,
avant tout nouvel essai CPU) : aucun envoi externe ni
service — crochet d'export local seulement, vers un
répertoire externe/monté fourni par l'opérateur
(``--checkpoint-export-dir`` ou
``UVI_WHILE_CHECKPOINT_EXPORT_DIR``), obligatoire pour
une génération réelle, optionnel en passage simulé.
Chaque instantané publié à la destination (``in_flight``
avant l'appel, puis après chaque entrée, rapport final
inclus) est exporté tel quel (octets identiques) de
façon atomique avec sidecar sha256 et manifeste
d'export, fsync fichier + répertoire, séquence monotone.
Répertoire d'export refusé avant réservation du panel/
activation s'il est dans le checkout, confondu avec la
destination, inexistant (montage absent : pas de
création silencieuse sur le disque local) ou non
inscriptible (sonde fsync) ; échec d'export = arrêt
avant la requête suivante, jamais de poursuite
silencieuse. Limite honnête : le code ne peut pas
prouver que le chemin fourni est réellement hors du
cloud/de la VM — c'est à l'opérateur de fournir un
montage externe ; seuls l'extériorité au checkout, la
distinction d'avec la destination et l'écriture
durable vérifiée par empreinte sont garanties. Le
rapport exporté ne contient aucun texte brut du modèle
(inchangé).
"""
from __future__ import annotations

import argparse
import inspect
from contextlib import contextmanager
import hashlib
import json
import os
import re
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(
    HERE, "data", "while_lock_diagnostic_real_report.json")
_PROTECTED_BASENAMES = {
    "while_lock_diagnostic_panel_manifest.json",
    "while_lock_diagnostic_dry_run_fake_report.json",
    "triplet_diagnostic_panel_manifest.json",
    "triplet_diagnostic_dry_run_fake_report.json",
    "triplet_diagnostic_real_report.json",
    "loop_failure_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_dry_run_fake_journal.json",
    "loop_failure_diagnostic_real_report.json",
    "qwen_micro_comparison_panel_manifest.json",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
PRODUCER = "shion_data.while_lock_diagnostic_real"
SCHEMA_VERSION = 1
# Export checkpoint hors-cloud (Axel 21 déc. 2026) :
# chemin externe/monté fourni par l'opérateur, aucun
# service ni envoi réseau dans ce module.
CHECKPOINT_EXPORT_ENV_VAR = \
    "UVI_WHILE_CHECKPOINT_EXPORT_DIR"
CHECKPOINT_EXPORT_SCHEMA_VERSION = 1
# Budget épinglé du lot : 24 générations, aucune reprise.
BUDGET = {
    "generations": 24,
    "retries": 0,
    "repairs": 0,
    "training": 0,
    "frozen_bench_access": 0,
    "wall_clock_max_seconds": 90 * 60,
}
_CONDITIONS = ("grouped_reminder", "grouped_plus_invariant")
# Motifs d'arrêt reconnus seulement (Ylan 6432595148) :
# finish_reason llama-server/OpenAI pour ce transport.
# Tout autre motif brut = échec technique, jamais journalisé.
RECOGNIZED_STOP_REASONS = frozenset({"stop", "length"})
_ROW_KEYS = (
    "parse", "run", "vm_faithful_dev",
    "structural_compliance", "structural_scoped_imposed",
    "imposed_name_compliance", "signature_compliance",
    "semantic_check_passed", "full_compliance",
    "infra_failure")


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scorer_identity():
    """Empreinte du scorer WHILE réellement importé."""
    entries = []
    for name in ("while_lock_diagnostic_panel.py",
                 "while_lock_diagnostic_dry_run.py",
                 "while_lock_diagnostic_real.py",
                 "qwen_micro_comparison_evaluator.py",
                 "dev_evaluator.py", "synthetic.py"):
        entries.append("%s:%s" % (name, _file_sha256(
            os.path.join(HERE, name))))
    return hashlib.sha256(
        "\n".join(entries).encode()).hexdigest()


def pinned_settings():
    from shion_data.loop_failure_diagnostic_real import (
        pinned_settings as _pinned)
    return _pinned()


def expected_while_provenance(port=None, fake_backend=False):
    """Provenance exacte, factice ou réelle, jamais mélangée."""
    if type(fake_backend) is not bool:
        raise ValueError(
            "lot WHILE réel: fake_backend doit être "
            "booléen strict (fail-closed)")
    if fake_backend:
        from shion_data.qwen_micro_comparison_evaluator import (
            expected_provenance)
        return expected_provenance(
            "qwen2_5_coder_7b", fake_backend=True)
    from shion_data.loop_failure_diagnostic_real import (
        expected_loop_provenance)
    return expected_loop_provenance(port)


def _aggregate(rows):
    def core(subset):
        out = {k: sum(1 for r in subset if r[k])
               for k in _ROW_KEYS}
        # Dénominateurs distincts : planifiées != tentées
        # != mesurées. "n" = réponses terminées seulement ;
        # échec technique et non-envoyé ne gonflent pas n.
        scheduled = len(subset)
        attempted = sum(1 for r in subset if r.get("sent"))
        completed = sum(
            1 for r in subset if r.get("completed"))
        out["scheduled"] = scheduled
        out["attempted"] = attempted
        out["completed"] = completed
        out["measured"] = completed
        out["infra_failure"] = sum(
            1 for r in subset if r.get("infra_failure"))
        out["wall_clock_overrun"] = sum(
            1 for r in subset
            if r.get("wall_clock_overrun"))
        out["in_flight"] = sum(
            1 for r in subset if r.get("in_flight"))
        out["not_sent"] = scheduled - attempted
        out["n"] = completed
        return out

    # Paires complètes seulement : les deux bras envoyés
    # et terminés. Une paire incomplète (échéance, échec
    # technique) n'entre ni dans gagné/perdu ni dans
    # n_cases, et est listée.
    by_case_rows = {}
    for row in rows:
        by_case_rows.setdefault(row["id"], {})[
            row["condition"]] = row
    complete = {cid: arms for cid, arms
                in by_case_rows.items()
                if set(arms) == set(_CONDITIONS)
                and all(a.get("sent") and a.get("completed")
                        for a in arms.values())}
    incomplete = sorted(set(by_case_rows) - set(complete))
    paired = {}
    for key in ("parse", "vm_faithful_dev",
                "full_compliance"):
        gained = lost = 0
        for arms in complete.values():
            if arms["grouped_plus_invariant"][key] \
                    and not arms["grouped_reminder"][key]:
                gained += 1
            elif arms["grouped_reminder"][key] \
                    and not arms["grouped_plus_invariant"][key]:
                lost += 1
        paired[key] = {
            "gained_with_invariant": gained,
            "lost_with_invariant": lost,
            "n_cases": len(complete),
            "n_complete_pairs": len(complete),
            "n_incomplete_pairs": len(incomplete),
            "incomplete_case_ids": incomplete}
    return {
        "total": core(rows),
        "by_condition": {
            condition: core([r for r in rows
                             if r["condition"] == condition])
            for condition in _CONDITIONS},
        "by_family_condition": {
            category: {
                condition: core([
                    r for r in rows
                    if r["category"] == category
                    and r["condition"] == condition])
                for condition in _CONDITIONS}
            for category in sorted({r["category"]
                                    for r in rows})},
        "paired_invariant_effect": paired,
    }


def validate_while_anchor_schedule(records, anchor):
    """Validation finale ancre + calendrier (Ylan 6433033131).

    Appelée par le CLI après réservation et chargement du
    panel, AVANT ouverture/activation du backend : une
    ancre invalide fournie par le chargeur est rejetée
    avec 0 activation et 0 appel. Le runner la répète en
    défense en profondeur avant toute requête."""
    from shion_data.while_lock_diagnostic_dry_run import (
        validate_anchor, validate_schedule)
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot WHILE réel: empreinte de "
                         "manifeste invalide (fail-closed)")
    return manifest, schedule, manifest_sha


def _accepts_kwarg(fn, name):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD
               for param in params.values())


def _build_report(rows, journal, *, manifest,
                  manifest_sha, settings, settings_sha,
                  provenance, fake_backend, elapsed,
                  partial=False):
    generations = sum(1 for j in journal if j["sent"])
    report = {
        "schema_version": SCHEMA_VERSION,
        "produced_by": PRODUCER,
        "mode": "while_lock_diagnostic_real",
        "partial": partial,
        "fake_backend": fake_backend,
        "generation_performed": bool(
            not fake_backend and generations),
        "model_score": bool(not fake_backend),
        "manifest_sha256": manifest_sha,
        "protocol_sha256": manifest["protocol_sha256"],
        "scorer_sha256": scorer_identity(),
        "settings": settings,
        "settings_sha256": settings_sha,
        "budget": dict(BUDGET),
        # Compteurs distincts, arrêt partiel inclus :
        # planifiées != tentées != mesurées ; échecs
        # techniques, dépassement en vol, en cours et
        # non-envoyés séparés.
        "scheduled_generations": len(journal),
        "generations": generations,
        "generations_attempted": generations,
        "generations_completed":
            sum(1 for j in journal if j["completed"]),
        "generations_measured":
            sum(1 for j in journal if j["completed"]),
        "generations_not_sent":
            sum(1 for j in journal if not j["sent"]),
        "generations_infra_failure":
            sum(1 for j in journal
                if j["status"] == "infra_failure"),
        "generations_wall_clock_overrun":
            sum(1 for j in journal
                if j["status"]
                == "wall_clock_overrun_in_flight"),
        "generations_in_flight":
            sum(1 for j in journal
                if j["status"] == "in_flight"),
        "complete_pairs": report_complete_pairs(rows),
        "incomplete_pairs": report_incomplete_pairs(rows),
        "wall_clock_seconds": round(elapsed, 3),
        "rows": rows,
        "aggregate": _aggregate(rows),
        "journal": journal,
        "provenance": provenance,
    }
    report["report_sha256"] = _canonical_sha256(report)
    return report


def run_while_real(records, anchor, backend, *,
                   provenance, fake_backend=True,
                   monotonic=None, progress_callback=None):
    """24 requêtes ordonnées par manifeste.

    ``backend(request, settings)`` rend un dict
    ``{text, stop_reason, tokens}`` ; le texte n'est jamais
    journalisé. Panne/exception/réponse non conforme/motif
    d'arrêt non reconnu = échec technique du cas, sans
    relance, motif brut jamais recopié. Limite murale
    vérifiée avant chaque requête : le reste est
    non-envoyé, pas un échec. Budget effectif en vol
    (Ylan 6433033131) : si le backend accepte
    ``timeout_seconds``, il reçoit le plafond
    ``min(timeout épinglé par cas, budget restant)`` ;
    une réponse ou un échec rendus après l'échéance sont
    comptés ``wall_clock_overrun`` (tentée, non mesurée,
    distinct de l'échec technique), le reste non-envoyé.
    ``progress_callback`` reçoit un rapport partiel
    durable avant chaque appel (entrée ``in_flight``) et
    après chaque entrée terminée, récupérable en cas
    d'interruption du processus.

    Provenance : par défaut tout backend passé ici est
    injecté, donc factice (``fake_backend=True``,
    provenance factice exigée, passage réel simulé). Le
    rapport réel (``fake_backend=False``) exige en plus
    le backend étiqueté par ``llama_while_backend`` et la
    provenance réelle épinglée ; refus avant toute
    requête sinon. Ce chemin n'est exercé qu'en simulé
    avant revue Ylan séparée : aucun score modèle ici."""
    from shion_data.qwen_micro_comparison_evaluator import score
    from shion_data.synthetic import SYSTEM_PROMPT, prompt_digest
    from shion_data.while_lock_diagnostic_dry_run import (
        _diagnostics, transmitted_prompt)
    manifest, schedule, manifest_sha = \
        validate_while_anchor_schedule(records, anchor)
    if type(fake_backend) is not bool:
        raise ValueError(
            "lot WHILE réel: fake_backend doit être "
            "booléen strict (fail-closed, avant toute "
            "requête)")
    if not fake_backend \
            and getattr(backend, "fake_backend", None) \
            is not False:
        raise ValueError(
            "lot WHILE réel: backend injecté non étiqueté "
            "réel par llama_while_backend, rapport réel "
            "refusé (fail-closed, avant toute requête)")
    if not isinstance(provenance, dict) \
            or provenance != expected_while_provenance(
                provenance.get("port"),
                fake_backend=fake_backend):
        raise ValueError(
            "lot WHILE réel: provenance divergente "
            "(fail-closed, avant toute requête)")
    settings = pinned_settings()
    settings_sha = _canonical_sha256(settings)
    monotonic = monotonic or time.monotonic
    wall_budget = BUDGET["wall_clock_max_seconds"]
    started = monotonic()
    by_id = {r["id"]: r for r in records}
    rows, journal = [], []

    def zeroed_row(record, entry, *, sent, completed,
                   infra, overrun=False, in_flight=False):
        row = score(record, "")
        for key in _ROW_KEYS:
            row[key] = key == "infra_failure" and infra
        row["sent"] = sent
        row["completed"] = completed
        row["wall_clock_overrun"] = overrun
        row["in_flight"] = in_flight
        row["condition"] = entry["condition"]
        row["position_in_case"] = entry["position_in_case"]
        return row

    def journal_entry(sequence, entry, sent_sha, *,
                      sent, completed, status, stop_reason,
                      tokens, diagnostics):
        return {
            "sequence": sequence,
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "attempt": 1 if sent else 0,
            "sent": sent,
            "completed": completed,
            "status": status,
            "prompt_sha256": sent_sha,
            "messages_sha256": None,
            "settings_sha256": settings_sha,
            "stop_reason": stop_reason,
            "tokens": tokens,
            "diagnostics": diagnostics,
        }

    def emit_partial(extra_rows, extra_journal):
        # Instantané partiel durable : entrées terminées +
        # éventuelle entrée en cours + reste non-envoyé
        # explicitement étiqueté instantané.
        if progress_callback is None:
            return
        snap_rows = list(rows) + list(extra_rows)
        snap_journal = list(journal) + list(extra_journal)
        done = len(snap_journal)
        for offset, entry in enumerate(
                schedule[done:], start=done + 1):
            record = by_id[entry["case_id"]]
            snap_rows.append(zeroed_row(
                record, entry, sent=False,
                completed=False, infra=False))
            snap_journal.append(journal_entry(
                offset, entry, entry["prompt_sha256"],
                sent=False, completed=False,
                status="not_sent_partial_snapshot",
                stop_reason="partial_snapshot_not_sent",
                tokens=0,
                diagnostics=_diagnostics(record, "")))
        progress_callback(_build_report(
            snap_rows, snap_journal, manifest=manifest,
            manifest_sha=manifest_sha, settings=settings,
            settings_sha=settings_sha,
            provenance=provenance,
            fake_backend=fake_backend,
            elapsed=monotonic() - started, partial=True))

    for sequence, entry in enumerate(schedule, start=1):
        record = by_id[entry["case_id"]]
        prompt = transmitted_prompt(record, entry["condition"])
        request = {
            "id": entry["case_id"],
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}],
        }
        sent_sha = prompt_digest(
            request["messages"][1]["content"])
        if sent_sha != entry["prompt_sha256"]:
            raise ValueError(
                "lot WHILE réel: prompt transmis != "
                "calendrier (fail-closed)")
        infra = overrun = False
        sent = completed = False
        text, stop_reason, tokens = "", "infra_failure", 0
        elapsed_before = monotonic() - started
        if elapsed_before >= wall_budget:
            # Jamais envoyée : pas une tentative, pas un
            # échec technique. Compteurs distincts.
            stop_reason = "wall_clock_budget_exceeded"
        else:
            sent = True
            # Rapport partiel durable AVANT l'appel :
            # l'entrée en cours y figure tentée/non
            # mesurée si le processus est interrompu.
            inflight_row = zeroed_row(
                record, entry, sent=True, completed=False,
                infra=False, in_flight=True)
            inflight_journal = journal_entry(
                sequence, entry, sent_sha, sent=True,
                completed=False, status="in_flight",
                stop_reason="in_flight", tokens=0,
                diagnostics=_diagnostics(record, ""))
            inflight_journal["messages_sha256"] = \
                _canonical_sha256(request["messages"])
            emit_partial([inflight_row], [inflight_journal])
            # Timeout transport plafonné au budget mural
            # restant (et au timeout épinglé par cas).
            timeout_cap = min(
                settings["per_case_timeout_seconds"],
                wall_budget - elapsed_before)
            try:
                if _accepts_kwarg(backend, "timeout_seconds"):
                    reply = backend(
                        request, dict(settings),
                        timeout_seconds=timeout_cap)
                else:
                    reply = backend(request, dict(settings))
                if not isinstance(reply, dict) \
                        or not isinstance(
                            reply.get("text"), str) \
                        or reply.get("stop_reason") \
                        not in RECOGNIZED_STOP_REASONS \
                        or type(reply.get("tokens")) is not int \
                        or reply["tokens"] < 0 \
                        or reply["tokens"] \
                        > settings["max_new_tokens"]:
                    # Motif non reconnu inclus : échec
                    # technique, motif brut jamais journalisé.
                    raise TypeError("réponse backend non "
                                    "conforme")
                text = reply["text"]
                stop_reason = reply["stop_reason"]
                tokens = reply["tokens"]
                completed = True
            except Exception:
                infra = True
                text, stop_reason, tokens = \
                    "", "infra_failure", 0
            if monotonic() - started > wall_budget:
                # Rendu après l'échéance (réponse ou échec,
                # timeout transport inclus) : dépassement
                # en vol distinct — tentée, non mesurée,
                # pas un échec technique, texte écarté.
                overrun = True
                infra = False
                completed = False
                text = ""
                stop_reason = \
                    "wall_clock_budget_exceeded_in_flight"
                tokens = 0
        if completed:
            row = score(record, text)
            row["infra_failure"] = False
            row["sent"] = True
            row["completed"] = True
            row["wall_clock_overrun"] = False
            row["in_flight"] = False
            row["condition"] = entry["condition"]
            row["position_in_case"] = \
                entry["position_in_case"]
        else:
            row = zeroed_row(
                record, entry, sent=sent,
                completed=False, infra=infra,
                overrun=overrun)
        rows.append(row)
        entry_journal = journal_entry(
            sequence, entry, sent_sha, sent=sent,
            completed=completed,
            status=("not_sent_wall_clock" if not sent
                    else "wall_clock_overrun_in_flight"
                    if overrun
                    else "infra_failure" if infra
                    else "completed"),
            stop_reason=stop_reason, tokens=tokens,
            diagnostics=_diagnostics(record, text, row=row))
        entry_journal["messages_sha256"] = \
            _canonical_sha256(request["messages"])
        journal.append(entry_journal)
        emit_partial([], [])
    return _build_report(
        rows, journal, manifest=manifest,
        manifest_sha=manifest_sha, settings=settings,
        settings_sha=settings_sha, provenance=provenance,
        fake_backend=fake_backend,
        elapsed=monotonic() - started, partial=False)


def _pair_ids(rows):
    by_case_rows = {}
    for row in rows:
        by_case_rows.setdefault(row["id"], {})[
            row["condition"]] = row
    complete = sorted(
        cid for cid, arms in by_case_rows.items()
        if set(arms) == set(_CONDITIONS)
        and all(a.get("sent") and a.get("completed")
                for a in arms.values()))
    incomplete = sorted(set(by_case_rows) - set(complete))
    return complete, incomplete


def report_complete_pairs(rows):
    return len(_pair_ids(rows)[0])


def report_incomplete_pairs(rows):
    return len(_pair_ids(rows)[1])


@contextmanager
def llama_while_backend(gguf_path, llama_server_path,
                        port=0, **transport_kwargs):
    """Transport llama-server CPU local épinglé du WHILE.

    Même prévol/identités que les lots boucles/triplet
    (GGUF Qwen2.5-Coder-7B Q4_K_M, llama.cpp
    b13525/a902b6a89, 1 slot 2048, no warmup, GPU
    désactivé, 127.0.0.1 seul) ; ne doit être ouvert
    qu'après revue séparée et feu vert, jamais pour
    relancer un lot déjà mesuré."""
    from shion_data.loop_failure_diagnostic_real import (
        llama_loop_backend)
    with llama_loop_backend(
            gguf_path, llama_server_path, port=port,
            **transport_kwargs) as backend:
        def call(request, settings, timeout_seconds=None):
            # Plafond transport du runner (budget mural
            # restant) transmis au transport épinglé, qui
            # le refuse au-delà du timeout par cas.
            return backend(
                request, settings,
                timeout_seconds=timeout_seconds)
        call.provenance = backend.provenance
        call.fake_backend = False
        yield call


def preflight_while_real(gguf_path, llama_server_path,
                         checkout_fn=None,
                         **preflight_kwargs):
    """Prévol réel sans génération ni démarrage serveur."""
    from shion_data.qwen_micro_comparison_evaluator import (
        preflight_qwen, require_complete_checkout)
    from shion_data.while_lock_diagnostic_dry_run import (
        load_while_panel, validate_schedule)
    records, anchor = load_while_panel()
    schedule = validate_schedule(records, anchor["manifest"])
    checkout = require_complete_checkout(checkout_fn)
    preflight = preflight_qwen(
        gguf_path, llama_server_path, **preflight_kwargs)
    settings = pinned_settings()
    return {
        "mode": "while_lock_diagnostic_preflight_no_generation",
        "generation_performed": False,
        "manifest_sha256": anchor["manifest_sha256"],
        "protocol_sha256":
            anchor["manifest"]["protocol_sha256"],
        "scorer_sha256": scorer_identity(),
        "schedule_generations": len(schedule),
        "settings": settings,
        "settings_sha256": _canonical_sha256(settings),
        "budget": dict(BUDGET),
        "checkout_sha256": checkout["checkout_sha256"],
        "tracked_files": checkout["tracked_files"],
        "provenance_template": expected_while_provenance(1),
        "mem_available_bytes": preflight["mem_available_bytes"],
    }


def _check_output_destination(out):
    basename = os.path.basename(os.path.abspath(out))
    if basename in _PROTECTED_BASENAMES \
            or basename.startswith("qwen_micro_comparison"):
        raise ValueError(
            "lot WHILE réel: sortie protégée refusée: %s "
            "(fail-closed)" % basename)
    return basename


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def reserve_output(out=DEFAULT_OUT):
    """Réserve une destination neuve avant toute activation.

    Même garde que le témoin à blanc (Ylan 6432550894) et
    le lanceur triplet : destination créée en exclusif
    (``x``) et fsync (fichier + répertoire) avant tout
    chargement du panel, ouverture du backend et appel ;
    sortie existante ou protégée = refus, zéro
    activation/appel. La destination réservée existe en
    permanence ensuite (jamais supprimée, seulement
    remplacée atomiquement par ``_dump_report``), donc
    une seconde réservation du même chemin est toujours
    refusée. Si le parcours échoue ensuite, la
    réservation (vide ou dernier instantané publié)
    reste : autre destination ensuite, pas de relance
    silencieuse, jamais de reprise depuis un temporaire
    partiel orphelin."""
    _check_output_destination(out)
    directory = os.path.dirname(os.path.abspath(out))
    os.makedirs(directory, exist_ok=True)
    handle = open(out, "x", encoding="utf-8")
    try:
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    _fsync_directory(directory)
    yield out


def _dump_report(report, destination):
    # Publication atomique (Ylan 6433141594) : jamais de
    # réécriture en place (un SIGKILL après truncate()
    # effaçait l'instantané précédent pourtant fsync).
    # Chaque instantané partiel et le rapport final sont
    # écrits dans un temporaire voisin exclusif (même
    # répertoire que la destination réservée), flush +
    # fsync, puis os.replace atomique sur la destination
    # et fsync du répertoire. Un échec ou un SIGKILL
    # pendant l'écriture du temporaire laisse le dernier
    # instantané publié intact à la destination ; le
    # temporaire est nettoyé en échec ordinaire, et un
    # orphelin après SIGKILL est distinct de la
    # destination et n'est jamais relu comme rapport.
    _check_output_destination(destination)
    directory = os.path.dirname(
        os.path.abspath(destination))
    basename = os.path.basename(
        os.path.abspath(destination))
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory,
        prefix=".%s." % basename, suffix=".tmp",
        delete=False)
    temporary = handle.name
    try:
        with handle:
            json.dump(report, handle, ensure_ascii=False,
                      indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
        _fsync_directory(directory)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


class CheckpointExportError(RuntimeError):
    """Export checkpoint impossible : arrêt fail-closed.

    Levée avant réservation/activation (chemin invalide)
    ou pendant le parcours (écriture/empreinte) ; dans
    ce dernier cas elle remonte du ``progress_callback``
    et arrête le parcours avant la requête suivante —
    jamais de poursuite silencieuse sans sauvegarde."""


def resolve_checkpoint_export_dir(cli_value, environ=None):
    """Répertoire d'export explicite : CLI ou environnement.

    Aucun défaut implicite (un défaut local battrait le
    but hors-cloud). CLI et environnement tous deux
    fournis mais divergents = refus (ambiguïté sur la
    destination de sauvegarde, fail-closed)."""
    environ = os.environ if environ is None else environ
    env_value = environ.get(CHECKPOINT_EXPORT_ENV_VAR)
    if cli_value is not None and env_value is not None \
            and os.path.realpath(cli_value) \
            != os.path.realpath(env_value):
        raise CheckpointExportError(
            "lot WHILE réel: --checkpoint-export-dir et "
            "%s divergent (fail-closed)"
            % CHECKPOINT_EXPORT_ENV_VAR)
    value = cli_value if cli_value is not None else env_value
    if value is not None and not str(value).strip():
        raise CheckpointExportError(
            "lot WHILE réel: répertoire d'export checkpoint "
            "vide (fail-closed)")
    return value


def _is_within(path, directory):
    return path == directory or path.startswith(
        directory + os.sep)


def validate_checkpoint_export_dir(export_dir, destination,
                                   repo_root=None):
    """Valide le chemin d'export avant toute réservation.

    Refus (fail-closed, zéro activation/appel, destination
    non réservée donc non brûlée) : chemin inexistant ou
    non-répertoire (un montage absent ne doit pas être
    créé silencieusement sur le disque local), racine du
    système de fichiers, répertoire dans le checkout
    (liens symboliques résolus), répertoire confondu avec
    celui de la destination ou la contenant, sonde
    d'écriture exclusive + fsync fichier/répertoire en
    échec. Ne prouve pas que le chemin est réellement
    hors-cloud : seul l'opérateur connaît son montage."""
    if not export_dir or not str(export_dir).strip():
        raise CheckpointExportError(
            "lot WHILE réel: répertoire d'export checkpoint "
            "requis (fail-closed)")
    resolved = os.path.realpath(export_dir)
    if os.path.dirname(resolved) == resolved:
        raise CheckpointExportError(
            "lot WHILE réel: export checkpoint à la racine "
            "refusé (fail-closed)")
    if not os.path.isdir(resolved):
        raise CheckpointExportError(
            "lot WHILE réel: répertoire d'export checkpoint "
            "inexistant ou non-répertoire, montage absent ? "
            "refus sans création locale (fail-closed): %s"
            % resolved)
    checkout = os.path.realpath(
        repo_root or os.path.dirname(HERE))
    if _is_within(resolved, checkout):
        raise CheckpointExportError(
            "lot WHILE réel: export checkpoint dans le "
            "checkout refusé (fail-closed): %s" % resolved)
    destination_abs = os.path.realpath(destination)
    if _is_within(destination_abs, resolved):
        raise CheckpointExportError(
            "lot WHILE réel: export checkpoint confondu "
            "avec la destination refusé (fail-closed): %s"
            % resolved)
    # Sonde durable : écriture exclusive + fsync, puis
    # retrait + fsync du répertoire. Un montage en lecture
    # seule ou plein est refusé ici, avant le panel et le
    # backend, pas après la première génération.
    probe = None
    try:
        handle = tempfile.NamedTemporaryFile(
            mode="wb", dir=resolved,
            prefix=".uvi-while-checkpoint-probe.",
            suffix=".tmp", delete=False)
        probe = handle.name
        with handle:
            handle.write(
                b"uvi-while-checkpoint-export-probe\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.unlink(probe)
        probe = None
        _fsync_directory(resolved)
    except OSError as exc:
        raise CheckpointExportError(
            "lot WHILE réel: sonde d'écriture export "
            "checkpoint en échec (fail-closed): %s"
            % exc) from exc
    finally:
        if probe is not None:
            try:
                os.unlink(probe)
            except OSError:
                pass
    return resolved


def _atomic_write_bytes(directory, basename, data):
    # Même publication que _dump_report, en octets :
    # temporaire voisin exclusif, flush + fsync,
    # os.replace atomique, fsync du répertoire.
    handle = tempfile.NamedTemporaryFile(
        mode="wb", dir=directory,
        prefix=".%s." % basename, suffix=".tmp",
        delete=False)
    temporary = handle.name
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, os.path.join(directory, basename))
        temporary = None
        _fsync_directory(directory)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


class CheckpointExporter:
    """Export atomique par instantané publié, séquence 1..N.

    Chaque export recopie les octets exacts publiés à la
    destination (relus, empreinte ``report_sha256``
    revérifiée), les publie sous
    ``<destination>.checkpoint-NNNN.json`` (jamais
    d'écrasement : un fichier du même préfixe déjà
    présent refuse le démarrage, les runs ne se
    mélangent pas), avec sidecar ``.sha256`` au format
    sha256sum, relecture de vérification, puis manifeste
    ``<destination>.checkpoint-manifest.json`` republié
    atomiquement en dernier (point de validation : un
    crash avant le manifeste laisse un checkpoint
    orphelin non listé, jamais relu comme validé).
    Compteurs seulement dans le manifeste, aucun texte
    brut. Tout échec lève ``CheckpointExportError`` et
    arrête le parcours avant la requête suivante."""

    def __init__(self, export_dir, destination):
        self.export_dir = export_dir
        self.destination = destination
        self.prefix = os.path.basename(
            os.path.abspath(destination))
        existing = sorted(
            name for name in os.listdir(export_dir)
            if name.startswith(self.prefix + ".checkpoint"))
        if existing:
            raise CheckpointExportError(
                "lot WHILE réel: checkpoints déjà présents "
                "pour cette destination dans le répertoire "
                "d'export, refus de mélanger les runs "
                "(fail-closed): %s" % existing[0])
        self.sequence = 0
        self.entries = []

    def export_published_snapshot(self, report):
        try:
            with open(self.destination, "rb") as handle:
                data = handle.read()
            published = json.loads(data.decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise CheckpointExportError(
                "lot WHILE réel: instantané publié illisible, "
                "export refusé (fail-closed): %s"
                % exc) from exc
        claimed = published.get("report_sha256") \
            if isinstance(published, dict) else None
        body = dict(published) if isinstance(
            published, dict) else {}
        body.pop("report_sha256", None)
        if not isinstance(report, dict) \
                or claimed != report.get("report_sha256") \
                or claimed != _canonical_sha256(body):
            raise CheckpointExportError(
                "lot WHILE réel: instantané publié != rapport "
                "à exporter ou empreinte invalide, export "
                "refusé (fail-closed)")
        sequence = self.sequence + 1
        basename = "%s.checkpoint-%04d.json" % (
            self.prefix, sequence)
        sidecar = basename + ".sha256"
        for name in (basename, sidecar):
            if os.path.exists(os.path.join(
                    self.export_dir, name)):
                raise CheckpointExportError(
                    "lot WHILE réel: checkpoint déjà présent, "
                    "écrasement refusé (fail-closed): %s"
                    % name)
        digest = hashlib.sha256(data).hexdigest()
        try:
            _atomic_write_bytes(self.export_dir, basename, data)
            if _file_sha256(os.path.join(
                    self.export_dir, basename)) != digest:
                raise CheckpointExportError(
                    "lot WHILE réel: checkpoint exporté "
                    "d'empreinte divergente après relecture "
                    "(fail-closed): %s" % basename)
            _atomic_write_bytes(
                self.export_dir, sidecar,
                ("%s  %s\n" % (digest, basename)).encode())
            entry = {
                "sequence": sequence,
                "file": basename,
                "sha256": digest,
                "bytes": len(data),
                "partial": bool(published.get("partial")),
                "generations_attempted": published.get(
                    "generations_attempted"),
                "generations_completed": published.get(
                    "generations_completed"),
                "generations_in_flight": published.get(
                    "generations_in_flight"),
            }
            self.entries.append(entry)
            manifest = {
                "schema_version":
                    CHECKPOINT_EXPORT_SCHEMA_VERSION,
                "produced_by": PRODUCER,
                "mode": "while_lock_checkpoint_export",
                "destination_basename": self.prefix,
                "manifest_sha256":
                    published.get("manifest_sha256"),
                "protocol_sha256":
                    published.get("protocol_sha256"),
                "fake_backend":
                    published.get("fake_backend"),
                "latest_sequence": sequence,
                "checkpoints": list(self.entries),
            }
            _atomic_write_bytes(
                self.export_dir,
                self.prefix + ".checkpoint-manifest.json",
                (json.dumps(manifest, ensure_ascii=False,
                            indent=2) + "\n").encode("utf-8"))
        except CheckpointExportError:
            raise
        except OSError as exc:
            raise CheckpointExportError(
                "lot WHILE réel: export checkpoint %d en "
                "échec, arrêt avant la requête suivante "
                "(fail-closed): %s" % (sequence, exc)) from exc
        self.sequence = sequence
        return entry


def write_report(report, out=DEFAULT_OUT):
    """Écriture exclusive, sorties protégées refusées."""
    with reserve_output(out) as destination:
        _dump_report(report, destination)
    return out


def main(argv=None, *, backend_factory=None,
         panel_loader=None, runner=None):
    parser = argparse.ArgumentParser(prog=PRODUCER)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--preflight-qwen", action="store_true",
        help="prévol réel sans génération ni serveur")
    mode.add_argument(
        "--run-qwen-while", action="store_true",
        help="entrée réelle distincte, 24 requêtes appariées")
    parser.add_argument("--confirm-real-preflight",
                        action="store_true")
    parser.add_argument("--confirm-real-generation",
                        action="store_true")
    parser.add_argument("--gguf")
    parser.add_argument("--llama-server")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--checkpoint-export-dir",
        help="répertoire externe/monté (fourni par "
             "l'opérateur) recevant chaque instantané "
             "checkpoint ; obligatoire en génération "
             "réelle, ou variable %s"
             % CHECKPOINT_EXPORT_ENV_VAR)
    args = parser.parse_args(argv)
    try:
        export_dir = resolve_checkpoint_export_dir(
            args.checkpoint_export_dir)
    except CheckpointExportError as exc:
        raise SystemExit(str(exc))
    if args.preflight_qwen:
        if not args.confirm_real_preflight:
            raise SystemExit(
                "lot WHILE réel: prévol non confirmé "
                "(fail-closed, aucun modèle chargé)")
        if not args.gguf or not args.llama_server:
            raise SystemExit(
                "lot WHILE réel: --gguf et --llama-server "
                "requis")
        # Prévol de l'export aussi : l'opérateur prouve son
        # montage (sonde fsync) sans génération.
        validated_export = None
        if export_dir is not None:
            try:
                validated_export = \
                    validate_checkpoint_export_dir(
                        export_dir, args.out)
            except CheckpointExportError as exc:
                raise SystemExit(str(exc))
        result = preflight_while_real(
            args.gguf, args.llama_server)
        result["checkpoint_export_dir"] = validated_export
        result["checkpoint_export_required_for_real_run"] = \
            True
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.confirm_real_generation:
        raise SystemExit(
            "lot WHILE réel: génération réelle non "
            "confirmée (fail-closed, aucun modèle chargé)")
    if not args.gguf or not args.llama_server:
        raise SystemExit(
            "lot WHILE réel: --gguf et --llama-server requis")
    # Destination réservée AVANT chargement du panel,
    # ouverture/activation du backend et tout appel.
    # Toute injection = passage simulé factice explicite,
    # séparé du rapport réel : fake_backend vrai, imposé
    # au runner et vérifié sur le rapport avant écriture.
    fake_backend = backend_factory is not None \
        or panel_loader is not None or runner is not None
    # Sauvegarde hors-cloud obligatoire avant tout essai
    # réel (Axel 21 déc. 2026) : sans répertoire d'export
    # explicite, aucune génération réelle ; en simulé,
    # optionnel mais alors pleinement appliqué. Validation
    # + sonde + refus de mélange AVANT réservation de la
    # destination, chargement du panel et activation.
    if not fake_backend and export_dir is None:
        raise SystemExit(
            "lot WHILE réel: --checkpoint-export-dir (ou %s) "
            "requis avant toute génération réelle, "
            "sauvegarde hors-cloud par requête "
            "(fail-closed, aucun modèle chargé)"
            % CHECKPOINT_EXPORT_ENV_VAR)
    exporter = None
    if export_dir is not None:
        try:
            validated_export = validate_checkpoint_export_dir(
                export_dir, args.out)
            exporter = CheckpointExporter(
                validated_export, args.out)
        except CheckpointExportError as exc:
            raise SystemExit(str(exc))
    if panel_loader is None:
        from shion_data.while_lock_diagnostic_dry_run import (
            load_while_panel)
        panel_loader = load_while_panel
    backend_factory = backend_factory or llama_while_backend
    runner = runner or run_while_real
    if exporter is not None and not _accepts_kwarg(
            runner, "progress_callback"):
        raise SystemExit(
            "lot WHILE réel: runner sans progress_callback, "
            "export checkpoint par requête impossible "
            "(fail-closed, avant tout appel)")
    reservation = reserve_output(args.out)
    try:
        destination = reservation.__enter__()
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(
            "lot WHILE réel refusé avant tout appel "
            "(fail-closed): %s" % exc)
    try:
        records, anchor = panel_loader()
        # Validation finale ancre/calendrier AVANT
        # ouverture du backend (Ylan 6433033131) : ancre
        # invalide du chargeur = 0 activation, 0 appel.
        try:
            validate_while_anchor_schedule(records, anchor)
        except ValueError as exc:
            raise SystemExit(
                "lot WHILE réel refusé avant activation "
                "du backend (fail-closed): %s" % exc)
        with backend_factory(
                args.gguf, args.llama_server,
                port=args.port) as backend:
            runner_kwargs = {}
            if _accepts_kwarg(runner, "progress_callback"):
                # Rapport partiel durable publié
                # atomiquement sur la destination
                # réservée (Ylan 6433141594), avant chaque
                # appel (in_flight) et après chaque entrée,
                # puis exporté tel quel vers le répertoire
                # externe si demandé ; un échec d'export
                # remonte et arrête le parcours avant la
                # requête suivante (in_flight en échec =
                # requête jamais envoyée).
                def publish_partial(partial):
                    _dump_report(partial, destination)
                    if exporter is not None:
                        exporter.export_published_snapshot(
                            partial)
                runner_kwargs["progress_callback"] = \
                    publish_partial
            try:
                report = runner(
                    records, anchor, backend,
                    provenance=backend.provenance,
                    fake_backend=fake_backend, **runner_kwargs)
            except CheckpointExportError as exc:
                raise SystemExit(str(exc))
        if not isinstance(report, dict) \
                or report.get("fake_backend") \
                is not fake_backend:
            raise SystemExit(
                "lot WHILE réel: rapport au marqueur "
                "fake_backend incohérent avec le chemin "
                "(injecté = factice), écriture refusée "
                "(fail-closed)")
        _dump_report(report, destination)
        if exporter is not None:
            # Rapport final exporté comme dernier
            # checkpoint ; échec = sortie en erreur, pas
            # un succès silencieux sans sauvegarde finale.
            try:
                exporter.export_published_snapshot(report)
            except CheckpointExportError as exc:
                raise SystemExit(str(exc))
    finally:
        reservation.__exit__(None, None, None)
    print(json.dumps(
        {"mode": report["mode"],
         "fake_backend": report["fake_backend"],
         "scheduled_generations":
             report["scheduled_generations"],
         "generations_attempted":
             report["generations_attempted"],
         "generations_completed":
             report["generations_completed"],
         "generations_measured":
             report["generations_measured"],
         "generations_not_sent":
             report["generations_not_sent"],
         "generations_infra_failure":
             report["generations_infra_failure"],
         "generations_wall_clock_overrun":
             report.get("generations_wall_clock_overrun", 0),
         "complete_pairs": report["complete_pairs"],
         "incomplete_pairs": report["incomplete_pairs"],
         "aggregate": {
             "by_condition":
                 report["aggregate"]["by_condition"],
             "by_family_condition":
                 report["aggregate"][
                     "by_family_condition"]},
         "checkpoint_export_dir":
             exporter.export_dir if exporter else None,
         "checkpoint_exports":
             exporter.sequence if exporter else 0,
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
