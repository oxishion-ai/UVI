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
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import re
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


def run_while_real(records, anchor, backend, *,
                   provenance, fake_backend=True,
                   monotonic=None):
    """24 requêtes ordonnées par manifeste.

    ``backend(request, settings)`` rend un dict
    ``{text, stop_reason, tokens}`` ; le texte n'est jamais
    journalisé. Panne/exception/réponse non conforme/motif
    d'arrêt non reconnu = échec technique du cas, sans
    relance, motif brut jamais recopié. Limite murale
    vérifiée avant chaque requête : le reste est
    non-envoyé, pas un échec.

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
        _diagnostics, transmitted_prompt, validate_anchor,
        validate_schedule)
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot WHILE réel: empreinte de "
                         "manifeste invalide (fail-closed)")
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
    started = monotonic()
    by_id = {r["id"]: r for r in records}
    rows, journal = [], []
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
        infra = False
        sent = completed = False
        text, stop_reason, tokens = "", "infra_failure", 0
        if monotonic() - started \
                >= BUDGET["wall_clock_max_seconds"]:
            # Jamais envoyée : pas une tentative, pas un
            # échec technique. Compteurs distincts.
            stop_reason = "wall_clock_budget_exceeded"
        else:
            sent = True
            try:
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
        row = score(record, text)
        row["infra_failure"] = infra
        if infra or not sent:
            for key in _ROW_KEYS:
                row[key] = key == "infra_failure" and infra
        row["sent"] = sent
        row["completed"] = completed
        row["condition"] = entry["condition"]
        row["position_in_case"] = entry["position_in_case"]
        rows.append(row)
        journal.append({
            "sequence": sequence,
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "attempt": 1 if sent else 0,
            "sent": sent,
            "completed": completed,
            "status": ("not_sent_wall_clock" if not sent
                       else "infra_failure" if infra
                       else "completed"),
            "prompt_sha256": sent_sha,
            "messages_sha256": _canonical_sha256(
                request["messages"]),
            "settings_sha256": settings_sha,
            "stop_reason": stop_reason,
            "tokens": tokens,
            "diagnostics": _diagnostics(record, text, row=row),
        })
    generations = sum(1 for j in journal if j["sent"])
    report = {
        "schema_version": SCHEMA_VERSION,
        "produced_by": PRODUCER,
        "mode": "while_lock_diagnostic_real",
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
        # techniques et non-envoyés séparés.
        "scheduled_generations": len(schedule),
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
                if j["sent"] and not j["completed"]),
        "complete_pairs": report_complete_pairs(rows),
        "incomplete_pairs": report_incomplete_pairs(rows),
        "wall_clock_seconds": round(monotonic() - started, 3),
        "rows": rows,
        "aggregate": _aggregate(rows),
        "journal": journal,
        "provenance": provenance,
    }
    report["report_sha256"] = _canonical_sha256(report)
    return report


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
        backend.fake_backend = False
        yield backend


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


@contextmanager
def reserve_output(out=DEFAULT_OUT):
    """Réserve une destination neuve avant toute activation.

    Même garde que le témoin à blanc (Ylan 6432550894) et
    le lanceur triplet : fichier créé en exclusif (``x``),
    descripteur gardé ouvert pendant le parcours ; sortie
    existante ou protégée = refus avant chargement du
    panel, ouverture du backend et tout appel, zéro
    appel. Si le parcours échoue ensuite, la réservation
    vide reste : autre destination ensuite, pas de
    relance silencieuse."""
    _check_output_destination(out)
    directory = os.path.dirname(os.path.abspath(out))
    os.makedirs(directory, exist_ok=True)
    handle = open(out, "x", encoding="utf-8")
    try:
        yield handle
    finally:
        handle.close()


def _dump_report(report, handle):
    json.dump(report, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())


def write_report(report, out=DEFAULT_OUT):
    """Écriture exclusive, sorties protégées refusées."""
    with reserve_output(out) as handle:
        _dump_report(report, handle)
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
    args = parser.parse_args(argv)
    if args.preflight_qwen:
        if not args.confirm_real_preflight:
            raise SystemExit(
                "lot WHILE réel: prévol non confirmé "
                "(fail-closed, aucun modèle chargé)")
        if not args.gguf or not args.llama_server:
            raise SystemExit(
                "lot WHILE réel: --gguf et --llama-server "
                "requis")
        result = preflight_while_real(
            args.gguf, args.llama_server)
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
    if panel_loader is None:
        from shion_data.while_lock_diagnostic_dry_run import (
            load_while_panel)
        panel_loader = load_while_panel
    backend_factory = backend_factory or llama_while_backend
    runner = runner or run_while_real
    reservation = reserve_output(args.out)
    try:
        handle = reservation.__enter__()
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(
            "lot WHILE réel refusé avant tout appel "
            "(fail-closed): %s" % exc)
    try:
        records, anchor = panel_loader()
        with backend_factory(
                args.gguf, args.llama_server,
                port=args.port) as backend:
            report = runner(
                records, anchor, backend,
                provenance=backend.provenance,
                fake_backend=fake_backend)
        if not isinstance(report, dict) \
                or report.get("fake_backend") \
                is not fake_backend:
            raise SystemExit(
                "lot WHILE réel: rapport au marqueur "
                "fake_backend incohérent avec le chemin "
                "(injecté = factice), écriture refusée "
                "(fail-closed)")
        _dump_report(report, handle)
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
         "complete_pairs": report["complete_pairs"],
         "incomplete_pairs": report["incomplete_pairs"],
         "aggregate": {
             "by_condition":
                 report["aggregate"]["by_condition"],
             "by_family_condition":
                 report["aggregate"][
                     "by_family_condition"]},
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
