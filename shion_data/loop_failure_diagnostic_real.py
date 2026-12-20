"""Point d'entrée réel distinct du lot boucles 3+3.

Ylan 6426847982 : rejeu 36/36, feu vert technique pour le
lanceur factice boucles ; suite = préparer le point d'entrée
réel distinct avec le même calendrier apparié (12 requêtes,
ordre du manifeste), identités et budget épinglés,
diagnostics et journal sans contenu brut. Ce rejeu n'est
pas un feu vert à la génération ni un score modèle : ce
module est préparé et testé à blanc uniquement (backend
injecté), aucune génération n'est lancée par cette
préparation, aucun entraînement, banc figé fermé, Shion
désactivé.

Distinct du ``run_backend`` du panel 24 (qui ne transporte
pas le calendrier apparié) et du lanceur à blanc
``loop_failure_diagnostic_dry_run`` (aucun mode réel là-bas).
Réutilise les identités épinglées du comparatif : artefact
GGUF Qwen2.5-Coder-7B Q4_K_M, llama.cpp b13525/a902b6a89,
1 slot, contexte 2048, no warmup, décodage greedy plafond
192 tokens, seed 1234, timeout par cas 180 s, limite murale
90 minutes vérifiée avant chaque requête, aucune reprise
ni réparation. Le 7B reste une référence externe, pas une
dépendance du runtime UVI.

Journal/rapport sans contenu brut : empreintes des prompts
transmis, raison d'arrêt, jetons, diagnostics séparés
(classe d'erreur parseur assainie, extraction seule),
lignes de score et agrégats appariés famille x condition.
Jamais le texte des prompts ni des sorties. Écriture
exclusive : aucun écrasement, sorties protégées refusées
(manifestes, journal factice, rapports du panel 24).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import time
from urllib.error import URLError

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(
    HERE, "data", "loop_failure_diagnostic_real_report.json")
_PROTECTED_BASENAMES = {
    "loop_failure_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_dry_run_fake_journal.json",
    "qwen_micro_comparison_panel_manifest.json",
    "triplet_diagnostic_panel_manifest.json",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
PRODUCER = "shion_data.loop_failure_diagnostic_real"
SCHEMA_VERSION = 1
# Budget épinglé du lot : 12 générations, aucune reprise.
BUDGET = {
    "generations": 12,
    "retries": 0,
    "repairs": 0,
    "training": 0,
    "frozen_bench_access": 0,
    "wall_clock_max_seconds": 90 * 60,
}
# Décodage épinglé, identique au comparatif Qwen (greedy,
# plafond 192 tokens) ; vérifié contre backend_settings.
PINNED_SETTINGS = {
    "temperature": 0.0, "top_p": 1.0, "top_k": 1,
    "repeat_penalty": 1.0, "max_new_tokens": 192,
    "seed": 1234, "context_tokens": 2048, "threads": 4,
    "per_case_timeout_seconds": 180,
}
_ROW_KEYS = (
    "parse", "run", "vm_faithful_dev", "structural_compliance",
    "structural_scoped_imposed", "imposed_name_compliance",
    "signature_compliance", "semantic_check_passed",
    "triple_intersection", "full_compliance", "infra_failure")


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def pinned_settings():
    """Réglages du comparatif, refusés s'ils divergent."""
    from shion_data.qwen_micro_comparison_evaluator import (
        backend_settings)
    settings = backend_settings("qwen2_5_coder_7b")
    if settings != PINNED_SETTINGS:
        raise ValueError(
            "lot boucles réel: réglages != épinglés "
            "(fail-closed, avant tout chargement)")
    return dict(settings)


def scorer_identity():
    from shion_data.qwen_micro_comparison_evaluator import (
        scorer_sha256)
    return scorer_sha256()


def expected_loop_provenance(port):
    """Provenance exacte attendue (identités du comparatif)."""
    from shion_data.qwen_micro_comparison_evaluator import (
        expected_provenance)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError(
            "lot boucles réel: port local invalide "
            "(fail-closed)")
    return expected_provenance("qwen2_5_coder_7b", port=port)


def _diagnostics(record, text, row=None):
    """Diagnostics séparés sans brut (Ylan 6427729108) :
    premier identifiant d'erreur assaini, récupérabilité
    d'un unique bloc CRLF/casse en diagnostic seul et
    classe de comportement VM, via le helper partagé.
    Extraction et score brut inchangés."""
    from shion_data.dev_evaluator import response_diagnostic
    return response_diagnostic(record, text, row=row)


def _aggregate(rows):
    def core(subset):
        out = {k: sum(1 for r in subset if r[k])
               for k in _ROW_KEYS}
        out["n"] = len(subset)
        return out

    by_family_condition = {}
    for category in sorted({r["category"] for r in rows}):
        by_family_condition[category] = {
            condition: core([r for r in rows
                             if r["category"] == category
                             and r["condition"] == condition])
            for condition in ("no_reminder", "syntax_reminder")}
    paired = {}
    for key in ("parse", "full_compliance"):
        gained = lost = 0
        by_case = {}
        for row in rows:
            by_case.setdefault(row["id"], {})[
                row["condition"]] = row[key]
        for arms in by_case.values():
            if arms.get("syntax_reminder") \
                    and not arms.get("no_reminder"):
                gained += 1
            elif arms.get("no_reminder") \
                    and not arms.get("syntax_reminder"):
                lost += 1
        paired[key] = {"gained_with_reminder": gained,
                       "lost_with_reminder": lost,
                       "n_cases": len(by_case)}
    return {
        "total": core(rows),
        "by_condition": {
            condition: core([r for r in rows
                             if r["condition"] == condition])
            for condition in ("no_reminder", "syntax_reminder")},
        "by_family_condition": by_family_condition,
        "paired_reminder_effect": paired,
    }


def run_loop_real(records, anchor, backend, *, provenance,
                  monotonic=None):
    """12 requêtes réelles ordonnées par manifeste.

    ``backend(request, settings)`` rend un dict
    ``{text, stop_reason, tokens}`` ; le texte n'est jamais
    journalisé. Panne/exception/réponse non conforme = panne
    d'infrastructure du cas, sans relance. Limite murale
    vérifiée avant chaque requête. Aucun score n'est produit
    par la préparation : ce chemin n'est exercé qu'à blanc
    (backend injecté) avant revue Ylan."""
    from shion_data.loop_failure_diagnostic_dry_run import (
        transmitted_prompt, validate_anchor, validate_schedule)
    from shion_data.qwen_micro_comparison_evaluator import (
        score, validate_row_implications)
    from shion_data.synthetic import SYSTEM_PROMPT, prompt_digest
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot boucles réel: empreinte de "
                         "manifeste invalide (fail-closed)")
    if not isinstance(provenance, dict) \
            or provenance != expected_loop_provenance(
                provenance.get("port")):
        raise ValueError(
            "lot boucles réel: provenance divergente "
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
                "lot boucles réel: prompt transmis != "
                "calendrier (fail-closed)")
        infra = False
        text, stop_reason, tokens = "", "infra_failure", 0
        if monotonic() - started \
                >= BUDGET["wall_clock_max_seconds"]:
            infra = True
            stop_reason = "wall_clock_budget_exceeded"
        else:
            try:
                reply = backend(request, dict(settings))
                if not isinstance(reply, dict) \
                        or not isinstance(
                            reply.get("text"), str) \
                        or not isinstance(
                            reply.get("stop_reason"), str) \
                        or not reply["stop_reason"] \
                        or type(reply.get("tokens")) is not int \
                        or reply["tokens"] < 0 \
                        or reply["tokens"] \
                        > settings["max_new_tokens"]:
                    raise TypeError("réponse backend non "
                                    "conforme")
                text = reply["text"]
                stop_reason = reply["stop_reason"]
                tokens = reply["tokens"]
            except Exception:
                infra = True
                text, stop_reason, tokens = \
                    "", "infra_failure", 0
        row = score(record, text)
        row["infra_failure"] = infra
        if infra:
            for key in _ROW_KEYS:
                row[key] = key == "infra_failure"
        validate_row_implications(row)
        row["condition"] = entry["condition"]
        row["position_in_case"] = entry["position_in_case"]
        rows.append(row)
        journal.append({
            "sequence": sequence,
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "attempt": 1,
            "status": "infra_failure" if infra else "completed",
            "prompt_sha256": sent_sha,
            "messages_sha256": _canonical_sha256(
                request["messages"]),
            "settings_sha256": settings_sha,
            "stop_reason": stop_reason,
            "tokens": tokens,
            "diagnostics": _diagnostics(record, text, row=row),
        })
    report = {
        "schema_version": SCHEMA_VERSION,
        "produced_by": PRODUCER,
        "mode": "loop_diagnostic_real",
        "fake_backend": False,
        "manifest_sha256": manifest_sha,
        "protocol_sha256": manifest["protocol_sha256"],
        "scorer_sha256": scorer_identity(),
        "settings": settings,
        "settings_sha256": settings_sha,
        "budget": dict(BUDGET),
        "generations": len(rows),
        "wall_clock_seconds": round(monotonic() - started, 3),
        "rows": rows,
        "aggregate": _aggregate(rows),
        "journal": journal,
        "provenance": provenance,
    }
    report["report_sha256"] = _canonical_sha256(report)
    return report


@contextmanager
def llama_loop_backend(gguf_path, llama_server_path, port=0,
                       version_runner=None, mem_reader=None,
                       hash_fn=None, popen=None,
                       request_json=None, sleep=None,
                       monotonic=None, checkout_fn=None):
    """Transport llama-server CPU local du lot boucles.

    Même prévol et mêmes identités épinglées que le
    comparatif (GGUF, b13525/a902b6a89, 1 slot 2048,
    no warmup, GPU désactivé, 127.0.0.1 seul) ; distinct
    car il rend aussi raison d'arrêt et jetons de
    complétion, que le transport du panel 24 ne journalise
    pas. Ne doit être ouvert qu'après revue/feu vert."""
    from shion_data.qwen_micro_comparison_evaluator import (
        LLAMA_CONTEXT_TOKENS_PER_SLOT, LLAMA_PARALLEL_SLOTS,
        QWEN_ALIAS, _llama_request_json, preflight_qwen,
        require_complete_checkout)
    require_complete_checkout(checkout_fn)
    preflight_qwen(gguf_path, llama_server_path,
                   version_runner=version_runner,
                   mem_reader=mem_reader, hash_fn=hash_fn)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("port local invalide: %r" % (port,))
    if port == 0:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    settings = pinned_settings()
    if settings["context_tokens"] != \
            LLAMA_CONTEXT_TOKENS_PER_SLOT * LLAMA_PARALLEL_SLOTS:
        raise ValueError(
            "lot boucles réel: contexte != 1 slot de 2048 "
            "(fail-closed, avant démarrage)")
    api_key = secrets.token_urlsafe(32)
    command = [
        llama_server_path, "--model", gguf_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--alias", QWEN_ALIAS,
        "--ctx-size", str(settings["context_tokens"]),
        "--parallel", str(LLAMA_PARALLEL_SLOTS),
        "--no-warmup",
        "--threads", str(settings["threads"]),
        "--n-gpu-layers", "0", "--offline", "--jinja",
        "--api-key", api_key]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("LLAMA_ARG_")}
    child = (popen or subprocess.Popen)(
        command, env=env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    request = request_json or _llama_request_json
    sleep = sleep or time.sleep
    monotonic = monotonic or time.monotonic
    try:
        deadline = monotonic() + 180
        while True:
            if child.poll() is not None or monotonic() >= deadline:
                raise RuntimeError(
                    "llama-server local impossible à démarrer")
            try:
                index = request(port, "/v1/models", None, api_key,
                                timeout=5)
            except (URLError, OSError, ValueError):
                sleep(0.25)
            else:
                ids = [row.get("id") for row in
                       index.get("data", [])
                       if isinstance(row, dict)]
                if ids != [QWEN_ALIAS]:
                    raise RuntimeError(
                        "llama-server n'annonce pas l'alias "
                        "épinglé")
                break

        def call(case_request, transmitted_settings,
                 timeout_seconds=None):
            if transmitted_settings != settings:
                raise ValueError(
                    "lot boucles réel: réglages != épinglés")
            # Plafond transport optionnel (Ylan 6433033131) :
            # jamais au-delà du timeout épinglé par cas ; le
            # lanceur WHILE le plafonne au budget mural
            # restant pour borner la requête en cours.
            if timeout_seconds is None:
                timeout_seconds = settings[
                    "per_case_timeout_seconds"]
            if type(timeout_seconds) not in (int, float) \
                    or not 0 < timeout_seconds <= settings[
                        "per_case_timeout_seconds"]:
                raise ValueError(
                    "lot boucles réel: timeout transport "
                    "hors plafond épinglé (fail-closed)")
            messages = case_request.get("messages") or []
            if [m.get("role") for m in messages] != \
                    ["system", "user"] or any(
                        not isinstance(m.get("content"), str)
                        for m in messages):
                raise ValueError(
                    "lot boucles réel: messages système/"
                    "utilisateur distincts requis")
            if child.poll() is not None:
                raise RuntimeError("llama-server arrêté")
            payload = {
                "model": QWEN_ALIAS,
                "messages": messages,
                "temperature": settings["temperature"],
                "top_p": settings["top_p"],
                "top_k": settings["top_k"],
                "repeat_penalty": settings["repeat_penalty"],
                "max_tokens": settings["max_new_tokens"],
                "seed": settings["seed"],
                "stream": False,
            }
            reply = request(
                port, "/v1/chat/completions", payload, api_key,
                timeout=timeout_seconds)
            try:
                choice = reply["choices"][0]
                content = choice["message"]["content"]
                stop_reason = choice["finish_reason"]
                tokens = reply["usage"]["completion_tokens"]
            except (KeyError, IndexError, TypeError):
                raise ValueError(
                    "réponse llama-server sans contenu/"
                    "arrêt/jetons")
            if not isinstance(content, str) \
                    or not isinstance(stop_reason, str) \
                    or not stop_reason \
                    or type(tokens) is not int or tokens < 0:
                raise ValueError(
                    "réponse llama-server non conforme")
            return {"text": content,
                    "stop_reason": stop_reason,
                    "tokens": tokens}

        call.provenance = expected_loop_provenance(port)
        call.command = command
        yield call
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def preflight_loop_real(gguf_path, llama_server_path,
                        checkout_fn=None, **preflight_kwargs):
    """Prévol réel sans génération ni démarrage serveur."""
    from shion_data.loop_failure_diagnostic_dry_run import (
        load_loop_panel, validate_schedule)
    from shion_data.qwen_micro_comparison_evaluator import (
        preflight_qwen, require_complete_checkout)
    records, anchor = load_loop_panel()
    schedule = validate_schedule(records, anchor["manifest"])
    checkout = require_complete_checkout(checkout_fn)
    preflight = preflight_qwen(
        gguf_path, llama_server_path, **preflight_kwargs)
    settings = pinned_settings()
    return {
        "mode": "loop_diagnostic_preflight_no_generation",
        "generation_performed": False,
        "manifest_sha256": anchor["manifest_sha256"],
        "protocol_sha256": anchor["manifest"]["protocol_sha256"],
        "scorer_sha256": scorer_identity(),
        "schedule_generations": len(schedule),
        "settings": settings,
        "settings_sha256": _canonical_sha256(settings),
        "budget": dict(BUDGET),
        "checkout_sha256": checkout["checkout_sha256"],
        "tracked_files": checkout["tracked_files"],
        "provenance_template": expected_loop_provenance(1),
        "mem_available_bytes": preflight["mem_available_bytes"],
    }


def _check_output_destination(out):
    basename = os.path.basename(os.path.abspath(out))
    if basename in _PROTECTED_BASENAMES \
            or basename.startswith("qwen_micro_comparison"):
        raise ValueError(
            "lot boucles réel: sortie protégée refusée: %s "
            "(fail-closed)" % basename)
    return basename


@contextmanager
def reserve_output(out=DEFAULT_OUT):
    """Réserve une destination neuve avant tout backend.

    Ylan 6427729108 : la CLI réelle ouvrait le backend et
    appelait le runner avant de refuser une sortie
    existante. Ici le fichier est créé en exclusif (``x``)
    et le descripteur gardé ouvert pendant toute la mesure ;
    sortie existante ou protégée = refus avant l'ouverture
    du backend, zéro appel. Si la mesure échoue ensuite, la
    réservation vide reste en place : la tentative suivante
    doit viser une autre destination (fail-closed, pas de
    relance silencieuse sur le même fichier)."""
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
        "--run-qwen-loop", action="store_true",
        help="entrée réelle distincte, 12 requêtes appariées")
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
                "lot boucles réel: prévol non confirmé "
                "(fail-closed, aucun modèle chargé)")
        if not args.gguf or not args.llama_server:
            raise SystemExit(
                "lot boucles réel: --gguf et --llama-server "
                "requis")
        result = preflight_loop_real(
            args.gguf, args.llama_server)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    # Génération réelle : confirmation explicite d'abord,
    # aucun chargement sans elle (préparation seulement
    # avant revue Ylan, aucun score produit ici).
    if not args.confirm_real_generation:
        raise SystemExit(
            "lot boucles réel: génération réelle non "
            "confirmée (fail-closed, aucun modèle chargé)")
    if not args.gguf or not args.llama_server:
        raise SystemExit(
            "lot boucles réel: --gguf et --llama-server requis")
    # Destination réservée AVANT chargement du panel,
    # ouverture du backend et tout appel runner (Ylan
    # 6427729108) : existante/protégée = zéro appel.
    # backend_factory/panel_loader/runner injectables pour
    # le témoin à blanc ; défauts = chemin réel épinglé.
    if panel_loader is None:
        from shion_data.loop_failure_diagnostic_dry_run import (
            load_loop_panel)
        panel_loader = load_loop_panel
    backend_factory = backend_factory or llama_loop_backend
    runner = runner or run_loop_real
    reservation = reserve_output(args.out)
    try:
        handle = reservation.__enter__()
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(
            "lot boucles réel refusé avant tout appel "
            "(fail-closed): %s" % exc)
    try:
        records, anchor = panel_loader()
        with backend_factory(
                args.gguf, args.llama_server,
                port=args.port) as backend:
            report = runner(
                records, anchor, backend,
                provenance=backend.provenance)
        _dump_report(report, handle)
    finally:
        reservation.__exit__(None, None, None)
    print(json.dumps(
        {"mode": report["mode"],
         "generations": report["generations"],
         "aggregate": report["aggregate"]["by_condition"],
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
