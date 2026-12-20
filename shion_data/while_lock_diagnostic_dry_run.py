"""Témoin à blanc du lanceur du lot verrou WHILE.

Ylan 6432484048 : rejeu 52/52, contrôles zéro/un tour
validés, mais un arrêt des deux moteurs et une sortie
fausse sur la seule sonde ``zero_turn`` étaient journalisés
tous deux ``contract_mismatch`` sans codes. Ce module
distinct transporte le calendrier apparié du manifeste
(12 cas, 24 requêtes, rappel groupé / rappel + invariant
alternés) vers un backend factice uniquement, score chaque
réponse factice et journalise, par sonde sémantique
(base, paramètres, zéro tour, un tour), la classe de
comportement et les codes VM/tree-walker assainis séparés.
Aucun modèle chargé, aucune inférence, aucun entraînement,
aucun score modèle (``fake_backend=true``,
``generation_performed=false``). Banc figé fermé, Shion
désactivé, 7B référence externe uniquement le jour d'une
éventuelle mesure relue, CALL secondaire.

Fail-closed : ancre/manifeste/calendrier incohérent refusé
avant tout appel factice ; réponse factice non conforme
refusée ; destination réservée en exclusif avant le
chargement du panel et tout appel (Ylan 6432550894 : la
CLI faisait 24 appels factices avant de refuser une sortie
existante ou protégée), sorties protégées refusées.
Aucun mode réel n'existe dans ce module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(
    HERE, "data", "while_lock_diagnostic_panel_manifest.json")
DEFAULT_OUT = os.path.join(
    HERE, "data",
    "while_lock_diagnostic_dry_run_fake_report.json")
_PROTECTED_BASENAMES = {
    "while_lock_diagnostic_panel_manifest.json",
    "triplet_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_dry_run_fake_journal.json",
    "loop_failure_diagnostic_real_report.json",
    "qwen_micro_comparison_panel_manifest.json",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FAKE_RESPONSE_KEYS = {"stop_reason", "tokens", "text"}
_CONDITIONS = ("grouped_reminder", "grouped_plus_invariant")
_ROW_KEYS = (
    "parse", "run", "vm_faithful_dev",
    "structural_compliance", "structural_scoped_imposed",
    "imposed_name_compliance", "signature_compliance",
    "semantic_check_passed", "full_compliance")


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


def scorer_sha256():
    entries = []
    for name in ("while_lock_diagnostic_panel.py",
                 "while_lock_diagnostic_dry_run.py",
                 "qwen_micro_comparison_evaluator.py",
                 "dev_evaluator.py", "synthetic.py"):
        entries.append("%s:%s" % (name, _file_sha256(
            os.path.join(HERE, name))))
    return hashlib.sha256(
        "\n".join(entries).encode()).hexdigest()


def load_while_panel(manifest_path=MANIFEST_PATH):
    """Régénère les 12 cas et refuse si l'ancre diffère."""
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.while_lock_diagnostic_panel import (
        generate_panel, manifest_sha256, panel_manifest)
    with open(manifest_path, encoding="utf-8") as handle:
        anchor = json.load(handle)
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records = generate_panel(ph, oh)
    manifest = panel_manifest(records)
    if not isinstance(anchor, dict) \
            or anchor.get("manifest") != manifest \
            or anchor.get("manifest_sha256") \
            != manifest_sha256(manifest):
        raise ValueError(
            "lot WHILE: ancre != manifeste régénéré "
            "(fail-closed, avant tout appel)")
    return records, anchor


def transmitted_prompt(record, condition):
    from shion_data.while_lock_diagnostic_panel import (
        GROUPED_REMINDER, INVARIANT_REMINDER)
    base = record["messages"][1]["content"]
    if condition == "grouped_reminder":
        return base + GROUPED_REMINDER
    if condition == "grouped_plus_invariant":
        return base + INVARIANT_REMINDER
    raise ValueError("condition inconnue: %r (fail-closed)"
                     % (condition,))


def validate_schedule(records, manifest):
    """24 entrées appariées cohérentes, sinon fail-closed."""
    from shion_data.synthetic import prompt_digest
    from shion_data.while_lock_diagnostic_panel import (
        condition_schedule)
    if len(records) != 12:
        raise ValueError("lot WHILE: panel != 12 cas "
                         "(fail-closed)")
    schedule = manifest.get("condition_schedule") \
        if isinstance(manifest, dict) else None
    if schedule != condition_schedule(records):
        raise ValueError(
            "lot WHILE: calendrier du manifeste != "
            "calendrier régénéré (fail-closed)")
    if len(schedule) != 24:
        raise ValueError("lot WHILE: calendrier != 24 "
                         "requêtes (fail-closed)")
    by_id = {r["id"]: r for r in records}
    for index, record in enumerate(records):
        pair = schedule[2 * index:2 * index + 2]
        expected_first = ("grouped_reminder"
                          if index % 2 == 0
                          else "grouped_plus_invariant")
        if [e["case_id"] for e in pair] != [record["id"]] * 2 \
                or pair[0]["condition"] != expected_first \
                or {e["condition"] for e in pair} != set(
                    _CONDITIONS) \
                or [e["position_in_case"] for e in pair] != [0, 1] \
                or any(e["category"] != record["category"]
                       for e in pair):
            raise ValueError(
                "lot WHILE: paire appariée incohérente "
                "pour %s (fail-closed)" % record["id"])
        for entry in pair:
            digest = prompt_digest(transmitted_prompt(
                by_id[entry["case_id"]], entry["condition"]))
            if entry["prompt_sha256"] != digest \
                    or not _HEX64.match(entry["prompt_sha256"]):
                raise ValueError(
                    "lot WHILE: empreinte de prompt "
                    "incohérente pour %s/%s (fail-closed)"
                    % (entry["case_id"], entry["condition"]))
    return schedule


def fake_backend(request):
    """Backend factice : aucun modèle, réponse vide factice."""
    return {"stop_reason": "fake_stop", "tokens": 0,
            "text": ""}


def _diagnostics(record, text, row=None):
    """Journal sans brut : format/syntaxe/VM global, premier
    écart WHILE statique, et journal par sonde sémantique
    avec codes séparés (Ylan 6432484048)."""
    from shion_data.dev_evaluator import (
        extract_code, response_diagnostic)
    from shion_data.qwen_micro_comparison_evaluator import (
        semantic_failed_probe, semantic_probe_diagnostics)
    from shion_data.while_lock_diagnostic_panel import (
        while_diagnostic)
    code = extract_code(text or "")
    diag = response_diagnostic(record, text, row=row)
    diag["while_diagnostic"] = while_diagnostic(record, code)
    diag["semantic_failed_probe"] = semantic_failed_probe(
        record, code)
    diag["semantic_probe_diagnostics"] = \
        semantic_probe_diagnostics(record, code)
    return diag


def _aggregate(rows):
    def core(subset):
        out = {k: sum(1 for r in subset if r[k])
               for k in _ROW_KEYS}
        out["scheduled"] = len(subset)
        out["attempted"] = len(subset)
        out["completed"] = len(subset)
        out["not_sent"] = 0
        out["n"] = len(subset)
        return out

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
    }


def validate_anchor(records, anchor):
    """Ancre vérifiée à l'appel direct, avant tout appel."""
    from shion_data.while_lock_diagnostic_panel import (
        manifest_sha256, panel_manifest)
    manifest = anchor.get("manifest") \
        if isinstance(anchor, dict) else None
    regenerated = panel_manifest(records)
    if manifest != regenerated \
            or anchor.get("manifest_sha256") \
            != manifest_sha256(regenerated):
        raise ValueError(
            "lot WHILE: ancre != manifeste régénéré à "
            "l'appel direct (fail-closed, avant tout appel)")
    return manifest


def run_dry_run(records, anchor, backend=None):
    """24 requêtes factices -> scorer -> agrégats, sans brut."""
    from shion_data.qwen_micro_comparison_evaluator import score
    from shion_data.synthetic import SYSTEM_PROMPT, prompt_digest
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot WHILE: empreinte de manifeste "
                         "invalide (fail-closed)")
    backend = backend or fake_backend
    by_id = {r["id"]: r for r in records}
    rows, journal = [], []
    for sequence, entry in enumerate(schedule, start=1):
        record = by_id[entry["case_id"]]
        prompt = transmitted_prompt(record, entry["condition"])
        request = {
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}],
        }
        reply = backend(request)
        if not isinstance(reply, dict) \
                or not set(reply) <= _FAKE_RESPONSE_KEYS \
                or not isinstance(reply.get("text"), str) \
                or not isinstance(reply.get("stop_reason"), str) \
                or not reply["stop_reason"] \
                or type(reply.get("tokens")) is not int \
                or reply["tokens"] < 0:
            raise ValueError(
                "lot WHILE: réponse factice non conforme "
                "(fail-closed)")
        sent_sha = prompt_digest(
            request["messages"][1]["content"])
        if sent_sha != entry["prompt_sha256"]:
            raise ValueError(
                "lot WHILE: prompt transmis != calendrier "
                "(fail-closed)")
        row = score(record, reply["text"])
        row["condition"] = entry["condition"]
        row["position_in_case"] = entry["position_in_case"]
        rows.append(row)
        journal.append({
            "sequence": sequence,
            "case_id": entry["case_id"],
            "category": entry["category"],
            "condition": entry["condition"],
            "position_in_case": entry["position_in_case"],
            "prompt_sha256": sent_sha,
            "messages_sha256": _canonical_sha256(
                request["messages"]),
            "stop_reason": reply["stop_reason"],
            "tokens": reply["tokens"],
            "diagnostics": _diagnostics(
                record, reply["text"], row=row),
            "fake": True,
        })
    report = {
        "mode": "while_lock_diagnostic_dry_run_fake",
        "fake_backend": True,
        "generation_performed": False,
        "model_score": False,
        "manifest_sha256": manifest_sha,
        "protocol_sha256": manifest["protocol_sha256"],
        "scorer_sha256": scorer_sha256(),
        "scheduled_generations": len(schedule),
        "generations": len(journal),
        "generations_completed": len(journal),
        "generations_not_sent": 0,
        "generations_infra_failure": 0,
        "rows": rows,
        "aggregate": _aggregate(rows),
        "journal": journal,
    }
    report["report_sha256"] = _canonical_sha256(report)
    return report


def _check_output_destination(out):
    basename = os.path.basename(os.path.abspath(out))
    if basename in _PROTECTED_BASENAMES \
            or basename.startswith("qwen_micro_comparison"):
        raise ValueError(
            "lot WHILE: sortie protégée refusée: %s "
            "(fail-closed)" % basename)
    return basename


@contextmanager
def reserve_output(out=DEFAULT_OUT):
    """Réserve une destination neuve avant tout appel.

    Ylan 6432550894 (79/79) : la CLI faisait les 24 appels
    factices avant de refuser une sortie existante ou
    protégée. Ici le fichier est créé en exclusif (``x``)
    et le descripteur gardé ouvert pendant tout le parcours
    ; sortie existante ou protégée = refus avant le
    chargement du panel et tout appel, zéro appel. Si le
    parcours échoue ensuite, la réservation vide reste en
    place : la tentative suivante doit viser une autre
    destination (fail-closed, pas de relance silencieuse
    sur le même fichier). Même motif que le lanceur
    boucles validé (Ylan 6427729108)."""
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


def main(argv=None, *, backend=None, panel_loader=None,
         runner=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.while_lock_diagnostic_dry_run")
    parser.add_argument(
        "--fake-dry-run", action="store_true", required=True,
        help="seul mode : parcours factice des 24 requêtes, "
             "aucune inférence")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    # Destination réservée AVANT chargement du panel et
    # tout appel factice (Ylan 6432550894) : existante ou
    # protégée = zéro appel. backend/panel_loader/runner
    # injectables pour le témoin zéro appel ; défauts =
    # parcours factice épinglé, aucun mode réel.
    panel_loader = panel_loader or load_while_panel
    runner = runner or run_dry_run
    reservation = reserve_output(args.out)
    try:
        handle = reservation.__enter__()
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(
            "lot WHILE à blanc refusé avant tout appel "
            "(fail-closed): %s" % exc)
    try:
        records, anchor = panel_loader()
        report = runner(records, anchor, backend=backend)
        _dump_report(report, handle)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit("lot WHILE à blanc refusé "
                         "(fail-closed): %s" % exc)
    finally:
        reservation.__exit__(None, None, None)
    print(json.dumps(
        {"mode": report["mode"], "fake_backend": True,
         "generation_performed": False,
         "generations": report["generations"],
         "manifest_sha256": report["manifest_sha256"],
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
