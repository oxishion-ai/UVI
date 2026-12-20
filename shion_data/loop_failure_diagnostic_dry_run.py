"""Lanceur à blanc de bout en bout du lot boucles 3+3.

Feu vert Ylan 6426774743 pour préparer ce lanceur à blanc,
pas pour l'inférence : le ``run_backend`` existant reste
celui de l'ancien panel 24 et ne transporte pas le
calendrier apparié du nouveau lot, donc ce module est
distinct et ne le réutilise pas. Il transporte le
calendrier apparié du manifeste (12 requêtes, ordre du
manifeste, rappel syntaxe / sans rappel alterné) vers un
backend factice uniquement, et produit un journal factice :
empreinte SHA-256 du prompt réellement transmis, raison
d'arrêt et jetons factices, aucun score réel (aucun champ
de score, aucun scorer appelé).

Fail-closed : manifeste ou calendrier incohérent refusé
avant tout appel factice ; sortie distincte de l'ancien
rapport scellé du panel 24, écriture refusée si le fichier
existe déjà (jamais d'écrasement). Aucun modèle chargé,
aucune inférence, aucun entraînement, Shion désactivé,
banc figé fermé. Aucun mode réel n'existe dans ce module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(
    HERE, "data", "loop_failure_diagnostic_panel_manifest.json")
# Sortie distincte : jamais le rapport scellé du panel 24
# ni un manifeste.
DEFAULT_OUT = os.path.join(
    HERE, "data",
    "loop_failure_diagnostic_dry_run_fake_journal.json")
_PROTECTED_BASENAMES = {
    "loop_failure_diagnostic_panel_manifest.json",
    "qwen_micro_comparison_panel_manifest.json",
    "triplet_diagnostic_panel_manifest.json",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FAKE_RESPONSE_KEYS = {"stop_reason", "tokens", "text"}


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def load_loop_panel(manifest_path=MANIFEST_PATH):
    """Régénère les 6 cas et refuse si l'ancre diffère."""
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.loop_failure_diagnostic_panel import (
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
            "lot boucles: ancre != manifeste régénéré "
            "(fail-closed, avant tout appel)")
    return records, anchor


def transmitted_prompt(record, condition):
    """Prompt utilisateur réellement transmis pour un bras."""
    from shion_data.loop_failure_diagnostic_panel import (
        SYNTAX_REMINDERS)
    base = record["messages"][1]["content"]
    if condition == "no_reminder":
        return base
    if condition == "syntax_reminder":
        return base + SYNTAX_REMINDERS[record["category"]]
    raise ValueError("condition inconnue: %r (fail-closed)"
                     % (condition,))


def validate_schedule(records, manifest):
    """Calendrier apparié cohérent, sinon refus fail-closed.

    12 entrées dans l'ordre du manifeste : par cas, les deux
    conditions appariées, ordre alterné (cas pair : rappel
    d'abord), positions 0/1, empreinte de chaque prompt
    transmis recalculée et comparée."""
    from shion_data.loop_failure_diagnostic_panel import (
        condition_schedule)
    from shion_data.synthetic import prompt_digest
    if len(records) != 6:
        raise ValueError("lot boucles: panel != 6 cas "
                         "(fail-closed)")
    schedule = manifest.get("condition_schedule") \
        if isinstance(manifest, dict) else None
    if schedule != condition_schedule(records):
        raise ValueError(
            "lot boucles: calendrier du manifeste != "
            "calendrier régénéré (fail-closed)")
    if len(schedule) != 12:
        raise ValueError("lot boucles: calendrier != 12 "
                         "requêtes (fail-closed)")
    by_id = {r["id"]: r for r in records}
    for index, record in enumerate(records):
        pair = schedule[2 * index:2 * index + 2]
        expected_first = ("syntax_reminder" if index % 2 == 0
                          else "no_reminder")
        if [e["case_id"] for e in pair] != [record["id"]] * 2 \
                or pair[0]["condition"] != expected_first \
                or {e["condition"] for e in pair} != {
                    "syntax_reminder", "no_reminder"} \
                or [e["position_in_case"] for e in pair] != [0, 1] \
                or any(e["category"] != record["category"]
                       for e in pair):
            raise ValueError(
                "lot boucles: paire appariée incohérente "
                "pour %s (fail-closed)" % record["id"])
        for entry in pair:
            digest = prompt_digest(transmitted_prompt(
                by_id[entry["case_id"]], entry["condition"]))
            if entry["prompt_sha256"] != digest \
                    or not _HEX64.match(entry["prompt_sha256"]):
                raise ValueError(
                    "lot boucles: empreinte de prompt "
                    "incohérente pour %s/%s (fail-closed)"
                    % (entry["case_id"], entry["condition"]))
    return schedule


def fake_backend(request):
    """Backend factice par défaut : aucun modèle, aucune
    génération, raison d'arrêt et jetons factices."""
    return {"stop_reason": "fake_stop", "tokens": 0,
            "text": ""}


def validate_anchor(records, anchor):
    """Ancre complète vérifiée à l'appel direct (audit §5).

    run_dry_run ne fait pas confiance à l'appelant : le
    manifeste de l'ancre doit égaler le manifeste régénéré
    des records et son empreinte doit correspondre, avant
    tout appel backend. Fail-closed.
    """
    from shion_data.loop_failure_diagnostic_panel import manifest_sha256, panel_manifest
    manifest = anchor.get("manifest") if isinstance(anchor, dict) else None
    regenerated = panel_manifest(records)
    if manifest != regenerated or anchor.get("manifest_sha256") \
            != manifest_sha256(regenerated):
        raise ValueError(
            "lot boucles: ancre != manifeste régénéré à l'appel "
            "direct (fail-closed, avant tout appel)")
    return manifest


def run_dry_run(records, anchor, backend=None):
    """12 requêtes factices ordonnées par manifeste.

    Le journal porte l'empreinte du prompt réellement
    transmis (contenu utilisateur passé au backend, système
    distinct), la raison d'arrêt et les jetons factices.
    Aucun score : le scorer n'est jamais appelé et aucun
    champ de score n'est émis ; une réponse factice portant
    un score est refusée."""
    from shion_data.synthetic import SYSTEM_PROMPT, prompt_digest
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot boucles: empreinte de manifeste "
                         "invalide (fail-closed)")
    backend = backend or fake_backend
    by_id = {r["id"]: r for r in records}
    journal = []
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
                or not isinstance(reply.get("stop_reason"), str) \
                or not reply["stop_reason"] \
                or type(reply.get("tokens")) is not int \
                or reply["tokens"] < 0:
            raise ValueError(
                "lot boucles: réponse factice non conforme "
                "(raison d'arrêt/jetons factices seuls, "
                "aucun score ; fail-closed)")
        # Empreinte du prompt réellement transmis : lue de
        # la requête passée au backend, pas recalculée du
        # record, et comparée au calendrier du manifeste.
        sent = request["messages"][1]["content"]
        sent_sha = prompt_digest(sent)
        if sent_sha != entry["prompt_sha256"]:
            raise ValueError(
                "lot boucles: prompt transmis != calendrier "
                "pour %s/%s (fail-closed)"
                % (entry["case_id"], entry["condition"]))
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
            "fake": True,
            "scored": False,
        })
    return {
        "mode": "loop_diagnostic_dry_run_fake",
        "fake_backend": True,
        "scored": False,
        "manifest_sha256": manifest_sha,
        "protocol_sha256": manifest["protocol_sha256"],
        "generations": len(journal),
        "journal": journal,
    }


def write_journal(report, out=DEFAULT_OUT):
    """Écriture exclusive : refus si la sortie existe déjà
    (l'ancien rapport scellé n'est jamais écrasé) ou si elle
    vise un manifeste / rapport du panel 24."""
    basename = os.path.basename(os.path.abspath(out))
    if basename in _PROTECTED_BASENAMES \
            or basename.startswith("qwen_micro_comparison"):
        raise ValueError(
            "lot boucles: sortie protégée refusée: %s "
            "(fail-closed, ancien rapport scellé intact)"
            % basename)
    directory = os.path.dirname(os.path.abspath(out))
    os.makedirs(directory, exist_ok=True)
    with open(out, "x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.loop_failure_diagnostic_dry_run")
    parser.add_argument(
        "--fake-dry-run", action="store_true", required=True,
        help="seul mode : journal factice des 12 requêtes, "
             "aucune inférence")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        records, anchor = load_loop_panel()
        report = run_dry_run(records, anchor)
        write_journal(report, args.out)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit("lot boucles à blanc refusé "
                         "(fail-closed): %s" % exc)
    print(json.dumps(
        {"mode": report["mode"], "fake_backend": True,
         "scored": False, "generations": report["generations"],
         "manifest_sha256": report["manifest_sha256"],
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
