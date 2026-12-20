"""Parcours à blanc de bout en bout du lot triplet.

Ylan 6426847982 : contrôle de préservation triplet validé
(36/36 avec le lot boucles) ; suite = prouver encore le
parcours à blanc de bout en bout du triplet séparément,
avant toute génération. Ce module distinct transporte le
calendrier apparié du manifeste (12 cas, 24 requêtes,
rappel syntaxe / sans rappel alterné) vers un backend
factice uniquement, score chaque réponse factice avec
``score_triplet`` et produit lignes/agrégats de diagnostic
sans contenu brut. Aucun modèle chargé, aucune inférence,
aucun entraînement, aucun score modèle : les scores émis
sont ceux des réponses factices injectées
(``fake_backend=true``, ``generation_performed=false``).
Banc figé fermé, Shion désactivé, 7B référence externe
uniquement le jour d'une éventuelle mesure relue.

Fail-closed : ancre/manifeste/calendrier incohérent refusé
avant tout appel factice ; réponse factice non conforme
refusée ; écriture exclusive, sorties protégées refusées
(manifestes, rapports des autres lots). Aucun mode réel
n'existe dans ce module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(
    HERE, "data", "triplet_diagnostic_panel_manifest.json")
DEFAULT_OUT = os.path.join(
    HERE, "data",
    "triplet_diagnostic_dry_run_fake_report.json")
_PROTECTED_BASENAMES = {
    "triplet_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_panel_manifest.json",
    "loop_failure_diagnostic_dry_run_fake_journal.json",
    "loop_failure_diagnostic_real_report.json",
    "qwen_micro_comparison_panel_manifest.json",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FAKE_RESPONSE_KEYS = {"stop_reason", "tokens", "text"}
_ROW_KEYS = (
    "parse", "run", "vm_faithful_dev", "assignment_form",
    "retour_form", "call_form", "component_diagnostic",
    "provided_parts_preserved", "provided_parts_rewritten",
    "component_isolation", "component_isolated",
    "component_isolation_violation",
    "imposed_name_compliance", "signature_compliance",
    "semantic_check_passed", "forbidden_constructs_present",
    "full_compliance")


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
    for name in ("triplet_diagnostic_panel.py",
                 "triplet_diagnostic_dry_run.py",
                 "dev_evaluator.py", "synthetic.py"):
        entries.append("%s:%s" % (name, _file_sha256(
            os.path.join(HERE, name))))
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def load_triplet_panel(manifest_path=MANIFEST_PATH):
    """Régénère les 12 cas et refuse si l'ancre diffère."""
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.triplet_diagnostic_panel import (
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
            "lot triplet: ancre != manifeste régénéré "
            "(fail-closed, avant tout appel)")
    return records, anchor


def transmitted_prompt(record, condition):
    from shion_data.triplet_diagnostic_panel import (
        SYNTAX_REMINDERS)
    base = record["messages"][1]["content"]
    if condition == "no_reminder":
        return base
    if condition == "syntax_reminder":
        return base + SYNTAX_REMINDERS[record["category"]]
    raise ValueError("condition inconnue: %r (fail-closed)"
                     % (condition,))


def validate_schedule(records, manifest):
    """24 entrées appariées cohérentes, sinon fail-closed."""
    from shion_data.synthetic import prompt_digest
    from shion_data.triplet_diagnostic_panel import (
        condition_schedule)
    if len(records) != 12:
        raise ValueError("lot triplet: panel != 12 cas "
                         "(fail-closed)")
    schedule = manifest.get("condition_schedule") \
        if isinstance(manifest, dict) else None
    if schedule != condition_schedule(records):
        raise ValueError(
            "lot triplet: calendrier du manifeste != "
            "calendrier régénéré (fail-closed)")
    if len(schedule) != 24:
        raise ValueError("lot triplet: calendrier != 24 "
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
                "lot triplet: paire appariée incohérente "
                "pour %s (fail-closed)" % record["id"])
        for entry in pair:
            digest = prompt_digest(transmitted_prompt(
                by_id[entry["case_id"]], entry["condition"]))
            if entry["prompt_sha256"] != digest \
                    or not _HEX64.match(entry["prompt_sha256"]):
                raise ValueError(
                    "lot triplet: empreinte de prompt "
                    "incohérente pour %s/%s (fail-closed)"
                    % (entry["case_id"], entry["condition"]))
    return schedule


def fake_backend(request):
    """Backend factice : aucun modèle, réponse vide factice."""
    return {"stop_reason": "fake_stop", "tokens": 0,
            "text": ""}


def _diagnostics(record, text):
    from shion_data.dev_evaluator import (
        extract_code, format_diagnostic)
    from shion_data.synthetic import verify_code
    raw = text or ""
    fmt = format_diagnostic(raw)
    code = extract_code(raw)
    extraction_applied = code != raw
    if not code.strip():
        return {"parser_error_class": "empty_output",
                "extraction_applied": extraction_applied,
                "extraction_only_recovered_parse": False,
                **fmt}
    check = verify_code(code, record["expected_output"])
    if check["parse"] and check["run"]:
        error_class = "none"
    elif check["parse"]:
        error_class = "runtime_error"
    else:
        error_class = "parser_error"
    recovered = False
    if extraction_applied and check["parse"]:
        recovered = not verify_code(
            raw, record["expected_output"])["parse"]
    return {"parser_error_class": error_class,
            "extraction_applied": extraction_applied,
            "extraction_only_recovered_parse": bool(recovered),
            **fmt}


def _aggregate(rows):
    def core(subset):
        out = {k: sum(1 for r in subset if r[k])
               for k in _ROW_KEYS}
        out["n"] = len(subset)
        return out

    return {
        "total": core(rows),
        "by_condition": {
            condition: core([r for r in rows
                             if r["condition"] == condition])
            for condition in ("no_reminder", "syntax_reminder")},
        "by_family_condition": {
            category: {
                condition: core([
                    r for r in rows
                    if r["category"] == category
                    and r["condition"] == condition])
                for condition in ("no_reminder",
                                  "syntax_reminder")}
            for category in sorted({r["category"]
                                    for r in rows})},
    }


def validate_anchor(records, anchor):
    """Ancre complète vérifiée à l'appel direct (audit §5).

    run_dry_run ne fait pas confiance à l'appelant : le
    manifeste de l'ancre doit égaler le manifeste régénéré
    des records et son empreinte doit correspondre, avant
    tout appel backend. Fail-closed.
    """
    from shion_data.triplet_diagnostic_panel import manifest_sha256, panel_manifest
    manifest = anchor.get("manifest") if isinstance(anchor, dict) else None
    regenerated = panel_manifest(records)
    if manifest != regenerated or anchor.get("manifest_sha256") \
            != manifest_sha256(regenerated):
        raise ValueError(
            "lot triplet: ancre != manifeste régénéré à l'appel "
            "direct (fail-closed, avant tout appel)")
    return manifest


def run_dry_run(records, anchor, backend=None):
    """24 requêtes factices -> scorer -> agrégats, sans brut.

    Le texte factice n'est jamais journalisé ; seuls
    empreintes, raison d'arrêt/jetons factices, diagnostics
    assainis et lignes de score des réponses factices."""
    from shion_data.synthetic import SYSTEM_PROMPT, prompt_digest
    from shion_data.triplet_diagnostic_panel import score_triplet
    manifest = validate_anchor(records, anchor)
    schedule = validate_schedule(records, manifest)
    manifest_sha = anchor.get("manifest_sha256")
    if not isinstance(manifest_sha, str) \
            or not _HEX64.match(manifest_sha):
        raise ValueError("lot triplet: empreinte de manifeste "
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
                "lot triplet: réponse factice non conforme "
                "(fail-closed)")
        sent_sha = prompt_digest(
            request["messages"][1]["content"])
        if sent_sha != entry["prompt_sha256"]:
            raise ValueError(
                "lot triplet: prompt transmis != calendrier "
                "(fail-closed)")
        row = score_triplet(record, reply["text"])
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
            "diagnostics": _diagnostics(record, reply["text"]),
            "fake": True,
        })
    report = {
        "mode": "triplet_diagnostic_dry_run_fake",
        "fake_backend": True,
        "generation_performed": False,
        "model_score": False,
        "manifest_sha256": manifest_sha,
        "protocol_sha256": manifest["protocol_sha256"],
        "scorer_sha256": scorer_sha256(),
        "generations": len(journal),
        "rows": rows,
        "aggregate": _aggregate(rows),
        "journal": journal,
    }
    report["report_sha256"] = _canonical_sha256(report)
    return report


def write_report(report, out=DEFAULT_OUT):
    basename = os.path.basename(os.path.abspath(out))
    if basename in _PROTECTED_BASENAMES \
            or basename.startswith("qwen_micro_comparison"):
        raise ValueError(
            "lot triplet: sortie protégée refusée: %s "
            "(fail-closed)" % basename)
    directory = os.path.dirname(os.path.abspath(out))
    os.makedirs(directory, exist_ok=True)
    with open(out, "x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.triplet_diagnostic_dry_run")
    parser.add_argument(
        "--fake-dry-run", action="store_true", required=True,
        help="seul mode : parcours factice des 24 requêtes, "
             "aucune inférence")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        records, anchor = load_triplet_panel()
        report = run_dry_run(records, anchor)
        write_report(report, args.out)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit("lot triplet à blanc refusé "
                         "(fail-closed): %s" % exc)
    print(json.dumps(
        {"mode": report["mode"], "fake_backend": True,
         "generation_performed": False,
         "generations": report["generations"],
         "manifest_sha256": report["manifest_sha256"],
         "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
