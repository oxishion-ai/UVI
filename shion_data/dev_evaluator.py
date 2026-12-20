"""Évaluateur dev épinglé : produit le rapport de porte, pas à la main.

Régénère le panel v10, vérifie son manifeste contre l'ancre
commitée (refus si désaccord), mesure un checkpoint aux réglages
effectifs épinglés de ``dev_gate``, et écrit un rapport de porte
complet (lignes par cas + identités ancrées : manifeste, réglages,
identité checkpoint calculée sur le dossier évalué). Le rapport
baseline/candidat se combine ensuite sans édition manuelle via
``--combine`` qui recalcule ``strict_dev_gate``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

MANIFEST_PATH = os.path.join(HERE, "data",
                             "dev_panel_v10_manifest.json")


def extract_code(text):
    match = re.search(r"```uvi\n(.*?)```", text, re.S)
    return match.group(1) if match else text


def format_diagnostic(text):
    """Diagnostic de format séparé du score brut (audit §4).

    Politique confirmée (Ylan 7878547813/6427648929, Axel
    20 déc.) : le score brut reste celui d'extract_code tel
    quel ; CRLF, casse de la clôture, blocs multiples et
    prose hors bloc sont classés ici, en diagnostic séparé,
    et ne modifient ni parse ni conformité.
    """
    raw = text or ""
    fences = re.findall(r"```([^\n`\r]*)", raw)
    blocks = re.findall(r"```uvi\n(.*?)```", raw, re.S)
    prose = re.sub(r"```uvi\n.*?```", "", raw, flags=re.S)
    return {
        "format_crlf": "\r\n" in raw or "\r" in raw,
        "format_fence_count": len(fences),
        "format_uvi_block_count": len(blocks),
        "format_multiple_blocks": len(blocks) > 1,
        "format_fence_case_variant": any(
            f.strip() and f.strip() != "uvi"
            and f.strip().lower() == "uvi" for f in fences),
        "format_prose_outside_block": bool(
            blocks and prose.strip()),
    }


_ERROR_ID = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
# Un seul bloc, clôture insensible à la casse et fins de ligne
# CRLF/CR tolérées : normalisation de DIAGNOSTIC uniquement.
# extract_code et le score brut restent inchangés (Ylan
# 6427729108 : distinguer bloc mal formaté récupérable et
# vraie erreur de syntaxe, sans correction silencieuse).
_SINGLE_BLOCK = re.compile(
    r"\A[ \t]*```[ \t]*uvi[ \t]*(?:\r\n|\r|\n)"
    r"(.*?)```[ \t]*(?:\r\n|\r|\n)?[ \t]*\Z",
    re.S | re.I)


def _sanitized_error_id(value):
    return value if isinstance(value, str) \
        and _ERROR_ID.match(value) else None


def first_syntax_error_id(code):
    """Premier identifiant d'erreur UVI assaini, ou None.

    Seul le code structuré du diagnostic est rendu
    (``SourceDiagnostic.code`` / ``LayoutError.code``,
    filtré par liste de forme) ; jamais le message, qui
    peut citer du code brut. Un ``UnknownNode`` imbriqué
    donne ``UNKNOWN_NODE`` sans son texte. Une exception
    sans code structuré donne ``PARSER_ERROR_UNSPECIFIED``
    plutôt que du texte libre."""
    if not (code or "").strip():
        return "EMPTY_OUTPUT"
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    import uvi_engine
    try:
        nodes = uvi_engine.UVIParser(
            uvi_engine.UVILexer()).parse_program(
                (code or "").splitlines())
    except Exception as exc:
        diagnostic = getattr(exc, "diagnostic", None)
        return (_sanitized_error_id(
                    getattr(diagnostic, "code", None))
                or _sanitized_error_id(getattr(exc, "code", None))
                or "PARSER_ERROR_UNSPECIFIED")
    seen = set()

    def walk(value):
        if id(value) in seen:
            return None
        if isinstance(value, (list, tuple)):
            seen.add(id(value))
            for item in value:
                found = walk(item)
                if found:
                    return found
            return None
        if type(value).__name__ == "UnknownNode":
            return "UNKNOWN_NODE"
        if hasattr(value, "__dict__"):
            seen.add(id(value))
            for item in vars(value).values():
                found = walk(item)
                if found:
                    return found
        return None

    return walk(nodes or [])


def diagnostic_normalized_code(text):
    """Code d'un unique bloc CRLF/casse, sinon None.

    Diagnostic seulement : ce code normalisé ne nourrit ni
    extract_code ni aucun score ; il sert à dire si seul le
    format du bloc empêchait le parse brut."""
    if (text or "").count("```") != 2:
        return None
    match = _SINGLE_BLOCK.match(text or "")
    if not match:
        return None
    return match.group(1).replace("\r\n", "\n").replace(
        "\r", "\n")


def response_diagnostic(record, text, row=None):
    """Diagnostics séparés du score brut, sans contenu brut.

    - ``raw_first_syntax_error_id`` : premier identifiant
      assaini sur le code extrait tel quel (score brut) ;
    - ``normalized_first_syntax_error_id`` : même relevé sur
      l'unique bloc normalisé CRLF/casse en diagnostic seul
      (None si récupérable ou sans bloc unique distinct) ;
    - ``format_only_recoverable_parse`` : le brut échoue au
      parse mais l'unique bloc normalisé parse — bloc mal
      formaté, pas vraie erreur de syntaxe ;
    - ``vm_behavior_class`` : arrêt d'exécution, arrêt VM
      seul (tree-walker propre, VM piégée), sorties des deux
      moteurs différentes, trace différente ou contrat/
      construction non respecté (Ylan 6431960870 : les deux
      désaccords VM ne sont plus regroupés) ;
    - ``vm_error_code`` / ``tree_walker_error_code`` : codes
      assainis séparés, jamais les messages.
    Aucun message d'erreur ni texte n'est journalisé."""
    from shion_data.synthetic import verify_code
    raw = text or ""
    fmt = format_diagnostic(raw)
    code = extract_code(raw)
    extraction_applied = code != raw
    normalized = diagnostic_normalized_code(raw)
    normalized_id = (first_syntax_error_id(normalized)
                     if normalized is not None else None)
    if not code.strip():
        return {"parser_error_class": "empty_output",
                "raw_first_syntax_error_id": "EMPTY_OUTPUT",
                "normalized_first_syntax_error_id":
                    normalized_id,
                "format_only_recoverable_parse": False,
                "vm_behavior_class": "not_parsed",
                "vm_error_code": None,
                "tree_walker_error_code": None,
                "extraction_applied": extraction_applied,
                "extraction_only_recovered_parse": False,
                **fmt}
    check = verify_code(code, record["expected_output"])
    raw_id = first_syntax_error_id(code)
    # verify_code ne rejette que le UnknownNode de tête ; un
    # UnknownNode imbriqué reste une erreur de syntaxe ici.
    parsed = bool(check["parse"]) and raw_id is None
    if parsed and check["run"]:
        error_class = "none"
    elif parsed:
        error_class = "runtime_error"
    else:
        error_class = "parser_error"
    recoverable = bool(not parsed and normalized is not None
                       and normalized_id is None)
    recovered = False
    if extraction_applied and check["parse"]:
        recovered = not verify_code(
            raw, record["expected_output"])["parse"]
    trapped = check.get("vm_trapped")
    vm_code = None
    if trapped:
        match = re.match(r"[A-Z][A-Z0-9_]*", str(trapped))
        vm_code = match.group(0) if match else "VM_TRAPPED"
    diagnostics = check.get("diagnostics") or []
    tree_code = diagnostics[0].get("kind") if diagnostics \
        else None
    if not parsed:
        vm_class = "not_parsed"
    elif not check["run"]:
        vm_class = "execution_stop"
    elif not check["vm_agree"] and trapped:
        vm_class = "vm_execution_stop"
    elif not check["vm_agree"]:
        vm_class = "vm_output_disagreement"
    elif not check["output_match"]:
        vm_class = "trace_mismatch"
    elif row is not None and not row.get("full_compliance"):
        vm_class = "contract_mismatch"
    else:
        vm_class = "compliant"
    return {"parser_error_class": error_class,
            "raw_first_syntax_error_id": raw_id,
            "normalized_first_syntax_error_id": normalized_id,
            "format_only_recoverable_parse": recoverable,
            "vm_behavior_class": vm_class,
            "vm_error_code": vm_code,
            "tree_walker_error_code": tree_code,
            "extraction_applied": extraction_applied,
            "extraction_only_recovered_parse": bool(recovered),
            **fmt}


def load_anchor():
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def measure(checkpoint, scaffold=False):
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import DecodingSettings, engine_backend
    from shion_data.dev_gate import (EXPECTED_EFFECTIVE_SETTINGS,
                                     PREREGISTRATION,
                                     checkpoint_identity,
                                     manifest_sha256)
    from shion_data.dev_panel import (REQUIRED, generate_panel,
                                      panel_manifest,
                                      protected_state_preserved)
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import ast_constructs

    anchor = load_anchor()
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records, stats = generate_panel(eval_prompt_hashes=ph,
                                    eval_output_hashes=oh)
    manifest = panel_manifest(records)
    if manifest != anchor["manifest"]:
        raise SystemExit(
            "dev_evaluator: manifeste régénéré != ancre commitée "
            "(fail-closed)")
    if manifest_sha256(manifest) != anchor["manifest_sha256"]:
        raise SystemExit("dev_evaluator: empreinte manifeste != "
                         "ancre (fail-closed)")
    engine = ShionEngine(checkpoint, config_from_meta(
        load_meta(checkpoint)), max_resident_layers=8)
    backend = engine_backend(engine)
    cfg = DecodingSettings(temperature=0.2, top_p=0.9,
                           repetition_penalty=1.0)
    rows = []
    for record in records:
        prompt = record["messages"][1]["content"]
        if scaffold:
            from shion_data.instruction_scaffold import apply_scaffold
            prompt = apply_scaffold(prompt)
        text = backend(prompt, cfg, 1234)
        code = extract_code(text)
        check = verify_code(code, record["expected_output"])
        constructs = ast_constructs(code)
        structural = all(constructs.get(name)
                         for name in REQUIRED[record["category"]])
        imposed = None
        if record["imposed_name_applicable"]:
            reference = extract_code(record["messages"][2]["content"])
            name = re.search(r"^DEF\s+([A-Za-z_]\w*)\s*\(",
                             reference, re.M).group(1)
            imposed = bool(
                name in constructs["function_defs"]
                and name in constructs["function_calls"])
        rows.append({
            "id": record["id"], "category": record["category"],
            "parse": bool(check["parse"]), "run": bool(check["run"]),
            "protected_state_preserved": bool(
                protected_state_preserved(
                    code, record.get("protected_vars", []))),
            "vm_faithful_dev": bool(
                check["parse"] and check["run"]
                and check["vm_agree"] and check["output_match"]
                and protected_state_preserved(
                    code, record.get("protected_vars", []))),
            "structural_compliance": bool(structural),
            "imposed_name_compliance": imposed,
            "response": text})
        print(record["id"], rows[-1]["parse"], rows[-1]["run"],
              rows[-1]["vm_faithful_dev"], flush=True)
    identity = dict(EXPECTED_EFFECTIVE_SETTINGS)
    identity["manifest_sha256"] = anchor["manifest_sha256"]
    identity["preregistration_version"] = PREREGISTRATION["version"]
    identity["checkpoint_identity"] = checkpoint_identity(checkpoint)
    identity["instruction_scaffold"] = bool(scaffold)
    return {"panel_stats": stats, "manifest": manifest,
            "identity": identity, "rows": rows,
            "checkpoint": checkpoint,
            "produced_by": "shion_data.dev_evaluator (pinned)"}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="shion_data.dev_evaluator")
    parser.add_argument("--checkpoint")
    parser.add_argument("--scaffold", action="store_true",
                        help="aide déterministe extraite de la consigne")
    parser.add_argument("--out")
    parser.add_argument("--combine", nargs=2,
                        metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args(argv)
    if args.combine:
        from shion_data.dev_gate import strict_dev_gate
        base = json.load(open(args.combine[0], encoding="utf-8"))
        cand = json.load(open(args.combine[1], encoding="utf-8"))
        if base["manifest"] != cand["manifest"]:
            raise SystemExit("manifestes différents (fail-closed)")
        gate = strict_dev_gate(
            base["rows"], cand["rows"], manifest=base["manifest"],
            baseline_identity=base["identity"],
            after_identity=cand["identity"])
        report = {"manifest": base["manifest"],
                  "baseline_rows": base["rows"],
                  "after_rows": cand["rows"],
                  "baseline_identity": base["identity"],
                  "after_identity": cand["identity"],
                  "gate": gate,
                  "produced_by": "shion_data.dev_evaluator (pinned)"}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        return 0
    report = measure(args.checkpoint, scaffold=args.scaffold)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    rows = report["rows"]
    print("n", len(rows),
          "parse", sum(r["parse"] for r in rows),
          "run", sum(r["run"] for r in rows),
          "vm", sum(r["vm_faithful_dev"] for r in rows),
          "structural", sum(r["structural_compliance"] for r in rows),
          "imposed", sum(1 for r in rows
                         if r["imposed_name_compliance"]),
          "/", sum(1 for r in rows
                   if r["imposed_name_compliance"] is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
