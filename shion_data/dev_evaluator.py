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
