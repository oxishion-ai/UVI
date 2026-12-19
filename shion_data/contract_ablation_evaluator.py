"""Lanceur distinct de l'ablation contrat : panel 48, pas v10/90.

Valide l'ancre du lot 48 avant toute génération, mesure les deux
checkpoints attendus (v5, v11) brut vs contrat, décodage épinglé.
Aucune inférence sans revue Ylan : ``--fake-backend`` prouve le
chemin 4x48 sans modèle.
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

MANIFEST_PATH = os.path.join(
    HERE, "data", "contract_ablation_panel_manifest.json")
REQUIRED = {
    "def_threshold_named": ("function", "condition_in_function"),
    "def_loop_named": ("function", "loop"),
    "state_loop_protected": ("while_loop", "condition_in_loop"),
    "diagnostic_threshold": ("condition",),
}
EXPECTED_CHECKPOINTS = {
    "v5": os.path.expanduser("~/workspace/runs/track-b-v5-micro"),
    "v11": os.path.expanduser("~/workspace/runs/track-b-v11-trial"),
}
SETTINGS = {"temperature": 0.2, "top_p": 0.9,
            "repetition_penalty": 1.0, "max_new_tokens": 160,
            "seed": 1234}


def load_panel():
    """Régénère les 48 cas et refuse si l'ancre diffère."""
    from shion_data.contract_ablation_panel import (
        generate_panel, manifest_sha256, panel_manifest)
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        anchor = json.load(handle)
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records = generate_panel(ph, oh)
    manifest = panel_manifest(records)
    if manifest != anchor["manifest"] or \
            manifest_sha256(manifest) != anchor["manifest_sha256"]:
        raise SystemExit("contract_ablation: ancre 48 != manifeste "
                         "régénéré (fail-closed, avant génération)")
    if len(records) != 48:
        raise SystemExit("contract_ablation: panel != 48 cas")
    return records, anchor


def score(record, text):
    from shion_data.dev_evaluator import extract_code
    from shion_data.dev_panel import protected_state_preserved
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import ast_constructs
    code = extract_code(text)
    check = verify_code(code, record["expected_output"])
    constructs = ast_constructs(code)
    protected = protected_state_preserved(
        code, record.get("protected_vars", []))
    imposed = None
    if record["imposed_name_applicable"]:
        reference = extract_code(record["messages"][2]["content"])
        name = re.search(r"^DEF\s+([A-Za-z_]\w*)\s*\(",
                         reference, re.M).group(1)
        imposed = bool(name in constructs["function_defs"]
                       and name in constructs["function_calls"])
    structural = all(constructs.get(n)
                     for n in REQUIRED[record["category"]])
    vm = bool(check["parse"] and check["run"] and check["vm_agree"]
              and check["output_match"] and protected)
    return {"id": record["id"], "category": record["category"],
            "parse": bool(check["parse"]),
            "run": bool(check["run"]), "vm_faithful_dev": vm,
            "structural_compliance": bool(structural),
            "imposed_name_compliance": imposed,
            "protected_state_preserved": bool(protected),
            "intersection": bool(vm and structural)}


def aggregate(rows):
    keys = ("parse", "run", "vm_faithful_dev",
            "structural_compliance", "intersection")
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["imposed"] = sum(1 for r in rows
                         if r["imposed_name_compliance"])
    out["imposed_n"] = sum(
        1 for r in rows if r["imposed_name_compliance"] is not None)
    out["n"] = len(rows)
    return out


def run_ablation(records, backends):
    """backends: {label: callable(prompt)->text}. 4 mesures."""
    from shion_data.instruction_scaffold import apply_scaffold
    results = {}
    for label, backend in backends.items():
        for contract in (False, True):
            rows = []
            for record in records:
                prompt = record["messages"][1]["content"]
                if contract:
                    prompt = apply_scaffold(prompt)
                rows.append(score(record, backend(prompt)))
            key = "%s+%s" % (label, "contrat" if contract
                              else "brut")
            results[key] = {"rows": rows,
                            "aggregate": aggregate(rows)}
    return results


def real_backend(checkpoint):
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import DecodingSettings, engine_backend
    engine = ShionEngine(checkpoint, config_from_meta(
        load_meta(checkpoint)), max_resident_layers=8)
    backend = engine_backend(engine)
    cfg = DecodingSettings(temperature=0.2, top_p=0.9,
                           repetition_penalty=1.0)
    return lambda prompt: backend(prompt, cfg, SETTINGS["seed"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.contract_ablation_evaluator")
    parser.add_argument("--fake-backend", action="store_true",
                        help="prouve le chemin 4x48 sans modèle")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    records, anchor = load_panel()  # ancre validée avant génération
    identities = {}
    if args.fake_backend:
        calls = []
        def fake(prompt):
            calls.append(prompt)
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        backends = {"v5": fake, "v11": fake}
    else:
        from shion_data.dev_gate import checkpoint_identity
        backends = {}
        for label, path in EXPECTED_CHECKPOINTS.items():
            identities[label] = checkpoint_identity(path)
            backends[label] = real_backend(path)
    results = run_ablation(records, backends)
    report = {"manifest_sha256": anchor["manifest_sha256"],
              "settings": SETTINGS, "identities": identities,
              "fake_backend": bool(args.fake_backend),
              "results": results,
              "produced_by":
                  "shion_data.contract_ablation_evaluator"}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    for key, value in results.items():
        print(key, value["aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
