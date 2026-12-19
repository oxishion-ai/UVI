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
            "repetition_penalty": 1.0, "frequency_penalty": 0.0,
            "no_repeat_ngram_size": 0, "max_new_tokens": 160,
            "seed": 1234}
# Identités réelles épinglées avant chargement (Ylan 6425410579) :
# v5 = référence baseline panel v10, v11 = rapport essai unique.
# Un checkpoint quelconque au bon chemin, ou v5/v11 échangés,
# est refusé au prévol, avant toute génération.
EXPECTED_IDENTITIES = {
    "v5": {"weights_sha256":
           "5fe06082fd2107b574331c9852d2b12c73890f2c3e9463ce17ae7a119478865f",
           "tokenizer_sha256":
           "0232448a2f5d06ea7b1978e548ba763d2cf5d6ac3dbe573c50e763c9352faf60",
           "weight_files": 116},
    "v11": {"weights_sha256":
            "91cfaa193e178878f4d835f6aeefa9e904b89cfff8c5418d134a471689dd223a",
            "tokenizer_sha256":
            "0232448a2f5d06ea7b1978e548ba763d2cf5d6ac3dbe573c50e763c9352faf60",
            "weight_files": 116},
}


def preflight_checkpoints(paths=None, identity_fn=None):
    """Identités réelles == épinglées, v5 != v11, avant chargement."""
    if identity_fn is None:
        from shion_data.dev_gate import checkpoint_identity
        identity_fn = checkpoint_identity
    paths = paths or EXPECTED_CHECKPOINTS
    if set(paths) != set(EXPECTED_IDENTITIES):
        raise SystemExit("contract_ablation: checkpoints attendus "
                         "v5/v11 exactement (fail-closed)")
    identities = {}
    for label in ("v5", "v11"):
        identities[label] = identity_fn(paths[label])
        if identities[label] != EXPECTED_IDENTITIES[label]:
            raise SystemExit(
                "contract_ablation: identité %s réelle != épinglée "
                "(fail-closed, avant chargement)" % label)
    if identities["v5"] == identities["v11"]:
        raise SystemExit("contract_ablation: identités v5/v11 "
                         "non distinctes (fail-closed)")
    return identities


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


def _semantic_check(record, code, semantic):
    """Contrôle seuil dessus/dessous (Ylan 6425410579).

    ``==`` au lieu de ``>=`` passe à l'égalité seule : on exerce
    aussi au-dessus et en dessous, sans réécrire les instructions
    du candidat. Diagnostic : seule l'affectation d'entrée
    ``mesure = ...`` reçoit la valeur variante (entrée fournie,
    comme bench_provided), le reste est intact. DEF seuil : un
    appel supplémentaire au-dessus du seuil est ajouté après le
    programme, sur la fonction réellement définie par le
    candidat (le nom imposé reste mesuré séparément).
    """
    from shion_data.synthetic import verify_code
    if semantic["type"] == "threshold_input_variants":
        for value, expected in zip(semantic["values"],
                                   semantic["expected_outputs"]):
            variant, n = re.subn(
                r"^%s\s*=.*$" % re.escape(semantic["var"]),
                "%s = %d" % (semantic["var"], value), code,
                count=1, flags=re.M)
            check = verify_code(variant, expected)
            if not (check["parse"] and check["run"]
                    and check["vm_agree"]
                    and check["output_match"]):
                return False
        return True
    if semantic["type"] == "def_threshold_above":
        match = re.search(r"^DEF\s+([A-Za-z_]\w*)\s*\(",
                          code, re.M)
        if not match:
            return False
        variant = (code.rstrip("\n") + "\nCALL %s(%d) -> "
                   "controle_semantique\n! controle_semantique\n"
                   % (match.group(1), semantic["call_arg"]))
        expected = list(record["expected_output"]) + [
            semantic["expected_extra"]]
        check = verify_code(variant, expected)
        return bool(check["parse"] and check["run"]
                    and check["vm_agree"]
                    and check["output_match"])
    raise ValueError("semantic_check inconnu: %r" % (semantic,))


def score(record, text):
    from shion_data.dev_evaluator import extract_code
    from shion_data.dev_panel import protected_state_preserved
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import ast_constructs
    code = extract_code(text)
    check = verify_code(code, record["expected_output"])
    constructs = ast_constructs(code)
    protected_applicable = bool(record.get("protected_vars"))
    protected = (protected_state_preserved(
        code, record.get("protected_vars", []))
        if protected_applicable else None)
    semantic = record.get("semantic_check")
    semantic_ok = None
    if semantic:
        semantic_ok = _semantic_check(record, code, semantic)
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
              and check["output_match"]
              and protected is not False
              and semantic_ok is not False)
    return {"id": record["id"], "category": record["category"],
            "parse": bool(check["parse"]),
            "run": bool(check["run"]), "vm_faithful_dev": vm,
            "structural_compliance": bool(structural),
            "imposed_name_compliance": imposed,
            "protected_state_preserved": protected,
            "protected_applicable": protected_applicable,
            "pair_id": record.get("pair_id"),
            "semantic_check_passed": semantic_ok,
            "intersection": bool(vm and structural)}


def _core_aggregate(rows):
    keys = ("parse", "run", "vm_faithful_dev",
            "structural_compliance", "intersection")
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["imposed"] = sum(1 for r in rows
                         if r["imposed_name_compliance"])
    out["imposed_n"] = sum(
        1 for r in rows if r["imposed_name_compliance"] is not None)
    out["protected"] = sum(
        1 for r in rows if r["protected_state_preserved"])
    out["protected_n"] = sum(
        1 for r in rows if r.get("protected_applicable"))
    out["semantic"] = sum(
        1 for r in rows if r.get("semantic_check_passed"))
    out["semantic_n"] = sum(
        1 for r in rows
        if r.get("semantic_check_passed") is not None)
    out["n"] = len(rows)
    return out


def aggregate(rows):
    """Agrégats + appariés famille / paire nom-seul / protégé."""
    out = _core_aggregate(rows)
    categories = sorted({r["category"] for r in rows})
    out["by_category"] = {
        c: _core_aggregate([r for r in rows
                            if r["category"] == c])
        for c in categories}
    pairs = {}
    for r in rows:
        if r.get("pair_id"):
            pairs.setdefault(r["pair_id"], []).append(r)
    out["name_only_pairs"] = {
        pid: dict(_core_aggregate(members),
                  both_imposed=bool(
                      len(members) == 2 and all(
                          m["imposed_name_compliance"]
                          for m in members)))
        for pid, members in sorted(pairs.items())}
    out["pairs_both_imposed"] = sum(
        1 for v in out["name_only_pairs"].values()
        if v["both_imposed"])
    out["pairs_n"] = len(pairs)
    return out


def paired_aggregate(before_rows, after_rows):
    """Perdus/gagnés appariés par ID, total et par famille."""
    if [r["id"] for r in before_rows] != \
            [r["id"] for r in after_rows]:
        raise ValueError("agrégat apparié: IDs non appariés "
                         "(fail-closed)")
    keys = ("parse", "run", "vm_faithful_dev",
            "structural_compliance", "intersection",
            "imposed_name_compliance",
            "protected_state_preserved")
    def diff(pairs):
        out = {}
        for k in keys:
            applicable = [(b, a) for b, a in pairs
                          if b[k] is not None and a[k] is not None]
            out[k] = {
                "before": sum(1 for b, _ in applicable if b[k]),
                "after": sum(1 for _, a in applicable if a[k]),
                "lost": sum(1 for b, a in applicable
                            if b[k] and not a[k]),
                "gained": sum(1 for b, a in applicable
                              if a[k] and not b[k]),
                "n": len(applicable)}
        return out
    pairs = list(zip(before_rows, after_rows))
    return {"total": diff(pairs),
            "by_category": {
                c: diff([(b, a) for b, a in pairs
                         if b["category"] == c])
                for c in sorted({b["category"]
                                 for b in before_rows})}}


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
        raw = results["%s+brut" % label]["rows"]
        helped = results["%s+contrat" % label]["rows"]
        results["%s+contrat" % label]["paired_vs_raw"] = \
            paired_aggregate(raw, helped)
    return results


def real_backend(checkpoint):
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import DecodingSettings, engine_backend
    engine = ShionEngine(checkpoint, config_from_meta(
        load_meta(checkpoint)), max_resident_layers=8)
    backend = engine_backend(engine)
    cfg = DecodingSettings(
        temperature=SETTINGS["temperature"],
        top_p=SETTINGS["top_p"],
        repetition_penalty=SETTINGS["repetition_penalty"],
        frequency_penalty=SETTINGS["frequency_penalty"],
        no_repeat_ngram_size=SETTINGS["no_repeat_ngram_size"],
        max_new_tokens=SETTINGS["max_new_tokens"])
    transmitted = []
    def call(prompt):
        # Réglages réellement transmis, enregistrés par appel.
        transmitted.append({
            "decoding_settings": cfg.as_kwargs(),
            "seed": SETTINGS["seed"]})
        return backend(prompt, cfg, SETTINGS["seed"])
    call.transmitted = transmitted
    return call


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.contract_ablation_evaluator")
    parser.add_argument("--fake-backend", action="store_true",
                        help="prouve le chemin 4x48 sans modèle")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    records, anchor = load_panel()  # ancre validée avant génération
    identities = {}
    identities_verified = False
    if args.fake_backend:
        calls = []
        def fake(prompt):
            calls.append(prompt)
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        backends = {"v5": fake, "v11": fake}
    else:
        # Identités épinglées vérifiées avant tout chargement.
        identities = preflight_checkpoints()
        identities_verified = True
        backends = {label: real_backend(path)
                    for label, path in EXPECTED_CHECKPOINTS.items()}
    results = run_ablation(records, backends)
    transmitted = {}
    for label, backend in backends.items():
        calls = getattr(backend, "transmitted", [])
        unique = {json.dumps(c, sort_keys=True) for c in calls}
        if calls and len(unique) != 1:
            raise SystemExit("contract_ablation: réglages transmis "
                             "non uniformes pour %s" % label)
        transmitted[label] = {
            "calls": len(calls),
            "settings": json.loads(unique.pop()) if unique else None}
    report = {"manifest_sha256": anchor["manifest_sha256"],
              "settings": SETTINGS, "identities": identities,
              "identities_verified": identities_verified,
              "expected_identities": EXPECTED_IDENTITIES,
              "transmitted_settings": transmitted,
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
