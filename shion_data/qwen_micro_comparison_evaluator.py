"""Lanceur du comparatif Qwen/Micro : preuve à blanc 24+24.

Ylan 6426116848 : prouver le lanceur et ses contrôles de nom,
signature, structure et appel hors exemples, sans lancer ni
télécharger de modèle. ``--fake-backend`` est le seul mode
exécutable ici ; le mode réel refuse fail-closed tant que
l'amendement (artefact Qwen épinglé par SHA-256, version
llama.cpp, RAM disponible) n'est pas relu. Aucune génération
réelle, aucun entraînement, banc figé fermé.

Contrôles séparés, jamais fusionnés dans le rapport :
- nom imposé : fonction définie ET appelée sous le nom exact ;
- signature : ce même DEF, paramètres exacts et dans l'ordre,
  une seule définition ;
- structure : constructions AST imposées par la famille,
  mesurées séparément sur tout le programme ;
- structure scopée : les mêmes constructions, mais dans le
  corps de la fonction imposée elle-même (hors corps d'une
  fonction auxiliaire imbriquée) — une boucle dans une
  auxiliaire ne valide pas la fonction imposée (Ylan
  6426139000) ;
- appel hors exemples : un appel supplémentaire, avec des
  arguments absents des appels affichés, ajouté après le
  programme sur la fonction réellement définie (le nom imposé
  reste mesuré séparément, comme dans l'ablation contrat) ;
- fidélité VM dev : parse + exécution interpréteur/VM + trace
  nominale exacte + appel hors exemples conforme. Une sortie
  mémorisée sur les valeurs nominales ne passe donc pas.
Score conjoint (triple) resserré avant inférence : VM +
structure scopée à la fonction imposée + nom exact +
signature exacte, même cas. Un paramètre renommé ou une
boucle reléguée dans une auxiliaire ne le conserve donc pas ;
les métriques séparées restent rapportées telles quelles.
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
    HERE, "data", "qwen_micro_comparison_panel_manifest.json")
BACKENDS = ("micro_v5", "qwen2_5_coder_7b")
SETTINGS_KEYS = {
    "micro_v5": ("temperature", "top_p", "repetition_penalty",
                 "frequency_penalty", "no_repeat_ngram_size",
                 "max_new_tokens", "seed"),
    "qwen2_5_coder_7b": ("temperature", "top_p", "top_k",
                         "repeat_penalty", "max_new_tokens",
                         "seed", "context_tokens", "threads",
                         "per_case_timeout_seconds"),
}


def load_panel():
    """Régénère les 24 cas et refuse si l'ancre diffère."""
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.qwen_micro_comparison_panel import (
        generate_panel, manifest_sha256, panel_manifest)
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        anchor = json.load(handle)
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records = generate_panel(ph, oh)
    manifest = panel_manifest(records)
    if manifest != anchor["manifest"] or \
            manifest_sha256(manifest) != anchor["manifest_sha256"]:
        raise SystemExit("qwen_micro: ancre 24 != manifeste "
                         "régénéré (fail-closed, avant génération)")
    if len(records) != 24:
        raise SystemExit("qwen_micro: panel != 24 cas")
    return records, anchor


def backend_settings(label):
    from shion_data.qwen_micro_comparison_panel import PROTOCOL
    if label not in BACKENDS:
        raise ValueError("backend inconnu: %r" % (label,))
    return {k: PROTOCOL[label][k] for k in SETTINGS_KEYS[label]}


def format_prompt(label, record):
    """Micro : consigne seule. Qwen : SYSTEM_PROMPT + consigne.

    Le gabarit de chat réel de Qwen sera appliqué par le runtime
    épinglé dans l'amendement ; ici on prouve seulement que les
    deux backends reçoivent le contexte déclaré au protocole,
    sans scaffold ni few-shot.
    """
    from shion_data.synthetic import SYSTEM_PROMPT
    instruction = record["messages"][1]["content"]
    if label == "micro_v5":
        return instruction
    if label == "qwen2_5_coder_7b":
        return SYSTEM_PROMPT + "\n\n" + instruction
    raise ValueError("backend inconnu: %r" % (label,))


def imposed_signature(record):
    """Nom + paramètres imposés, extraits de la consigne."""
    match = re.search(
        r"DEF\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
        record["messages"][1]["content"])
    if not match:
        raise ValueError("signature imposée introuvable: %s"
                         % record["id"])
    params = [p.strip() for p in match.group(2).split(",")
              if p.strip()]
    return match.group(1), params


def _candidate_defs(code):
    """{nom: [listes de paramètres]} via le parseur réel."""
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return {}
    defs = {}

    def visit(children):
        for node in children or []:
            if isinstance(node, engine.DefNode):
                defs.setdefault(node.name, []).append(
                    list(node.params))
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub)

    visit(nodes)
    return defs


def _imposed_scoped_constructs(code, imposed, calls):
    """Constructions dans le corps de la fonction imposée.

    Le corps d'une fonction auxiliaire (imbriquée ou non) ne
    compte pas : seule la fonction imposée, définie exactement
    une fois, est parcourue, sans descendre dans un DEF
    imbriqué. ``function`` exige en plus un appel au nom imposé.
    """
    found = {"loop": False, "for_loop": False,
             "while_loop": False, "nested_loops": False,
             "condition": False, "condition_in_loop": False,
             "condition_in_function": False, "function": False}
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return found
    bodies = []

    def collect(children):
        for node in children or []:
            if isinstance(node, engine.DefNode):
                if node.name == imposed:
                    bodies.append(node.body)
                # Ne pas descendre : un DEF auxiliaire, même
                # imbriqué dans la fonction imposée, est hors
                # périmètre scopé.
                continue
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    collect(sub)

    collect(nodes)
    if len(bodies) != 1:
        return found

    def visit(children, loop_depth):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                found["unknown"] = True
                continue
            if isinstance(node, engine.DefNode):
                continue
            depth = loop_depth
            if isinstance(node, (engine.ForNode, engine.WhileNode)):
                found["loop"] = True
                found["for_loop" if isinstance(node, engine.ForNode)
                      else "while_loop"] = True
                if loop_depth:
                    found["nested_loops"] = True
                depth = loop_depth + 1
            elif isinstance(node, engine.IfNode):
                found["condition"] = True
                found["condition_in_function"] = True
                if loop_depth:
                    found["condition_in_loop"] = True
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, depth)

    visit(bodies[0], 0)
    if found.pop("unknown", False):
        return {k: False for k in found}
    found["function"] = imposed in calls
    return found


def _extra_call_check(record, code, defs, calls):
    """Appel hors exemples sur la fonction réellement définie."""
    from shion_data.synthetic import verify_code
    semantic = record["semantic_check"]
    if semantic["type"] != "extra_call":
        raise ValueError("semantic_check inconnu: %r" % (semantic,))
    imposed, _params = imposed_signature(record)
    if imposed in defs:
        name = imposed
    elif defs:
        name = sorted(defs)[0]
    else:
        return False
    if name not in calls:
        return False
    args = ", ".join(str(a) for a in semantic["args"])
    variant = (code.rstrip("\n")
               + "\nCALL %s(%s) -> controle_hors_exemples\n"
                 "! controle_hors_exemples\n" % (name, args))
    expected = list(record["expected_output"]) + [
        semantic["expected_extra"]]
    check = verify_code(variant, expected)
    return bool(check["parse"] and check["run"]
                and check["vm_agree"] and check["output_match"])


def score(record, text):
    from shion_data.dev_evaluator import extract_code
    from shion_data.qwen_micro_comparison_panel import REQUIRED
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import ast_constructs
    code = extract_code(text or "")
    if not code.strip():
        # Timeout/erreur backend : échec du cas, pas un programme
        # vide qui parserait.
        check = {"parse": False, "run": False, "vm_agree": False,
                 "output_match": False}
    else:
        check = verify_code(code, record["expected_output"])
    constructs = ast_constructs(code)
    defs = _candidate_defs(code) if check["parse"] else {}
    imposed, params = imposed_signature(record)
    imposed_ok = bool(imposed in defs
                      and imposed in constructs["function_calls"])
    signature_ok = bool(defs.get(imposed) == [params])
    structural = all(constructs.get(n)
                     for n in REQUIRED[record["category"]])
    scoped = _imposed_scoped_constructs(
        code, imposed, constructs["function_calls"]) \
        if check["parse"] else {}
    structural_scoped = all(scoped.get(n)
                            for n in REQUIRED[record["category"]])
    semantic_ok = _extra_call_check(
        record, code, defs, constructs["function_calls"]) \
        if check["parse"] else False
    vm = bool(check["parse"] and check["run"]
              and check["vm_agree"] and check["output_match"]
              and semantic_ok)
    return {"id": record["id"], "category": record["category"],
            "parse": bool(check["parse"]),
            "run": bool(check["run"]),
            "vm_faithful_dev": vm,
            "structural_compliance": bool(structural),
            "structural_scoped_imposed": bool(structural_scoped),
            "imposed_name_compliance": imposed_ok,
            "signature_compliance": signature_ok,
            "semantic_check_passed": bool(semantic_ok),
            "triple_intersection": bool(
                vm and structural_scoped and imposed_ok
                and signature_ok)}


_KEYS = ("parse", "run", "vm_faithful_dev",
         "structural_compliance", "structural_scoped_imposed",
         "imposed_name_compliance",
         "signature_compliance", "semantic_check_passed",
         "triple_intersection")


def _core(rows):
    out = {k: sum(1 for r in rows if r[k]) for k in _KEYS}
    out["n"] = len(rows)
    return out


def aggregate(rows):
    out = _core(rows)
    out["by_category"] = {
        c: _core([r for r in rows if r["category"] == c])
        for c in sorted({r["category"] for r in rows})}
    return out


def paired_aggregate(before_rows, after_rows):
    """Perdus/gagnés Micro -> Qwen, total et par famille."""
    if [r["id"] for r in before_rows] != \
            [r["id"] for r in after_rows]:
        raise ValueError("agrégat apparié: IDs non appariés "
                         "(fail-closed)")

    def diff(pairs):
        return {k: {
            "before": sum(1 for b, _ in pairs if b[k]),
            "after": sum(1 for _, a in pairs if a[k]),
            "lost": sum(1 for b, a in pairs if b[k] and not a[k]),
            "gained": sum(1 for b, a in pairs
                          if a[k] and not b[k]),
            "n": len(pairs)} for k in _KEYS}

    pairs = list(zip(before_rows, after_rows))
    return {"total": diff(pairs),
            "by_category": {
                c: diff([(b, a) for b, a in pairs
                         if b["category"] == c])
                for c in sorted({b["category"]
                                 for b in before_rows})}}


def run_comparison(records, backends):
    """24 générations par backend, même ordre, aucun réessai.

    ``backends`` : {label: callable(prompt, settings) -> text}.
    Une exception backend compte comme échec du cas, sans relance.
    """
    if set(backends) != set(BACKENDS):
        raise ValueError("backends attendus exactement: %s"
                         % (BACKENDS,))
    if len(records) != 24:
        raise ValueError("panel != 24 cas (fail-closed)")
    results = {}
    for label in BACKENDS:
        settings = backend_settings(label)
        rows, calls = [], 0
        for record in records:
            prompt = format_prompt(label, record)
            calls += 1
            try:
                text = backends[label](prompt, dict(settings))
            except Exception:
                text = ""
            rows.append(score(record, text))
        if calls != 24:
            raise SystemExit("qwen_micro: %s != 24 générations"
                             % label)
        results[label] = {"rows": rows,
                          "aggregate": aggregate(rows),
                          "generations": calls,
                          "settings": settings}
    results["paired_micro_to_qwen"] = paired_aggregate(
        results["micro_v5"]["rows"],
        results["qwen2_5_coder_7b"]["rows"])
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shion_data.qwen_micro_comparison_evaluator")
    parser.add_argument("--fake-backend", action="store_true",
                        help="prouve le chemin 24+24 sans modèle")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    records, anchor = load_panel()  # ancre avant toute génération
    if not args.fake_backend:
        raise SystemExit(
            "qwen_micro: mode réel refusé (fail-closed) — "
            "amendement non relu : artefact Qwen épinglé par "
            "SHA-256, version llama.cpp et RAM >= 6,0 Gio "
            "disponible à vérifier avant tout chargement ; "
            "aucun modèle lancé ni téléchargé ici")
    seen = {label: [] for label in BACKENDS}

    def make_fake(label):
        def fake(prompt, settings):
            seen[label].append((prompt, settings))
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        return fake

    results = run_comparison(
        records, {label: make_fake(label) for label in BACKENDS})
    for label in BACKENDS:
        prompts = [p for p, _ in seen[label]]
        settings = {json.dumps(s, sort_keys=True)
                    for _, s in seen[label]}
        if len(prompts) != 24 or len(settings) != 1:
            raise SystemExit("qwen_micro: chemin factice %s "
                             "non conforme 24+réglages uniformes"
                             % label)
    report = {"manifest_sha256": anchor["manifest_sha256"],
              "fake_backend": True,
              "generations_per_backend": 24,
              "total_generations": 48,
              "results": results,
              "produced_by":
                  "shion_data.qwen_micro_comparison_evaluator"}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    for label in BACKENDS:
        print(label, results[label]["aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
