"""Rescorage v6 selon le protocole Ylan (issue #1, 7853782208).

Référence : les 40 IDs historiques du rescorage v5 (banc PR #3
``b6be874``, indicateur structurel). Ce module :

1. rescore les sorties v6 sauvegardées par ID (``eval.details`` du
   rapport du run, ``raw_response`` / ``system_response``) avec le
   harnais ``b6be874`` — brut et réparé toujours séparés, aucun
   réentraînement, aucune régénération des 40 ;
2. rapporte ``structural_compliance`` (séparé, ne conditionne ni
   ``vm_faithful`` ni ``passed``) par catégorie et au total ;
3. si ``vm_faithful`` reste 0, fournit le décompte agrégé des
   écarts : sortie (exécution OK mais trace non conforme, variantes
   incluses), état (état final/conservation non conforme sur les
   tâches d'état vérifiées), construction (construction imposée
   absente) ;
4. en option (``--coverage 6``), génère six cas de couverture
   supplémentaires hors des 40 IDs (première tâche de chaque
   catégorie non retenue, + une composée), présentés à part,
   sorties sauvegardées par ID.

Aucune réponse privée ni poids publiés : le JSON de sortie reste
dans le dossier du run, hors dépôt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_RUN_DIR = os.path.expanduser("~/workspace/runs/track-b-v6-micro")
DEFAULT_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-v7")
DEFAULT_ANSWERS = os.path.expanduser(
    "~/workspace/repos/UVI-eval-v7-answers-private.jsonl")
BENCH_STRUCTURAL_COMMIT = "b6be8747998af4681fec7a3cdd0dfc73c5a62ed6"


def aggregate(results: Sequence[dict]) -> dict:
    """Totaux + structural + écarts agrégés pour une liste de scores."""
    by_category: Dict[str, dict] = {}
    totals = {"n": len(results), "parse": 0, "run": 0,
              "output_match": 0, "vm_faithful": 0, "passed": 0,
              "structural_required": 0, "structural_compliant": 0}
    discrepancies = {
        "output_mismatch_run_ok": 0,
        "variant_output_mismatch": 0,
        "state_mismatch": 0,
        "state_checked": 0,
        "construct_missing": 0,
        "parse_fail": 0,
        "run_fail_after_parse": 0,
    }
    for r in results:
        cat = by_category.setdefault(str(r["category"]), {
            "n": 0, "parse": 0, "run": 0, "vm_faithful": 0,
            "structural_required": 0, "structural_compliant": 0})
        cat["n"] += 1
        for key in ("parse", "run", "output_match", "vm_faithful",
                    "passed"):
            hit = 1 if r.get(key) else 0
            totals[key] += hit
            if key in cat:
                cat[key] += hit
        if r.get("structural_compliance") is not None:
            totals["structural_required"] += 1
            cat["structural_required"] += 1
            if r["structural_compliance"]:
                totals["structural_compliant"] += 1
                cat["structural_compliant"] += 1
            else:
                discrepancies["construct_missing"] += 1
        if not r.get("parse"):
            discrepancies["parse_fail"] += 1
        elif not r.get("run"):
            discrepancies["run_fail_after_parse"] += 1
        elif not r.get("output_match"):
            discrepancies["output_mismatch_run_ok"] += 1
        if r.get("variant_output_match") is False:
            discrepancies["variant_output_mismatch"] += 1
        state_checked = bool(r.get("final_state_checked")) or \
            r.get("state_preserved") is not None
        if state_checked:
            discrepancies["state_checked"] += 1
            if r.get("final_state_match") is False or \
                    r.get("state_preserved") is False or \
                    r.get("vm_state_preserved") is False:
                discrepancies["state_mismatch"] += 1
    return {"totals": totals, "by_category": by_category,
            "discrepancies": discrepancies}


def coverage_tasks(tasks: Sequence[dict], used_ids: set,
                   count: int = 6) -> List[dict]:
    """Cas de couverture hors des IDs historiques, déterministes :
    première tâche non retenue de chaque catégorie (ordre alphabétique),
    puis suivantes dans le même ordre jusqu'à ``count``."""
    by_category: Dict[str, List[dict]] = {}
    for task in tasks:
        if task["id"] not in used_ids:
            by_category.setdefault(str(task["category"]),
                                   []).append(task)
    selected: List[dict] = []
    depth = 0
    while len(selected) < count:
        progressed = False
        for category in sorted(by_category):
            pool = by_category[category]
            if depth < len(pool) and len(selected) < count:
                selected.append(pool[depth])
                progressed = True
        if not progressed:
            break
        depth += 1
    return selected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shion_data.v6_rescore",
        description="Rescorage v6 protocole Ylan : 40 IDs "
                    "historiques, structural b6be874, écarts "
                    "agrégés, couverture à part.")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR,
                        help="checkout du harnais b6be874 "
                             "(structural_compliance)")
    parser.add_argument("--eval-tasks", default=None,
                        help="tasks_public.jsonl (défaut : celui du "
                             "harnais structural, mêmes tâches figées)")
    parser.add_argument("--eval-answers", default=DEFAULT_ANSWERS)
    parser.add_argument("--coverage", type=int, default=0,
                        help="cas de couverture supplémentaires "
                             "générés et présentés à part (0 = aucun)")
    args = parser.parse_args(argv)
    run_dir = os.path.expanduser(args.run_dir)
    harness_dir = os.path.expanduser(args.harness_dir)
    eval_tasks = args.eval_tasks or os.path.join(
        harness_dir, "eval_v7", "tasks_public.jsonl")

    with open(os.path.join(run_dir, "v6_report.json"),
              encoding="utf-8") as handle:
        report = json.load(handle)
    details = report["eval"]["details"]
    # Ordre sys.path (revue Ylan PR #11, 6420248833) : REPO_ROOT
    # d'abord, checkout demandé ensuite en tête, pour que le harnais
    # demandé prime sur un éventuel eval_v7 du dépôt courant — et
    # non l'inverse. Le contrôle fail-closed juste après import
    # attrape en outre tout module eval_v7 déjà en cache venu
    # d'ailleurs : refus explicite, aucun rapport produit.
    sys.path.insert(0, REPO_ROOT)
    from shion_data.v6_run import assert_harness_matches_declared
    sys.path.insert(0, harness_dir)
    from eval_v7.harness import read_jsonl, score_response
    verified_harness_identity = assert_harness_matches_declared(
        harness_dir)

    tasks = {t["id"]: t for t in read_jsonl(eval_tasks)}
    answers = {a["id"]: a for a in read_jsonl(
        os.path.expanduser(args.eval_answers))}

    raw_results, system_results, per_id = [], [], []
    for detail in details:
        task = tasks[detail["id"]]
        raw = score_response(task, detail["raw_response"],
                             answers.get(task["id"]))
        system = score_response(task, detail["system_response"],
                                answers.get(task["id"]))
        raw_results.append(raw)
        system_results.append(system)
        per_id.append({
            "id": detail["id"], "category": detail["category"],
            "raw": raw, "system": system,
            "raw_response": detail["raw_response"],
            "system_response": detail["system_response"]})

    out = {
        "protocol": "Ylan issue #1 7853782208: same 40 historical "
                    "IDs first, raw/repair separate, structural via "
                    "bench b6be874, aggregate discrepancies if "
                    "vm_faithful still 0, coverage apart",
        # Libellé historique du protocole, PAS une preuve du code
        # importé (revue Ylan PR #11) : la preuve est
        # harness_identity, vérifiée fail-closed juste après import.
        "bench_structural_commit_historical_label":
            BENCH_STRUCTURAL_COMMIT,
        "bench_structural_commit_note":
            "historical protocol label only; not evidence of the "
            "imported code — see harness_identity",
        "harness_identity": verified_harness_identity,
        "ids": [d["id"] for d in details],
        "raw": aggregate(raw_results),
        "system_repair": aggregate(system_results),
        "details": per_id,
    }

    if args.coverage:
        from shion.config import config_from_meta
        from shion.engine import ShionEngine
        from shion.memory import load_meta
        from shion_data.decoding import (DecodingSettings,
                                        engine_backend,
                                        repair_generate)
        settings = DecodingSettings(
            **report["eval"]["settings"])
        engine = ShionEngine(run_dir, config_from_meta(
            load_meta(run_dir)), max_resident_layers=8)
        backend = engine_backend(engine)
        used = {d["id"] for d in details}
        extra = coverage_tasks(list(tasks.values()), used,
                               args.coverage)
        cov_raw, cov_system, cov_details = [], [], []
        for task in extra:
            repair = repair_generate(backend, task["instruction"],
                                     settings=settings, seed=1234)
            raw = score_response(task, repair.raw_response,
                                 answers.get(task["id"]))
            system = score_response(task, repair.system_response,
                                    answers.get(task["id"]))
            cov_raw.append(raw)
            cov_system.append(system)
            cov_details.append({
                "id": task["id"], "category": task["category"],
                "repair_attempted": repair.repair_attempted,
                "raw": raw, "system": system,
                "raw_response": repair.raw_response,
                "system_response": repair.system_response})
            print("COUVERTURE %s %s brut vm_faithful=%s parse=%s "
                  "run=%s structural=%s" % (
                      task["id"], task["category"],
                      raw.get("vm_faithful"), raw.get("parse"),
                      raw.get("run"),
                      raw.get("structural_compliance")), flush=True)
        out["coverage_apart"] = {
            "ids": [t["id"] for t in extra],
            "settings": vars(settings),
            "raw": aggregate(cov_raw),
            "system_repair": aggregate(cov_system),
            "details": cov_details,
            "note": "six coverage cases presented apart from the "
                    "40 historical IDs, not merged into the score",
        }

    out_path = os.path.join(run_dir, "v6_rescore.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("BRUT 40:", json.dumps(out["raw"], ensure_ascii=False))
    print("SYSTÈME 40:", json.dumps(out["system_repair"],
                                     ensure_ascii=False))
    if args.coverage:
        print("COUVERTURE (à part):",
              json.dumps(out["coverage_apart"]["raw"],
                         ensure_ascii=False))
    print("Rescore:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
