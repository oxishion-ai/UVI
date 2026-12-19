"""Rescorage v7 selon le protocole Ylan (issue #1, 7853782208).

Référence : les 40 IDs historiques du rescorage v5. Ce module :

1. rescore les sorties v7 sauvegardées par ID (``eval.details`` du
   rapport du run, ``raw_response`` / ``system_response``) avec le
   harnais corrigé ``1f7957a`` (preuve explicite de fin VM, faux positif 0148 fermé) — brut et réparé toujours séparés, aucun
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
import hashlib
import json
import os
import sys
from typing import Dict, List, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_RUN_DIR = os.path.expanduser("~/workspace/runs/track-b-v7-micro")
DEFAULT_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-corrected-1f7957a")
DEFAULT_ANSWERS = os.path.expanduser(
    "~/workspace/repos/UVI-eval-v7-answers-private.jsonl")
BENCH_STRUCTURAL_COMMIT = "1f7957ac0f754192850a862956f1d7aa5ec0bea0"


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
        prog="shion_data.v7_rescore",
        description="Rescorage v7 protocole Ylan : 40 IDs "
                    "historiques, harnais corrigé 1f7957a, écarts "
                    "agrégés, couverture à part.")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR,
                        help="checkout du harnais corrigé 1f7957a "
                             "(structural_compliance + preuve VM)")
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

    with open(os.path.join(run_dir, "v7_report.json"),
              encoding="utf-8") as handle:
        report = json.load(handle)
    details = report["eval"]["details"]
    sys.path.insert(0, harness_dir)
    sys.path.insert(0, REPO_ROOT)
    from eval_v7.harness import read_jsonl, score_response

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

    def _sha(path):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    out = {
        "harness_provenance": {
            "dir": harness_dir,
            "commit_claimed": BENCH_STRUCTURAL_COMMIT,
            "module_files_sha256": {
                name: _sha(os.path.join(harness_dir, "eval_v7", name))
                for name in ("harness.py", "constrained.py")},
            "note": "provenance liée aux fichiers réellement "
                    "importés depuis harness_dir, pas seulement "
                    "au commit revendiqué",
        },
        "protocol": "Ylan issue #1 7853782208: same 40 historical "
                    "IDs first, raw/repair separate, structural via "
                    "corrected bench 1f7957a, aggregate discrepancies "
                    "if vm_faithful still 0, coverage apart",
        "bench_structural_commit": BENCH_STRUCTURAL_COMMIT,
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

    out_path = os.path.join(run_dir, "v7_rescore.json")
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
