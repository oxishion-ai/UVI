"""Ablation v5 au décodage greedy (demande Ylan, PR #11 validée).

La v5 (PR #10) a été mesurée à T=0,2/top_p=0,9/rep=1
(parse 36/40, run 32/40, ``vm_faithful`` 0/40, structural 5/19),
la v6 au greedy (corrigé ``1f7957a`` : parse 33/40, run 18/40,
``vm_faithful`` 0/40, structural 4/19). Pour séparer l'effet
décodage de l'effet transfert long, ce module régénère les MÊMES
40 IDs historiques depuis le checkpoint v5 sauvegardé, au greedy
exact de la v6, brut et réparé séparés, scorés par le harnais
corrigé ``1f7957a`` (preuve explicite de fin VM). Fidélité
(``vm_faithful``/``output_match``/``passed``), état (écarts
``state_*``) et structure (``structural_compliance``) sont
rapportés séparément, sorties sauvegardées par ID. Aucun
entraînement, éval jamais entraînée, aucune réponse privée
publiée : le JSON reste dans le dossier du run v5, hors dépôt.
CPU uniquement (décision Axel : pas de backend GPU).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_CHECKPOINT_DIR = os.path.expanduser(
    "~/workspace/runs/track-b-v5-micro")
DEFAULT_IDS_REPORT = os.path.expanduser(
    "~/workspace/runs/track-b-v6-micro/v6_report.json")
DEFAULT_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-corrected-1f7957a")
DEFAULT_ANSWERS = os.path.expanduser(
    "~/workspace/repos/UVI-eval-v7-answers-private.jsonl")
BENCH_CORRECTED_COMMIT = "1f7957ac0f754192850a862956f1d7aa5ec0bea0"

# Greedy exact de la mesure v6 / de l'ablation v7.
GREEDY_SETTINGS = {"temperature": 0.0, "top_p": 1.0,
                   "repetition_penalty": 1.0,
                   "frequency_penalty": 0.0,
                   "no_repeat_ngram_size": 0,
                   "max_new_tokens": 160}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shion_data.v7_v5_greedy",
        description="Checkpoint v5 au greedy v6 : mêmes 40 IDs "
                    "historiques, harnais corrigé 1f7957a, brut et "
                    "réparé séparés.")
    parser.add_argument("--checkpoint-dir",
                        default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--ids-report", default=DEFAULT_IDS_REPORT,
                        help="rapport portant les 40 IDs historiques "
                             "(défaut : v6_report.json)")
    parser.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR)
    parser.add_argument("--eval-tasks", default=None)
    parser.add_argument("--eval-answers", default=DEFAULT_ANSWERS)
    parser.add_argument("--out", default=None,
                        help="défaut : <checkpoint-dir>/"
                             "v7_v5_greedy_corrected.json")
    args = parser.parse_args(argv)
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir)
    harness_dir = os.path.expanduser(args.harness_dir)
    eval_tasks = args.eval_tasks or os.path.join(
        harness_dir, "eval_v7", "tasks_public.jsonl")
    out_path = os.path.expanduser(args.out) if args.out else os.path.join(
        checkpoint_dir, "v7_v5_greedy_corrected.json")

    with open(os.path.expanduser(args.ids_report),
              encoding="utf-8") as handle:
        ids = [d["id"] for d in json.load(handle)["eval"]["details"]]
    if len(ids) != 40 or len(set(ids)) != 40:
        raise SystemExit("IDs historiques inattendus : %d" % len(ids))

    sys.path.insert(0, harness_dir)
    sys.path.insert(0, REPO_ROOT)
    from eval_v7.harness import read_jsonl, score_response
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import (DecodingSettings, engine_backend,
                                     repair_generate)
    from shion_data.v7_rescore import aggregate

    tasks = {t["id"]: t for t in read_jsonl(eval_tasks)}
    answers = {a["id"]: a for a in read_jsonl(
        os.path.expanduser(args.eval_answers))}
    engine = ShionEngine(checkpoint_dir, config_from_meta(
        load_meta(checkpoint_dir)), max_resident_layers=8)
    backend = engine_backend(engine)
    settings = DecodingSettings(**GREEDY_SETTINGS)

    raw_results, system_results, per_id = [], [], []
    for task_id in ids:
        task = tasks[task_id]
        repair = repair_generate(
            backend, task["instruction"], settings=settings,
            seed=1234)
        raw = score_response(task, repair.raw_response,
                             answers.get(task_id))
        system = score_response(task, repair.system_response,
                                answers.get(task_id))
        raw_results.append(raw)
        system_results.append(system)
        per_id.append({
            "id": task_id, "category": task["category"],
            "repair_attempted": repair.repair_attempted,
            "raw": raw, "system": system,
            "raw_response": repair.raw_response,
            "system_response": repair.system_response})
        print("V5-GREEDY %s brut parse=%s run=%s vm_faithful=%s "
              "structural=%s" % (
                  task_id, raw.get("parse"), raw.get("run"),
                  raw.get("vm_faithful"),
                  raw.get("structural_compliance")), flush=True)

    out = {
        "protocol": "Ylan PR #11 follow-up: v5 checkpoint at v6 "
                    "greedy decoding, same 40 historical IDs, "
                    "raw/repair separate, corrected harness "
                    "1f7957a, fidelity/state/structure separate, "
                    "outputs by ID; compare v6-greedy corrected "
                    "33/18/0 structural 4/19 and v5-T0.2 historical "
                    "36/32/0 structural 5/19",
        "bench_corrected_commit": BENCH_CORRECTED_COMMIT,
        "harness_provenance": {
            "dir": harness_dir,
            "commit_claimed": BENCH_CORRECTED_COMMIT,
            "module_files_sha256": {
                name: _sha256(os.path.join(harness_dir, "eval_v7",
                                           name))
                for name in ("harness.py", "constrained.py")},
            "note": "provenance liée aux fichiers réellement "
                    "importés depuis harness_dir",
        },
        "checkpoint_dir": checkpoint_dir,
        "ids": ids,
        "settings": GREEDY_SETTINGS,
        "repair_attempts": sum(d["repair_attempted"]
                               for d in per_id),
        "raw": aggregate(raw_results),
        "system_repair": aggregate(system_results),
        "details": per_id,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("V5-GREEDY BRUT:", json.dumps(out["raw"],
                                         ensure_ascii=False))
    print("V5-GREEDY SYSTÈME:",
          json.dumps(out["system_repair"], ensure_ascii=False))
    print("Ablation v5 greedy:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
