"""Ablation décodage v7, avant tout réentraînement.

Question laissée ouverte par la v6 (PR #11) : la dégradation du run
éval (32→18) vient-elle du transfert long ou du décodage greedy
choisi sur validation synthétique, alors que la v5 mesurait à
T=0,2/top_p=0,9/rep=1 ? Ce module régénère les MÊMES 40 IDs
historiques depuis le checkpoint v6 sauvegardé, aux deux réglages,
brut et réparé séparés, scorés par le harnais ``b6be874``
(structural_compliance séparé), sorties sauvegardées par ID.
Aucun entraînement, éval jamais entraînée, aucune réponse privée
publiée : le JSON reste dans le dossier du run, hors dépôt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_CHECKPOINT_DIR = os.path.expanduser(
    "~/workspace/runs/track-b-v6-micro")
DEFAULT_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-v7")
DEFAULT_ANSWERS = os.path.expanduser(
    "~/workspace/repos/UVI-eval-v7-answers-private.jsonl")
BENCH_STRUCTURAL_COMMIT = "b6be8747998af4681fec7a3cdd0dfc73c5a62ed6"

# Réglages comparés : greedy v6 contre le réglage v5.
ABLATION_SETTINGS = {
    "greedy": {"temperature": 0.0, "top_p": 1.0,
               "repetition_penalty": 1.0, "frequency_penalty": 0.0,
               "no_repeat_ngram_size": 0, "max_new_tokens": 160},
    "t02": {"temperature": 0.2, "top_p": 0.9,
            "repetition_penalty": 1.0, "frequency_penalty": 0.0,
            "no_repeat_ngram_size": 0, "max_new_tokens": 160},
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shion_data.v7_ablation",
        description="Ablation décodage sur checkpoint v6 : mêmes "
                    "40 IDs, greedy vs T=0,2/top_p=0,9/rep=1.")
    parser.add_argument("--checkpoint-dir",
                        default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR)
    parser.add_argument("--eval-tasks", default=None)
    parser.add_argument("--eval-answers", default=DEFAULT_ANSWERS)
    parser.add_argument("--out", default=None,
                        help="défaut : <checkpoint-dir>/"
                             "v7_decoding_ablation.json")
    args = parser.parse_args(argv)
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir)
    harness_dir = os.path.expanduser(args.harness_dir)
    eval_tasks = args.eval_tasks or os.path.join(
        harness_dir, "eval_v7", "tasks_public.jsonl")
    out_path = os.path.expanduser(args.out) if args.out else os.path.join(
        checkpoint_dir, "v7_decoding_ablation.json")

    # Les 40 IDs historiques = ceux du rapport v6 sauvegardé.
    with open(os.path.join(checkpoint_dir, "v6_report.json"),
              encoding="utf-8") as handle:
        v6_report = json.load(handle)
    ids = [d["id"] for d in v6_report["eval"]["details"]]

    sys.path.insert(0, harness_dir)
    sys.path.insert(0, REPO_ROOT)
    from eval_v7.harness import read_jsonl, score_response
    from shion_data.eval_guardrails import (
        assert_harness_matches_declared, load_pinned_eval_filter)
    harness_identity = assert_harness_matches_declared(
        harness_dir, BENCH_STRUCTURAL_COMMIT)
    load_pinned_eval_filter(eval_tasks)
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import (DecodingSettings, engine_backend,
                                     repair_generate)
    from shion_data.v6_rescore import aggregate

    tasks = {t["id"]: t for t in read_jsonl(eval_tasks)}
    answers = {a["id"]: a for a in read_jsonl(
        os.path.expanduser(args.eval_answers))}
    engine = ShionEngine(checkpoint_dir, config_from_meta(
        load_meta(checkpoint_dir)), max_resident_layers=8)
    backend = engine_backend(engine)

    out = {
        "protocol": "decoding ablation before retraining: same 40 "
                    "historical IDs, saved v6 checkpoint, raw/repair "
                    "separate, structural via bench b6be874, "
                    "aggregate discrepancies, outputs by ID",
        "bench_structural_commit": BENCH_STRUCTURAL_COMMIT,
        "harness_provenance": harness_identity,
        "checkpoint_dir": checkpoint_dir,
        "ids": ids,
        "settings": {},
    }
    for label, kwargs in ABLATION_SETTINGS.items():
        settings = DecodingSettings(**kwargs)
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
            print("ABLATION %s %s brut parse=%s run=%s "
                  "vm_faithful=%s structural=%s" % (
                      label, task_id, raw.get("parse"),
                      raw.get("run"), raw.get("vm_faithful"),
                      raw.get("structural_compliance")), flush=True)
        out["settings"][label] = {
            "settings": kwargs,
            "repair_attempts": sum(d["repair_attempted"]
                                   for d in per_id),
            "raw": aggregate(raw_results),
            "system_repair": aggregate(system_results),
            "details": per_id,
        }
        print("ABLATION %s BRUT:" % label,
              json.dumps(out["settings"][label]["raw"],
                         ensure_ascii=False), flush=True)
        print("ABLATION %s SYSTÈME:" % label,
              json.dumps(out["settings"][label]["system_repair"],
                         ensure_ascii=False), flush=True)

    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Ablation:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
