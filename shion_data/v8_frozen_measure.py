"""Mesure figée v8 : 40 IDs historiques, harnais corrigé 1f7957a.

Ouverte seulement parce que le dev a progressé (protocole Ylan
PR #12). Décodage de référence v5 (T=0,2/top_p=0,9/rep=1), brut et
réparé séparés, fidélité/état/structure séparés, sorties par ID
hors dépôt. Aucun entraînement sur l'éval.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-corrected-1f7957a")
BENCH_CORRECTED_COMMIT = "1f7957ac0f754192850a862956f1d7aa5ec0bea0"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v8_frozen_measure")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--ids-report", default=os.path.expanduser(
        "~/workspace/runs/track-b-v6-micro/v6_report.json"))
    parser.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR)
    parser.add_argument("--eval-answers", default=os.path.expanduser(
        "~/workspace/repos/UVI-eval-v7-answers-private.jsonl"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="v8",
                        help="étiquette du lot (protocole/affichage)")
    parser.add_argument("--dev-gate-report", required=True,
                        help="rapport de porte dev préenregistrée "
                             "(manifeste + lignes appariées + "
                             "identités) ; sans porte passée "
                             "recalculée, le banc figé reste fermé "
                             "(Ylan 6424057408)")
    parser.add_argument("--expected-dev-manifest-sha256",
                        required=True,
                        help="empreinte du manifeste dev "
                             "enregistrée indépendamment avant "
                             "le run (ancre, Ylan 6424085705)")
    args = parser.parse_args(argv)
    # Porte câblée de bout en bout, avant tout accès au banc :
    # refus par défaut sans rapport valide et passé.
    sys.path.insert(0, REPO_ROOT)
    from shion_data.dev_gate import (EXPECTED_EFFECTIVE_SETTINGS,
                                     checkpoint_identity,
                                     load_gate_report,
                                     require_frozen_opening)
    try:
        gate = require_frozen_opening(
            load_gate_report(os.path.expanduser(
                args.dev_gate_report)),
            expected_manifest_sha256=(
                args.expected_dev_manifest_sha256),
            effective_settings=EXPECTED_EFFECTIVE_SETTINGS,
            candidate_checkpoint_identity=checkpoint_identity(
                os.path.expanduser(args.checkpoint_dir)))
    except (ValueError, OSError) as exc:
        raise SystemExit("Banc figé fermé : %s" % exc)
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir)
    harness_dir = os.path.expanduser(args.harness_dir)
    eval_tasks = os.path.join(harness_dir, "eval_v7",
                              "tasks_public.jsonl")
    with open(os.path.expanduser(args.ids_report),
              encoding="utf-8") as handle:
        ids = [d["id"] for d in json.load(handle)["eval"]["details"]]
    if len(ids) != 40 or len(set(ids)) != 40:
        raise SystemExit("IDs historiques inattendus : %d" % len(ids))
    # Revue Ylan 6422933565 : comparer aux IDs du sous-ensemble
    # public déterministe, pas seulement leur nombre.
    sys.path.insert(0, harness_dir)
    sys.path.insert(0, REPO_ROOT)
    from shion_data.v6_run import stratified_eval_subset
    from eval_v7.harness import read_jsonl as _read
    _tasks = _read(eval_tasks)
    _expected = [t["id"] for t in stratified_eval_subset(_tasks, 8)]
    if sorted(ids) != sorted(_expected):
        raise SystemExit(
            "IDs != sous-ensemble stratifié public déterministe")
    from eval_v7.harness import read_jsonl, score_response
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import (DecodingSettings, engine_backend,
                                     repair_generate)
    from shion_data.eval_guardrails import (
        assert_harness_matches_declared, load_pinned_eval_filter)
    from shion_data.v7_rescore import aggregate

    identity = assert_harness_matches_declared(
        harness_dir, BENCH_CORRECTED_COMMIT)
    load_pinned_eval_filter(eval_tasks)
    tasks = {t["id"]: t for t in read_jsonl(eval_tasks)}
    answers = {a["id"]: a for a in read_jsonl(
        os.path.expanduser(args.eval_answers))}
    engine = ShionEngine(checkpoint_dir, config_from_meta(
        load_meta(checkpoint_dir)), max_resident_layers=8)
    backend = engine_backend(engine)
    settings = DecodingSettings(temperature=0.2, top_p=0.9,
                                repetition_penalty=1.0)
    raw_results, system_results, per_id = [], [], []
    for task_id in ids:
        task = tasks[task_id]
        repair = repair_generate(backend, task["instruction"],
                                 settings=settings, seed=1234)
        raw = score_response(task, repair.raw_response,
                             answers.get(task_id))
        system = score_response(task, repair.system_response,
                                answers.get(task_id))
        raw_results.append(raw)
        system_results.append(system)
        per_id.append({"id": task_id, "category": task["category"],
                       "repair_attempted": repair.repair_attempted,
                       "raw": raw, "system": system,
                       "raw_response": repair.raw_response,
                       "system_response": repair.system_response})
        print("%s-FROZEN %s parse=%s run=%s vm_faithful=%s "
              "structural=%s"
              % (args.label.upper(), task_id, raw.get("parse"),
                 raw.get("run"), raw.get("vm_faithful"),
                 raw.get("structural_compliance")),
              flush=True)
    out = {"protocol": "%s dev progressed; frozen 40 historical "
                       % args.label +
                       "IDs, corrected harness 1f7957a, T=0.2 "
                       "reference decoding, raw/repair separate",
           "bench_corrected_commit": BENCH_CORRECTED_COMMIT,
           "dev_gate": gate,
           "harness_identity": identity,
           "checkpoint_dir": checkpoint_dir,
           "raw": aggregate(raw_results),
           "system": aggregate(system_results),
           "vm_and_structural": {
               "raw": sum(1 for r in raw_results
                          if r.get("vm_faithful")
                          and r.get("structural_compliance")),
               "system": sum(1 for r in system_results
                             if r.get("vm_faithful")
                             and r.get("structural_compliance"))},
           "per_id": per_id}
    with open(os.path.expanduser(args.out), "w",
              encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
    print(args.label, "frozen raw:", out["raw"], flush=True)
    print(args.label, "frozen system:", out["system"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
