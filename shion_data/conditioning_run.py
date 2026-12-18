"""Run Micro Track B « conditioning » : completion-only + données v3.

Protocole honnête :
  1. dataset synthétique v3 régénéré (déterministe, disjonction éval
     PR #3 par empreintes), split train/val GROUP-AWARE (les groupes
     contrastifs ne sont jamais séparés) ;
  2. entraînement completion-only (perte sur la réponse seule, prompt
     identique à l'inférence et masqué), transition de phase déclarée
     depuis le checkpoint PR #7 tous-jetons (resume_mode="phase",
     mêmes fusions BPE ; jamais une reprise exacte) ou départ de
     zéro ;
  3. sweep de décodage sur validation synthétique held-out UNIQUEMENT
     (jamais sur l'évaluation), réglage gagnant appliqué une fois ;
  4. évaluation PR #3 stratifiée 40 tâches : score BRUT du modèle et
     score SYSTÈME (une réparation après échec de parsing) rapportés
     séparément, jamais fusionnés. Terminologie Ylan (revue PR #3) :
     `vm_faithful` (VM sans trap, trace VM propre conforme, état VM
     conforme) est LE verdict de fidélité, rapporté séparément du
     parse-valide. Porte d'Axel : toutes les PR restent en brouillon
     jusqu'à validation Ylan ET premiers scores vm_faithful positifs.
Corpus historique jamais lu/entraîné ; éval jamais entraînée ni
utilisée pour choisir le décodage. Aucun checkpoint commité.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

SAMPLE_PROMPTS = [
    "Écris un programme UVI qui affiche les nombres pairs de 1 à 10.",
    "Écris un programme UVI qui compte de 1 à 5 dans `compteur`, "
    "puis affiche `compteur`.",
    "Écris un programme UVI avec une fonction `TriplerSignal` qui "
    "multiplie son argument par 3. Appelle-la avec 14, puis avec 9, "
    "en affichant chaque résultat.",
    "Voici l'état d'entrée, à conserver tel quel au début du "
    "programme :\n```uvi\n@UVI\n@SYNTAX INDENT\nscore = 41\n"
    "vies = 3\nnom = \"Nora\"\n```\nAjoute 6 à `score` uniquement, "
    "puis affiche exactement `nom=<nom> score=<score> vies=<vies>`. "
    "Réponds avec le programme complet en grammaire indentée v7 "
    "(en-tête `@UVI` / `@SYNTAX INDENT`, blocs indentés de quatre "
    "espaces) dans un bloc ```uvi.",
    "Écris un programme UVI qui affiche la somme des multiples de 3 "
    "strictement inférieurs à 30.",
]


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.conditioning_run")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seq-len", type=int, default=352)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-seed", type=int, default=20261221)
    parser.add_argument("--dataset-count", type=int, default=24000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-batches", type=int, default=128,
                        help="enregistrements val par mesure de perte")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--merges", required=True,
                        help="fusions BPE (celles de PR #7 si reprise)")
    parser.add_argument("--resume", default="",
                        help="training_state.npz PR #7 (optionnel)")
    parser.add_argument("--resume-mode", default="phase",
                        choices=("exact", "extend", "phase"),
                        help="défaut phase : transition déclarée "
                             "tous-jetons -> completion-only")
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-tasks", default="")
    parser.add_argument("--eval-answers", default="")
    parser.add_argument("--eval-harness-dir", default="")
    parser.add_argument("--eval-per-category", type=int, default=8)
    parser.add_argument("--sweep-examples", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, REPO_ROOT)
    os.makedirs(args.out, exist_ok=True)

    import numpy as np
    from dataclasses import replace

    from shion.bpe import ByteBPE
    from shion.config import MICRO, config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion.train import train
    from shion_data import synthetic_v3
    from shion_data.decoding import (DecodingSettings, default_grid,
                                     engine_backend, repair_generate,
                                     sweep_decoding)
    from shion_data.synthetic import load_eval_digests, overlap_counts

    report = {"config": vars(args), "phases": {}}
    t_all = time.time()

    # 1. Données v3 + split group-aware.
    t0 = time.time()
    # Disjonction obligatoire contre le jeu figé PR #3 épinglé :
    # empreintes publiques commitées par défaut, jamais de génération
    # non filtrée (revue Ylan PR #8).
    from shion_data.synthetic import assert_pinned_eval_source
    eval_source = args.eval_tasks or os.path.join(
        HERE, "data", "eval_digests.json")
    assert_pinned_eval_source(eval_source)
    prompt_hashes, output_hashes, n_eval = load_eval_digests(eval_source)
    quotas = synthetic_v3.scaled_quotas(args.dataset_count)
    records, stats = synthetic_v3.generate_dataset(
        seed=args.dataset_seed, quotas=quotas,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    overlap = overlap_counts(records, prompt_hashes, output_hashes)
    dataset_path = os.path.join(args.out, "train_v7_v3.jsonl")
    synthetic_v3.write_jsonl(records, __import__("pathlib").Path(dataset_path))
    train_records, val_records = synthetic_v3.group_aware_split(
        records, val_fraction=args.val_fraction, seed=args.seed)
    train_path = os.path.join(args.out, "train_split.jsonl")
    val_path = os.path.join(args.out, "val_split.jsonl")
    _write_jsonl(train_records, train_path)
    _write_jsonl(val_records, val_path)
    manifest = synthetic_v3.build_manifest(
        stats, args.dataset_seed, _sha256_file(dataset_path),
        {"eval_tasks": n_eval, "prompt_overlap": overlap["prompt_overlap"],
         "output_overlap": overlap["expected_output_overlap"]},
        extra={"train_records": len(train_records),
               "val_records": len(val_records),
               "split": "group-aware (contrast groups intact)"})
    with open(os.path.join(args.out, "train_v7_v3_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    report["phases"]["dataset"] = {
        "records": len(records), "train_records": len(train_records),
        "val_records": len(val_records), "stats": stats,
        "eval_overlap": overlap, "file_sha256": _sha256_file(dataset_path),
        "seconds": round(time.time() - t0, 2)}
    print("Dataset v3: %d (train %d / val %d), overlap éval %s, %.1fs"
          % (len(records), len(train_records), len(val_records), overlap,
             time.time() - t0), flush=True)

    bpe = ByteBPE.load(args.merges)
    report["phases"]["bpe"] = {"vocab_size": bpe.vocab_size,
                               "merges_sha256": bpe.merges_sha256(),
                               "source": args.merges}
    print("BPE: vocab %d sha %s" % (bpe.vocab_size, bpe.merges_sha256()),
          flush=True)

    # 2. Entraînement completion-only.
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    if not args.skip_train:
        t0 = time.time()
        history = []
        summary = train(
            cfg, None, args.out, steps=args.steps, seq_len=args.seq_len,
            grad_accum_steps=args.grad_accum, batch_size=args.batch_size,
            lr=args.lr, seed=args.seed, log_every=args.log_every,
            save_every=args.save_every or None,
            warmup_steps=args.warmup_steps, min_lr_ratio=0.1,
            max_grad_norm=1.0, val_fraction=0.0,
            val_batches=args.val_batches,
            resume_from=args.resume or None,
            resume_mode=args.resume_mode,
            tokenizer_kind="bpe", merges_path=args.merges,
            dataset_jsonl=train_path, val_dataset_jsonl=val_path,
            completion_only=True, completion_length_bucket=True,
            history=history)
        seconds = time.time() - t0
        report["phases"]["train"] = {
            "summary": summary, "history": history,
            "tokens_seen_positions": summary.get("jetons_vus"),
            "records_seen": args.steps * args.batch_size,
            "optimizer_steps": -(-args.steps // args.grad_accum),
            "resume_from": args.resume or None,
            "seconds": round(seconds, 2),
            "positions_per_second": round(
                summary.get("jetons_vus", 0) / seconds, 1)}
        print("Train: %.1fs, résumé %s" % (seconds, summary), flush=True)

    meta = load_meta(args.out)
    eff_cfg = config_from_meta(meta)
    report["phases"].setdefault("train", {})["params"] = eff_cfg.param_count()
    report["phases"]["train"]["meta"] = meta
    engine = ShionEngine(args.out, eff_cfg, max_resident_layers=8)
    backend = engine_backend(engine)

    # 3. Sweep décodage sur validation synthétique held-out uniquement.
    # Échantillon stratifié par catégorie v3, jamais entraîné.
    by_cat = {}
    for record in val_records:
        by_cat.setdefault(record["category"], []).append(record)
    sweep_examples = []
    per_cat = max(1, args.sweep_examples // max(1, len(by_cat)))
    for category in sorted(by_cat):
        sweep_examples.extend(by_cat[category][:per_cat])
    sweep_examples = sweep_examples[:args.sweep_examples]
    grid = default_grid(max_new_tokens=args.max_new_tokens)
    t0 = time.time()
    sweep = sweep_decoding(backend, sweep_examples, grid)
    chosen = sweep.best.settings
    report["phases"]["decoding_sweep"] = {
        "examples": len(sweep_examples),
        "dataset_kind": "synthetic_validation",
        "seconds": round(time.time() - t0, 2),
        "results": [{
            "settings": vars(r.settings), "label": r.settings.label(),
            "faithful": r.faithful_count, "parse": r.parse_count,
            "nonempty": r.nonempty_count, "n": r.n,
            "mean_repetition": r.mean_repetition,
            "mean_chars": r.mean_chars} for r in sweep.results],
        "chosen": vars(chosen), "chosen_label": chosen.label()}
    print("Sweep décodage (val synthétique, n=%d): choisi %s"
          % (len(sweep_examples), chosen.label()), flush=True)
    for r in sweep.results:
        print("  %-42s fidèles %d/%d parse %d/%d rép %.3f"
              % (r.settings.label(), r.faithful_count, r.n,
                 r.parse_count, r.n, r.mean_repetition), flush=True)

    # Échantillons verbatim au réglage choisi.
    samples = []
    for prompt in SAMPLE_PROMPTS:
        t0 = time.time()
        text = backend(prompt, chosen, 1234)
        samples.append({"prompt": prompt, "response": text,
                        "seconds": round(time.time() - t0, 2)})
        print("SAMPLE prompt=%r\n---\n%s\n---" % (prompt, text), flush=True)
    report["samples"] = samples

    # 4. Évaluation PR #3 : brut vs système (réparation), séparés.
    if args.eval_tasks and args.eval_harness_dir:
        sys.path.insert(0, os.path.expanduser(args.eval_harness_dir))
        from eval_v7.harness import read_jsonl, score_response

        tasks = read_jsonl(os.path.expanduser(args.eval_tasks))
        by_category = {}
        for task in tasks:
            by_category.setdefault(task["category"], []).append(task)
        subset = []
        for category in sorted(by_category):
            group = by_category[category]
            k = min(args.eval_per_category, len(group))
            idx = [round(i * (len(group) - 1) / max(1, k - 1))
                   if k > 1 else 0 for i in range(k)]
            subset.extend(group[i] for i in sorted(set(idx)))
        answers = {}
        if args.eval_answers and os.path.isfile(
                os.path.expanduser(args.eval_answers)):
            answers = {a["id"]: a for a in read_jsonl(
                os.path.expanduser(args.eval_answers))}

        def summarize(results):
            cats = {}
            for task, result in results:
                entry = cats.setdefault(
                    task["category"],
                    {"n": 0, "passed": 0, "vm_faithful": 0, "parse": 0,
                     "run": 0, "output_match": 0,
                     "fully_verified": 0})
                entry["n"] += 1
                entry["passed"] += bool(result.get("passed"))
                entry["vm_faithful"] += bool(result.get("vm_faithful"))
                entry["fully_verified"] += bool(
                    result.get("fully_verified"))
                entry["parse"] += bool(result.get("parse"))
                entry["run"] += bool(result.get("run"))
                entry["output_match"] += bool(result.get("output_match"))
            return {
                "n": len(results),
                "passed": sum(bool(r.get("passed")) for _t, r in results),
                "vm_faithful": sum(bool(r.get("vm_faithful"))
                                   for _t, r in results),
                "fully_verified": sum(bool(r.get("fully_verified"))
                                      for _t, r in results),
                "parse_valid": sum(bool(r.get("parse")) for _t, r in results),
                "by_category": cats}

        raw_results, system_results, details = [], [], []
        t0 = time.time()
        for task in subset:
            repair = repair_generate(
                backend, task["instruction"], settings=chosen, seed=1234)
            raw = score_response(task, repair.raw_response,
                                 answers.get(task["id"]))
            system = score_response(task, repair.system_response,
                                    answers.get(task["id"]))
            raw_results.append((task, raw))
            system_results.append((task, system))
            details.append({
                "id": task["id"], "category": task["category"],
                "repair_attempted": repair.repair_attempted,
                "diagnostic": repair.diagnostic,
                "raw": {k: raw.get(k) for k in
                        ("passed", "vm_faithful", "fully_verified",
                         "parse", "run", "output_match")},
                "system": {k: system.get(k) for k in
                           ("passed", "vm_faithful", "fully_verified",
                            "parse", "run", "output_match")},
                "raw_response": repair.raw_response,
                "system_response": repair.system_response})
            print("EVAL %s %s brut vm_faithful=%s parse=%s | système "
                  "vm_faithful=%s parse=%s réparation=%s"
                  % (task["id"], task["category"], raw.get("vm_faithful"),
                     raw.get("parse"), system.get("vm_faithful"),
                     system.get("parse"), repair.repair_attempted),
                  flush=True)
        report["eval"] = {
            "subset_n": len(subset),
            "per_category": args.eval_per_category,
            "settings": vars(chosen), "settings_label": chosen.label(),
            "seconds": round(time.time() - t0, 2),
            "raw": summarize(raw_results),
            "system_repair": summarize(system_results),
            "repair_attempts": sum(d["repair_attempted"] for d in details),
            "details": details}
        print("ÉVAL brut: %s" % report["eval"]["raw"], flush=True)
        print("ÉVAL système: %s" % report["eval"]["system_repair"],
              flush=True)

    report["total_seconds"] = round(time.time() - t_all, 2)
    report_path = os.path.join(args.out, "conditioning_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print("Rapport: %s (total %.1fs)" % (report_path, time.time() - t_all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
