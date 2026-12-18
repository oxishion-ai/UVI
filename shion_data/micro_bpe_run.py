"""Run Micro RoPE+BPE sur données synthétiques uniquement (Track B).

Mesure honnête, bornée CPU, du câblage BPE de bout en bout :
  1. régénération déterministe du dataset synthétique v7 v2 (graine 20261220, 16 000 exemples,
     disjonction éval PR #3 par empreintes si le fichier public est là) ;
  2. partage train/val disjoint par enregistrement (--val-fraction) ;
  3. fusions BPE apprises sur les enregistrements d'ENTRAÎNEMENT
     synthétiques uniquement — le corpus historique
     shion/corpus/*.txt (provenance inconnue) n'est ni entraîné ni même
     lu, et le jeu d'évaluation PR #3 n'est jamais entraîné ;
  4. entraînement Micro (RoPE, vocab BPE) via shion.train.train ;
  5. échantillons de génération verbatim + score du harnais
     d'évaluation PR #3 sur un sous-ensemble stratifié (si fourni).

Le rapport JSON complet est écrit dans le dossier de sortie ; les
chiffres publiés dans MICRO_BPE_RUN.md en sont recopiés tels quels.
Aucun checkpoint n'est commité dans le dépôt.

Usage :
  python -m shion_data.micro_bpe_run --steps 120 --seq-len 96 \
      --eval-tasks ../UVI-eval-v7/eval_v7/tasks_public.jsonl \
      --eval-answers ../UVI-eval-v7-answers-private.jsonl \
      --eval-harness-dir ../UVI-eval-v7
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
    "Explique ce programme UVI v7 :\n```uvi\n@UVI\n@SYNTAX INDENT\n"
    "x = 3\n! x * 2\n```",
    # Consignes inédites (jamais dans le synthétique ni l'éval PR #3).
    "Écris un programme UVI qui affiche la somme des multiples de 3 "
    "strictement inférieurs à 30.",
    "Écris un programme UVI qui compte les lettres `a` dans le mot "
    "`banane` et affiche le total.",
]


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.micro_bpe_run")
    parser.add_argument("--steps", type=int, default=120,
                        help="micro-pas (défaut 120, ~25 min CPU Micro)")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="séquences par micro-lot batché (défaut 1)")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--reuse-dataset", action="store_true",
                        help="réutilise le JSONL existant (empreinte "
                             "rapportée ; régénération par défaut)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=3,
                        help="pas d'optimiseur de warmup")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--max-bpe-chars", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-seed", type=int, default=20261220)
    parser.add_argument("--dataset", default=os.path.join(
        HERE, "data", "train_v7.jsonl"))
    parser.add_argument("--merges-out", default=os.path.join(
        HERE, "data", "bpe_merges_synthetic.json"))
    parser.add_argument("--out", default=os.path.join(HERE, "runs", "micro-rope-bpe"))
    parser.add_argument("--eval-tasks", default="")
    parser.add_argument("--eval-answers", default="")
    parser.add_argument("--eval-harness-dir", default="")
    parser.add_argument("--eval-per-category", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--skip-train", action="store_true",
                        help="réutilise le checkpoint de --out")
    args = parser.parse_args(argv)
    sys.path.insert(0, REPO_ROOT)

    import numpy as np
    from dataclasses import replace

    from shion.bpe import ByteBPE
    from shion.config import MICRO, config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion.train import (format_record_text, regenerate_synthetic_dataset,
                             split_records, train)
    from shion_data.tokenizer_hookup import stride_sample

    report = {"config": vars(args), "phases": {}}
    t_all = time.time()

    # 1-2. Dataset régénéré + partage disjoint.
    t0 = time.time()
    if args.reuse_dataset and os.path.isfile(args.dataset):
        from shion.train import load_synthetic_jsonl
        records = load_synthetic_jsonl(args.dataset)
    else:
        records = regenerate_synthetic_dataset(
            args.dataset, seed=args.dataset_seed,
            eval_tasks_path=args.eval_tasks or None)
    train_records, val_records = split_records(
        records, val_fraction=args.val_fraction, seed=args.seed)
    report["phases"]["dataset"] = {
        "records": len(records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "file_sha256": _sha256_file(args.dataset),
        "seconds": round(time.time() - t0, 2),
    }
    print("Dataset: %d enregistrements (train %d / val %d), sha256 %s"
          % (len(records), len(train_records), len(val_records),
             report["phases"]["dataset"]["file_sha256"]), flush=True)

    # 3. Fusions BPE synthétique-uniquement (train seulement).
    t0 = time.time()
    train_texts = [format_record_text(r) for r in train_records]
    sampled, stride = stride_sample(train_texts, args.max_bpe_chars)
    bpe = ByteBPE.train(sampled, vocab_size=args.vocab_size)
    os.makedirs(os.path.dirname(args.merges_out), exist_ok=True)
    bpe.save(args.merges_out)
    # Manifeste de provenance correspondant (<stem>_manifest.json),
    # exigé fail-closed par resolve_tokenizer (PR #6) : sans lui, des
    # fusions réentraînées seraient refusées par l'ancien manifeste.
    import hashlib as _hashlib
    import json as _json
    with open(args.merges_out, "rb") as _handle:
        _merges_bytes = _handle.read()
    _manifest = {
        "artifact": "shion_data/data/" + os.path.basename(args.merges_out),
        "format": "shion-byte-bpe-v1",
        "merges_sha256": _hashlib.sha256(_merges_bytes).hexdigest(),
        "merges_bytes": len(_merges_bytes),
        "vocab_size": bpe.vocab_size,
        "merges_count": len(bpe.merges),
        "training_data": {
            "synthetic_file": os.path.basename(args.dataset),
            "synthetic_file_sha256": report["phases"]["dataset"]
                ["file_sha256"],
            "synthetic_records": len(records),
            "split": "train records only (validation jamais entraînée)",
            "sampled_synthetic_texts": "stride %d, %d textes, %d "
                "caractères" % (stride, len(sampled),
                                sum(len(t) for t in sampled)),
        },
        "historical_corpus": {
            "path": "shion/corpus/*.txt",
            "usage_status": "deprecated_do_not_train",
            "trained_on": False,
        },
        "note": "Fusions synthétique uniquement (micro_bpe_run). Les "
                "anciennes fusions mixtes (5a3c28ac…) sont refusées "
                "par shion.train.resolve_tokenizer.",
    }
    _manifest_path = os.path.splitext(args.merges_out)[0] + "_manifest.json"
    with open(_manifest_path, "w", encoding="utf-8") as _handle:
        _json.dump(_manifest, _handle, ensure_ascii=False, indent=2)
        _handle.write("\n")
    val_texts = [format_record_text(r) for r in val_records]
    val_bytes = sum(len(t.encode("utf-8")) for t in val_texts)
    val_tokens = sum(len(bpe.encode(t, add_bos=False, add_eos=False))
                     for t in val_texts)
    report["phases"]["bpe"] = {
        "vocab_size": bpe.vocab_size,
        "merges": len(bpe.merges),
        "merges_sha256": bpe.merges_sha256(),
        "train_texts_sampled": len(sampled),
        "stride": stride,
        "train_chars": sum(len(t) for t in sampled),
        "val_bytes": val_bytes,
        "val_bpe_tokens": val_tokens,
        "val_compression": round(val_bytes / val_tokens, 3),
        "seconds": round(time.time() - t0, 2),
        "source": "synthetic train records only; historical corpus "
                  "not read; eval set not trained on",
    }
    print("BPE: vocab %d, compression val %.3fx, %.1fs"
          % (bpe.vocab_size, val_bytes / val_tokens, time.time() - t0),
          flush=True)

    # 4. Entraînement Micro.
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    if not args.skip_train:
        t0 = time.time()
        history = []
        summary = train(
            cfg, None, args.out, steps=args.steps, seq_len=args.seq_len,
            grad_accum_steps=args.grad_accum, batch_size=args.batch_size,
            lr=args.lr, seed=args.seed,
            log_every=args.log_every, warmup_steps=args.warmup_steps,
            save_every=args.save_every or None,
            min_lr_ratio=0.1, max_grad_norm=1.0,
            val_fraction=args.val_fraction,
            val_batches=16, tokenizer_kind="bpe",
            merges_path=args.merges_out, dataset_jsonl=args.dataset,
            history=history)
        report["phases"]["train"] = {
            "summary": summary,
            "params": None,  # rempli ci-dessous depuis la config effective
            "tokens_seen": args.steps * args.batch_size * args.seq_len,
            "batch_size": args.batch_size,
            "history": history,
            "optimizer_steps": -(-args.steps // args.grad_accum),
            "seconds": round(time.time() - t0, 2),
        }
    if "seconds" in report["phases"].get("train", {}):
        tr = report["phases"]["train"]
        tr["tokens_per_second"] = round(
            tr["tokens_seen"] / tr["seconds"], 1) if tr["seconds"] else None
    meta = load_meta(args.out)
    eff_cfg = config_from_meta(meta)
    report["phases"].setdefault("train", {})["params"] = eff_cfg.param_count()
    report["phases"]["train"]["meta"] = meta
    print("Checkpoint: %s params=%d vocab=%d"
          % (args.out, eff_cfg.param_count(), eff_cfg.vocab_size),
          flush=True)

    # 5. Génération + éval stratifiée.
    engine = ShionEngine(args.out, eff_cfg, max_resident_layers=8)
    samples = []
    for prompt in SAMPLE_PROMPTS:
        t0 = time.time()
        text = engine.chat([], prompt, max_new_tokens=args.max_new_tokens,
                           temperature=0.2, top_p=0.9,
                           rng=np.random.default_rng(1234))
        samples.append({"prompt": prompt, "response": text,
                        "seconds": round(time.time() - t0, 2)})
        print("SAMPLE prompt=%r\n---\n%s\n--- (%.1fs)"
              % (prompt, text, time.time() - t0), flush=True)
    report["samples"] = samples

    if args.eval_tasks and args.eval_harness_dir:
        sys.path.insert(0, os.path.expanduser(args.eval_harness_dir))
        from eval_v7.harness import format_report, read_jsonl, run_eval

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

        class Backend:
            nom_affichage = "shion-micro-rope-bpe"

            def complete(self, prompt, remember=False):
                return engine.chat(
                    [], prompt, max_new_tokens=args.max_new_tokens,
                    temperature=0.2, top_p=0.9,
                    rng=np.random.default_rng(1234))

        eval_report = run_eval(Backend(), subset, answers)
        print(format_report(eval_report), flush=True)
        report["eval"] = {
            "subset_n": len(subset),
            "per_category": args.eval_per_category,
            "passed": eval_report["passed"],
            "parse_valid": sum(1 for r in eval_report["results"]
                               if r.get("parse")),
            "fully_verified": eval_report["fully_verified"],
            "by_category": eval_report["by_category"],
            "duration_s": eval_report["duration_s"],
            "results": [{k: r[k] for k in
                         ("id", "category", "passed", "fully_verified",
                          "parse", "run", "output_match")}
                        for r in eval_report["results"]],
        }

    report["total_seconds"] = round(time.time() - t_all, 2)
    os.makedirs(args.out, exist_ok=True)
    report_path = os.path.join(args.out, "micro_bpe_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print("Rapport: %s (total %.1fs)" % (report_path, time.time() - t_all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
