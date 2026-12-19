"""Entraînement lot mixte v9, continuation du checkpoint v5.

Pool équilibré v5 copie exacte + v8 diversité (voir
MIXED_V9_DESIGN.md), même budget que v8 : 3 000 exemples,
2 époques complètes sans remise, completion-only, CPU uniquement.
Changements dans le lanceur uniquement ; cœur ``shion/train.py``
validé PR #11 intact.

Garde-fous, tous vérifiés AVANT toute écriture :
- filtre éval canonique épinglé (sidecar 200 consignes/178 traces),
  0 empreinte éval dans le pool ;
- baseline dev v5 liée (60 cas, réglages/graines exacts, SHA
  d'état et fichiers d'inférence désignant ``--resume`` en
  ``phase`` ; empreintes d'origine du manifeste en ``exact``,
  revue Ylan 6422957154) ;
- séparation pool/dev prouvée : 0 collision d'ID, consigne, code
  de référence et groupe contre dev 60 et dev 120 de garde ;
- split train/val par groupe entier, exact, équilibré par source ;
- reprise déclarée ``phase`` (v5 -> v9) / ``exact`` (même phase,
  reliquat exact, pool et manifeste jamais réécrits) ;
- fusions BPE vérifiées contre le checkpoint ;
- exemples écartés à seq_len=256 mesurés avant entraînement,
  refus si > 0 (époques complètes seulement si 0 écarté).
Corpus historique jamais lu, éval jamais entraînée, dev jamais
entraîné, synthétique vérifié uniquement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

SEQ_LEN = 256
BATCH_SIZE = 4


def dev_gate(baseline_row, after_row):
    """Porte dev déclarée avant le run (MIXED_V9_DESIGN.md).

    Le dev progresse si, à décodage identique T=0,2, structural
    AST est strictement supérieur à la baseline v5 et parse/run
    au moins égaux. Trace exacte et fidélité VM rapportées à part.
    """
    checks = {
        "structural_strictly_up":
            after_row["structural_compliance"]
            > baseline_row["structural_compliance"],
        "parse_not_below":
            after_row["parse"] >= baseline_row["parse"],
        "run_not_below":
            after_row["run"] >= baseline_row["run"],
    }
    deltas = {key: after_row[key] - baseline_row[key]
              for key in ("parse", "run", "exact_trace",
                          "vm_faithful_dev",
                          "structural_compliance")}
    return {"passed": all(checks.values()), "checks": checks,
            "deltas": deltas}


def preflight(args) -> dict:
    """Tous les contrôles avant écriture ; lève si un seul échoue."""
    from shion.bpe import ByteBPE
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.synthetic_v8_diversity import (
        DEV_SEED, generate_dataset, separation_report)
    from shion_data.synthetic_v9_mixed import (
        balanced_split, build_mixed_pool)
    from shion_data.v8_train import (
        checkpoint_merges_sha256, validate_bound_baseline)

    if args.resume_mode not in ("phase", "exact"):
        raise ValueError("resume_mode doit être phase ou exact")
    for label, path in (("checkpoint de reprise", args.resume),
                        ("fusions BPE", args.merges),
                        ("mesure dev de référence", args.dev_baseline)):
        if not os.path.isfile(path):
            raise ValueError("%s introuvable : %s (refus avant "
                             "écriture)" % (label, path))
    with open(args.dev_baseline, encoding="utf-8") as handle:
        baseline = json.load(handle)
    results = baseline.get("results") or {}
    for label in ("v5_reference_T0.2", "greedy"):
        row = results.get(label) or {}
        if "structural_compliance" not in row or \
                "vm_faithful_dev" not in row:
            raise ValueError(
                "mesure dev de référence sans score AST/fidélité "
                "VM séparés (%s) : remesurer v5 avant entraînement"
                % label)
    if args.resume_mode == "exact":
        import numpy as _np
        with _np.load(args.resume) as _data:
            _meta = json.loads(str(_data["meta_json"][0]))
        if not isinstance(_meta.get("config"), dict):
            raise ValueError(
                "reprise exact impossible depuis un état hérité "
                "plat (meta sans config complète) : déclarer "
                "phase pour la transition v5 -> v9")
        for name in ("v9_train.jsonl", "v9_val.jsonl",
                     "v9_manifest.json"):
            if not os.path.isfile(os.path.join(args.out, name)):
                raise ValueError(
                    "reprise exact sans %s dans %s : pool/manifeste "
                    "d'origine absents, refus avant écriture"
                    % (name, args.out))
    merges_sha = ByteBPE.load(args.merges).merges_sha256()
    declared = checkpoint_merges_sha256(args.resume)
    if declared and declared != merges_sha:
        raise ValueError(
            "fusions BPE %s != checkpoint %s (refus avant écriture)"
            % (merges_sha, declared))

    prompt_hashes, output_hashes, n_eval = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    dev60, _ = generate_dataset(
        60, seed=DEV_SEED, dev=True,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    dev120, _ = generate_dataset(
        120, seed=DEV_SEED, dev=True,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    manifest_path = os.path.join(
        os.path.dirname(os.path.abspath(args.resume)),
        "v9_manifest.json") if args.resume_mode == "exact" else \
        os.path.join(args.out, "v9_manifest.json")
    baseline_binding = validate_bound_baseline(
        baseline, args.dev_baseline, dev60, args.resume,
        args.resume_mode, manifest_path, DEV_SEED)
    import hashlib as _hashlib
    baseline_fingerprint = _hashlib.sha256(
        open(args.dev_baseline, "rb").read()
        + baseline_binding["checkpoint_state_sha256"].encode()
        + baseline_binding["dev_prompt_hashes_sha256"].encode()
    ).hexdigest()
    if args.resume_mode == "exact":
        with open(manifest_path, encoding="utf-8") as handle:
            prior = json.load(handle)
        if prior.get("baseline_fingerprint") != baseline_fingerprint:
            raise ValueError(
                "exact : empreinte baseline/origine différente "
                "du manifeste original adjacent")
    records, stats = build_mixed_pool(
        v5_count=args.v5_count,
        imposed_count=args.imposed_count,
        v8_count=args.v8_count,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes,
        guard_records=dev60 + dev120)
    separation = separation_report(records, dev60)
    separation120 = separation_report(records, dev120)
    for report in (separation, separation120):
        for key in ("id_collisions", "prompt_collisions",
                    "code_collisions", "group_collisions"):
            if report[key]:
                raise ValueError(
                    "séparation train/dev rompue : %s=%d"
                    % (key, report[key]))
    if args.resume_mode == "exact":
        origin_hashes = set()
        for name in ("v9_train.jsonl", "v9_val.jsonl"):
            with open(os.path.join(args.out, name),
                      encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        origin_hashes.add(
                            json.loads(line)["prompt_sha256"])
        if origin_hashes != {r["prompt_sha256"] for r in records}:
            raise ValueError(
                "reprise exact : pool régénéré différent du pool "
                "d'origine, refus avant écriture")
    train_records, val, per_source = balanced_split(records)
    from shion.train import _raw_encoder, build_completion_examples
    encode_raw = _raw_encoder(ByteBPE.load(args.merges))
    _, train_len = build_completion_examples(
        train_records, encode_raw, SEQ_LEN)
    _, val_len = build_completion_examples(val, encode_raw, SEQ_LEN)
    if train_len["skipped_too_long"] or val_len["skipped_too_long"]:
        raise ValueError(
            "exemples écartés à seq_len=%d : train %d, val %d "
            "(max requis %d) ; époques complètes impossibles, "
            "augmenter seq_len" % (
                SEQ_LEN, train_len["skipped_too_long"],
                val_len["skipped_too_long"],
                max(train_len["max_seq_len_needed"],
                    val_len["max_seq_len_needed"])))
    return {"records": records, "stats": stats, "n_eval": n_eval,
            "lengths": {"train": train_len, "val": val_len},
            "train_records": train_records, "val": val,
            "per_source_split": per_source,
            "separation_dev60": separation,
            "separation_dev120": separation120,
            "merges_sha256": merges_sha,
            "baseline_binding": baseline_binding,
            "baseline_fingerprint": baseline_fingerprint,
            "baseline": {k: {x: v[x] for x in
                             ("parse", "run", "exact_trace",
                              "vm_faithful_dev",
                              "structural_compliance",
                              "imposed_name_compliance",
                              "imposed_name_n", "n")}
                         for k, v in results.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v9_train")
    parser.add_argument("--v5-count", type=int, default=1200)
    parser.add_argument("--imposed-count", type=int, default=300)
    parser.add_argument("--v8-count", type=int, default=1500)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", default=os.path.expanduser(
        "~/workspace/runs/track-b-v9-mixed"))
    parser.add_argument("--resume", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/training_state.npz"))
    parser.add_argument("--resume-mode", default="phase",
                        choices=("phase", "exact"),
                        help="phase : v5 -> v9 (nouveau corpus) ; "
                             "exact : reprise de la même phase v9")
    parser.add_argument("--merges", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/bpe_merges.json"))
    parser.add_argument("--dev-baseline", default=os.path.expanduser(
        "~/workspace/runs/track-b-v9-mixed/dev_baseline.json"))
    args = parser.parse_args(argv)

    from dataclasses import replace

    from shion.config import MICRO
    from shion.train import train
    from shion_data.v7_run import plan_training
    from shion_data.v8_train import (
        exact_remainder, migrate_legacy_state)

    checked = preflight(args)
    train_records, val = checked["train_records"], checked["val"]
    plan = plan_training(len(train_records), BATCH_SIZE, 2,
                         args.epochs, SEQ_LEN, 0)
    paths = {name: os.path.join(args.out, "v9_%s.jsonl" % name)
             for name in ("train", "val")}
    if args.resume_mode == "phase":
        os.makedirs(args.out, exist_ok=True)
        for name, rows in (("train", train_records), ("val", val)):
            with open(paths[name], "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(
                        row, ensure_ascii=False) + "\n")
        manifest = {"stats": checked["stats"],
                    "train": len(train_records), "val": len(val),
                    "split": "group-aware exact, équilibré par "
                             "source",
                    "per_source_split": checked["per_source_split"],
                    "epochs": args.epochs,
                    "resume_from": args.resume,
                    "resume_mode": args.resume_mode, "lr": args.lr,
                    "seq_len": SEQ_LEN, "plan": plan,
                    "lengths": checked["lengths"],
                    "separation_dev60":
                        checked["separation_dev60"],
                    "separation_dev120":
                        checked["separation_dev120"],
                    "dev_baseline_v5": checked["baseline"],
                    "baseline_binding":
                        checked["baseline_binding"],
                    "baseline_fingerprint":
                        checked["baseline_fingerprint"],
                    "merges_sha256": checked["merges_sha256"],
                    "eval_filter_tasks": checked["n_eval"]}
        with open(os.path.join(args.out, "v9_manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False,
                      indent=2)
        print("Pool v9:", json.dumps(
            {k: manifest[k] for k in
             ("train", "val", "per_source_split", "plan",
              "lengths", "separation_dev60",
              "separation_dev120")}, ensure_ascii=False),
            flush=True)
        migration = migrate_legacy_state(
            args.resume,
            os.path.join(args.out, "v5_legacy_state_migrated.npz"),
            args.merges)
        manifest["legacy_migration"] = migration
        with open(os.path.join(args.out, "v9_manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False,
                      indent=2)
        print("Migration état hérité:", migration, flush=True)
        resume_from = migration["path"]
        steps = plan["micro_steps"]
    else:
        # Exact : pool/manifeste d'origine déjà contrôlés en
        # précontrôle, jamais réécrits ; reliquat exact transmis.
        with open(os.path.join(args.out, "v9_manifest.json"),
                  encoding="utf-8") as handle:
            manifest = json.load(handle)
        resume_from = args.resume
        steps = exact_remainder(args.resume)
        print("Reprise exact v9 : reliquat %d micro-lots" % steps,
              flush=True)
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    summary = train(
        cfg, None, args.out, steps=steps,
        seq_len=SEQ_LEN, grad_accum_steps=2, batch_size=BATCH_SIZE,
        lr=args.lr, seed=0, log_every=50, save_every=100,
        warmup_steps=25, min_lr_ratio=0.1, max_grad_norm=1.0,
        val_fraction=0.0, val_every=250, val_batches=4,
        resume_from=resume_from,
        resume_mode=args.resume_mode,
        tokenizer_kind="bpe", merges_path=args.merges,
        dataset_jsonl=paths["train"], val_dataset_jsonl=paths["val"],
        completion_only=True, completion_length_bucket=True,
        completion_epoch_sampling=True)
    skipped = summary.get("enregistrements_ignores_train")
    print("Train v9 terminé:", summary, flush=True)
    print("Écartés à seq_len=%d : %s (époques complètes seulement "
          "si 0)" % (SEQ_LEN, skipped), flush=True)
    with open(os.path.join(args.out, "v9_train_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"summary": summary, "manifest": manifest},
                  handle, ensure_ascii=False, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
