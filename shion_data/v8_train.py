"""Entraînement lot diversité v8, continuation du checkpoint v5.

Pool distinct (structures de contrôle, voir DIVERSITY_V8_DESIGN.md),
2 époques complètes sans remise, completion-only, CPU uniquement.
Filtre éval toujours épinglé (``eval_guardrails``), dev jamais
entraîné, corpus historique jamais lu. À lancer seulement après la
mesure dev de référence (``v8_dev_measure``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v8_train")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", default=os.path.expanduser(
        "~/workspace/runs/track-b-v8-diversity"))
    parser.add_argument("--resume", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/training_state.npz"))
    parser.add_argument("--merges", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/bpe_merges.json"))
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    from dataclasses import replace

    from shion.config import MICRO
    from shion.train import train
    from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                            resolve_eval_filter_source)
    from shion_data.synthetic_v8_diversity import generate_dataset

    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records, stats = generate_dataset(
        args.count, eval_prompt_hashes=ph, eval_output_hashes=oh)
    val_n = max(60, len(records) // 10)
    val, train_records = records[:val_n], records[val_n:]
    paths = {}
    for name, rows in (("train", train_records), ("val", val)):
        path = os.path.join(args.out, "v8_%s.jsonl" % name)
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[name] = path
    manifest = {"stats": stats, "train": len(train_records),
                "val": len(val), "epochs": args.epochs,
                "resume_from": args.resume, "lr": args.lr}
    with open(os.path.join(args.out, "v8_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("Pool v8:", manifest, flush=True)

    steps = int(len(train_records) * args.epochs / 4)
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    summary = train(
        cfg, None, args.out, steps=steps, seq_len=256,
        grad_accum_steps=2, batch_size=4, lr=args.lr, seed=0,
        log_every=50, save_every=100, warmup_steps=25,
        min_lr_ratio=0.1, max_grad_norm=1.0, val_fraction=0.0,
        val_every=250, val_batches=4, resume_from=args.resume,
        tokenizer_kind="bpe", merges_path=args.merges,
        dataset_jsonl=paths["train"], val_dataset_jsonl=paths["val"],
        completion_only=True, completion_length_bucket=True,
        completion_epoch_sampling=True)
    print("Train v8 terminé:", summary, flush=True)
    with open(os.path.join(args.out, "v8_train_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"summary": summary, "manifest": manifest}, handle,
                  ensure_ascii=False, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
