"""Reproducible supervised training from random weights on CPU or CUDA."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from .model import BOS, EOS, PAD, RESPONSE, Config, Decoder, Tokenizer, load_model


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def pack(row, tok, context):
    prompt, answer = tok.encode(row["prompt"]), tok.encode(row["answer"])
    if len(prompt) + len(answer) + 2 > context:
        return None   # Never train on a silently mangled answer.
    ids = [BOS, *prompt, RESPONSE, *answer, EOS]
    targets = [-100] * (len(prompt) + 1) + answer + [EOS]
    return ids[:-1], targets


def batch(examples, device):
    length = max(len(x) for x, _ in examples)
    x = torch.tensor([a + [PAD] * (length - len(a)) for a, _ in examples], device=device)
    y = torch.tensor([b + [-100] * (length - len(b)) for _, b in examples], device=device)
    return x, y


def cross_entropy(model, examples, device):
    x, y = batch(examples, device)
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum"), (y != -100).sum()


def validation_loss(model, rows, batch_size, device):
    model.eval()
    total, n = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            loss, count = cross_entropy(model, rows[start:start + batch_size], device)
            total += loss.item()
            n += count.item()
    return total / n


def stratified(rows, limit, seed):
    if not limit:
        return rows
    rng = random.Random(seed)
    buckets = {t: [r for r in rows if r["task"] == t] for t in sorted({r["task"] for r in rows})}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    return [r for index in range(limit) for bucket in buckets.values() for r in bucket[index:index+1]]


def atomic_save(value, filename):
    tmp = filename.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(filename)


def dataset_signature(splits):
    return hashlib.sha256(canonical(splits).encode()).hexdigest()


def train(args, splits):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(args.seed)
    device = args.device
    source_rows = splits["train"]
    tok = Tokenizer.fit((r[k] for r in source_rows for k in ("prompt", "answer")))
    config = Config(len(tok), args.context, args.width, args.heads, args.layers)
    model = Decoder(config).to(device)
    packed = {split: [p for r in rows if (p := pack(r, tok, config.context)) is not None]
              for split, rows in splits.items() if split != "test"}
    if not all(packed.values()):
        raise ValueError("Jeu d'entraînement ou de validation vide")
    # Full validation split, with no test examples used for model selection.
    val = sorted(packed["validation"], key=lambda row: len(row[0]))
    params = sum(p.numel() for p in model.parameters())
    initial = validation_loss(model, val, args.batch, device)
    sha = dataset_signature(splits)
    config_dict = asdict(config)
    meta = {"parameters": params, "seed": args.seed, "experimental": True,
            "torch": str(torch.__version__), "device": device,
            "threads": args.threads, "steps": args.steps, "lr": args.lr, "batch": args.batch,
            "eval_every": args.eval_every,
            "train_optimizer": "AdamW, clip gradient norm 1.0, linear warmup then constant",
            "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                            text=True, check=False).stdout.strip(),
            "data_sha256": sha, "split_tasks": {s: dict(Counter(r["task"] for r in rows))
                                               for s, rows in splits.items()},
            "rows_used_for_loss": {s: len(rows) for s, rows in packed.items()},
            "initial_validation_loss": initial}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    elapsed = time.monotonic()
    report = {"metadata": meta, "config": config_dict, "curve": []}
    best = float("inf")
    tokens = 0
    # Use length buckets for less padding, but reshuffle examples at each epoch.
    examples = packed["train"]
    order = []
    position = 0
    for step in range(1, args.steps + 1):
        if position >= len(order):
            ids = rng.sample(range(len(examples)), len(examples))
            order = []
            for start in range(0, len(ids), args.batch * 16):
                ordered = sorted(ids[start:start + args.batch * 16], key=lambda i: len(examples[i][0]))
                order.extend(ordered[i:i + args.batch] for i in range(0, len(ordered), args.batch))
            rng.shuffle(order)
            position = 0
        rows = [examples[i] for i in order[position]]
        position += 1
        model.train()
        optimizer.param_groups[0]["lr"] = args.lr * min(1., step / min(60, max(1, args.steps // 10)))
        optimizer.zero_grad(set_to_none=True)
        loss_sum, count = cross_entropy(model, rows, device)
        loss = loss_sum / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Perte non finie")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens += count.item()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            value = validation_loss(model, val, args.batch, device)
            point = {"step": step, "train_batch_loss": loss.item(), "validation_loss": value,
                     "supervised_tokens": tokens, "elapsed_s": round(time.monotonic() - elapsed, 2)}
            report["curve"].append(point)
            print(canonical(point), flush=True)
            if value < best:
                best = value
                weights = {k: v.detach().to(device="cpu", dtype=torch.float16)
                           for k, v in model.state_dict().items()}
                atomic_save({"format": "shion-native-v1", "config": config_dict, "weights": weights,
                             "pieces": [p.hex() for p in tok.pieces], "meta": {**meta, **point}},
                            out / "best.pt")
                report["best"] = point
            (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"Meilleur checkpoint de validation : {out / 'best.pt'}", flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--evaluate", type=Path, help="Évalue un checkpoint sur le test indépendant")
    cli.add_argument("--per-task", type=int, default=0, help="0 = totalité du jeu de test")
    cli.add_argument("--context", type=int, default=384)
    cli.add_argument("--width", type=int, default=512)
    cli.add_argument("--layers", type=int, default=8)
    cli.add_argument("--heads", type=int, default=8)
    cli.add_argument("--seed", type=int, default=307)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--steps", type=int, default=500)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--lr", type=float, default=0.0005)
    cli.add_argument("--eval-every", type=int, default=100)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args(argv)
    if min(args.steps, args.batch, args.threads, args.eval_every) < 1 or args.per_task < 0:
        cli.error("Tailles et fréquences invalides.")
    if bool(args.out) == bool(args.evaluate):
        cli.error("Choisir exactement un mode : --out ou --evaluate.")
    if args.device == "cuda":
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            cli.error("CUDA demandé mais indisponible.")
        torch.backends.cuda.matmul.allow_tf32 = False
    from .data import build_corpus, evaluate

    splits = build_corpus()
    if args.evaluate:
        if sys.platform != "linux":
            cli.error("Le banc indépendant requiert Linux pour isoler la VM. Utiliser WSL ou Colab.")
        torch.set_num_threads(args.threads)
        trained = load_model(args.evaluate, args.device)
        rows = stratified(splits["test"], args.per_task, 121)
        answers = {}
        def generate(prompt):
            if prompt not in answers:
                answers[prompt] = trained.generate(prompt)
            return answers[prompt]
        result = evaluate(rows, generate)
        authored = [r for r in rows if r.get("origin", "").startswith("test-authored:")]
        with args.evaluate.open("rb") as file:
            checkpoint_sha = hashlib.file_digest(file, "sha256").hexdigest()
        print(json.dumps({"data_sha256": dataset_signature(splits), "sample_seed": 121,
                          "checkpoint_sha256": checkpoint_sha,
                          "evaluated_rows": len(rows), "total_test_rows": len(splits["test"]),
                          "scores": result, "independent_authored": evaluate(authored, generate)},
                         ensure_ascii=False, indent=2))
    else:
        train(args, splits)


if __name__ == "__main__":
    main()
