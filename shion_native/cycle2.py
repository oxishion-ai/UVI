"""Cycle 2 continuation from the first-party Shion Cycle 1 checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from .data import build_corpus, evaluate
from .literals import MODE, SLOTS, bind, delexicalize

BASELINE = "0c605f45e44df35a147e0914ba742bb92e42557d75509ccc132250cc511f9d58"
LEGACY_DATA = "661e2c3a440d3c11fe632074402ce818aed84462ffbeca03751df83a3247c0c4"
# Equal importance for code and dialogue selection, with a larger generation
# training share and rehearsal to limit forgetting of the four other tasks.
MIX = {"generate": 43, "chat": 31, "diagnose": 8, "repair": 8, "explain": 7, "optimize": 3}


def dataset_signature(splits):
    content = json.dumps(splits, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def partition_new(rows):
    train, validation = [], []
    for row in rows:
        digest = hashlib.sha256(("cycle2-validation:" + row["group"]).encode()).digest()
        (validation if digest[0] < 30 else train).append(row)
    if not train or not validation:
        raise ValueError("Il faut plusieurs groupes pour séparer entraînement et validation.")
    return train, validation


def datasets():
    from . import cycle2_chat, cycle2_code

    original = build_corpus()
    # train-only changes to documentation must not change the original test.
    # This full corpus fingerprint is pinned to guard against accidental drift.
    if dataset_signature(original) != LEGACY_DATA:
        raise ValueError("Corpus du Cycle 1 modifié ; comparaison gelée refusée.")
    splits = {key: sam[:] for key, sam in original.items()}
    new_test = cycle2_chat.external_rows() + cycle2_code.external_rows()
    sources = {"dialogue": cycle2_chat.training_rows(), "generation": cycle2_code.training_rows()}
    for rows in sources.values():
        train, val = partition_new(rows)
        splits["train"].extend(train)
        splits["validation"].extend(val)
    partitions = [splits["train"], splits["validation"], splits["test"], new_test]
    for i, left in enumerate(partitions):
        for right in partitions[i + 1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux : {key}")
    for rows in partitions[:2]:
        seen = {}
        for row in rows:
            previous = seen.setdefault(row["prompt"], row["answer"])
            if previous != row["answer"]:
                raise ValueError("Réponses concurrentes pour la même invite.")
        rows[:] = list({r["prompt"]: r for r in rows}.values())
    return splits, new_test


def _prepared(row, use_slots=True):
    prompt, table = bind(row["prompt"]) if use_slots else (row["prompt"], {})
    answer = delexicalize(row["answer"], table) if table else row["answer"]
    return {**row, "prompt": prompt, "answer": answer}


def continuation_model(path, seed, device):
    import torch

    from .model import Decoder, Tokenizer, load_model
    if digest_file(path) != BASELINE:
        raise ValueError("Le checkpoint initial n'est pas le pilote Shion du Cycle 1 mesuré.")
    pre = load_model(path, device="cpu")
    torch.manual_seed(seed)  # Loading the old weights instantiates its decoder first.
    slot_pieces = [prefix + slot.encode() for slot in SLOTS for prefix in (b"", b" ")]
    pieces = list(dict.fromkeys([*pre.tokenizer.pieces, *slot_pieces]))
    tok = Tokenizer(pieces)
    cfg = replace(pre.model.cfg, vocab=len(tok))
    model = Decoder(cfg)
    previous = pre.model.state_dict()
    state = model.state_dict()
    with torch.no_grad():
        state["tokens.weight"][:len(pre.tokenizer)].copy_(previous["tokens.weight"])
        for piece in pieces[len(pre.tokenizer.pieces):]:
            pos = tok.lookup[piece]
            vector = previous["tokens.weight"][pre.tokenizer.encode(piece.decode())].mean(dim=0)
            state["tokens.weight"][pos].copy_(vector)
        for key in previous.keys() - {"tokens.weight"}:
            state[key].copy_(previous[key])
    model.load_state_dict(state, strict=True)
    return model.to(device), tok


def train(args, data, external, *, warm_start=continuation_model, prepare=_prepared,
          mixture=MIX, replay_weight=lambda row: 1, extra_meta=None):
    import torch
    from .train import atomic_save, cross_entropy, pack, validation_loss

    device = args.device
    randomizer = random.Random(args.seed)
    model, tok = warm_start(args.init, args.seed, device)
    resume_every = getattr(args, "resume_every", 0)
    if resume_every < 0:
        raise ValueError("Intervalle de reprise négatif.")
    resume_path = args.out / "resume.pt"
    args.out.mkdir(parents=True, exist_ok=bool(resume_every and resume_path.is_file()))
    memory = defaultdict(list)
    for row in data["train"]:
        packed = pack(prepare(row), tok, model.cfg.context)
        if packed is None:
            raise ValueError(f"Exemple d'entraînement trop long : {row['group']}")
        memory[row["task"]].extend([packed] * replay_weight(row))
        # Rehearse a minority of unbound variants, as inputs with reserved
        # markers or no numeric literals remain possible at inference.
        if row["task"] == "generate" and len(memory["generate"]) % 7 == 0:
            also = pack(prepare(row, use_slots=False), tok, model.cfg.context)
            if also is not None:
                memory["generate"].append(also)
    validation = {}
    for task in ("generate", "chat"):
        rows = [r for r in data["validation"] if r["task"] == task]
        rows = random.Random(args.seed + 11).sample(rows, min(len(rows), 160))
        packed = [pack(prepare(r), tok, model.cfg.context) for r in rows]
        if not packed or None in packed:
            raise ValueError(f"Validation {task} vide ou texte trop long.")
        validation[task] = sorted(packed, key=lambda a: len(a[0]))
    meta = {"experimental": True, "literal_mode": MODE, "parent_sha256": BASELINE,
            "seed": args.seed, "torch": str(torch.__version__), "device": device,
            "steps": args.steps, "lr": args.lr, "batch": args.batch, "threads": args.threads,
            "eval_every": args.interval, "optimizer": "AdamW, warmup over 40 steps then cosine",
            "parameters": sum(p.numel() for p in model.parameters()), "sampling_weights": mixture,
            "data_sha256": dataset_signature(data), "external_sha256": dataset_signature(external),
            "split_tasks": {k: dict(Counter(r["task"] for r in rows))
                            for k, rows in {**data, "external": external}.items()},
            "validation_rows_used": {task: len(rows) for task, rows in validation.items()}}
    meta.update(extra_meta or {})
    curve = []
    summary = {"metadata": meta, "config": asdict(model.cfg), "curve": curve}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    best = float("inf")
    tokens = 0
    start = time.monotonic()

    def record(step, train_loss):
        nonlocal best
        values = {k: validation_loss(model, v, args.batch, device) for k, v in validation.items()}
        macro = sum(values.values()) / len(values)
        rec = {"step": step, "train_batch_loss": train_loss, "validation_loss": values,
               "macro_validation_loss": macro, "supervised_tokens": tokens,
               "elapsed_s": round(time.monotonic() - start, 2)}
        curve.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if step and macro < best:
            best = macro
            weights = {k: v.detach().to(device="cpu", dtype=torch.float16)
                       for k, v in model.state_dict().items()}
            atomic_save({"format": "shion-native-v1", "config": asdict(model.cfg),
                         "weights": weights, "pieces": [p.hex() for p in tok.pieces],
                         "meta": {**meta, **rec}}, args.out / "best.pt")
            summary["best"] = rec
        (args.out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    last_step = 0
    elapsed_before_resume = 0.0
    if resume_every and resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["format"] != "shion-native-optimizer-v1" or state["summary"]["metadata"] != meta:
            raise ValueError("Incompatibilité du checkpoint de reprise.")
        last_step = state["step"]
        if not isinstance(last_step, int) or not 1 <= last_step <= args.steps:
            raise ValueError("Pas de reprise invalide.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        randomizer.setstate(state["python_random"])
        torch.set_rng_state(state["torch_random"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_random"])
        curve.extend(state["summary"]["curve"])
        if "best" in state["summary"]:
            summary["best"] = state["summary"]["best"]
            best = summary["best"]["macro_validation_loss"]
            if not (args.out / "best.pt").is_file():
                raise ValueError("Checkpoint de sélection manquant.")
        tokens = state["tokens"]
        elapsed_before_resume = state["elapsed"]
        start -= elapsed_before_resume
        del state
        print(json.dumps({"resumed_step": last_step}, ensure_ascii=False), flush=True)
    else:
        record(0, None)
    for step in range(last_step + 1, args.steps + 1):
        choice = randomizer.choices(list(mixture), weights=list(mixture.values()), k=args.batch)
        rows = [randomizer.choice(memory[t]) for t in choice]
        model.train()
        warm = min(40, max(1, args.steps // 10))
        scale = (step / warm if step <= warm else
                 0.1 + 0.9 * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm))) / 2)
        optimizer.param_groups[0]["lr"] = args.lr * scale
        optimizer.zero_grad(set_to_none=True)
        numerator, n = cross_entropy(model, rows, device)
        loss = numerator / n
        if not torch.isfinite(loss):
            raise FloatingPointError("Perte non finie")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        tokens += n.item()
        if step == 1 or step % args.interval == 0 or step == args.steps:
            record(step, loss.item())
        if resume_every and (step == 1 or step % resume_every == 0 or step == args.steps):
            atomic_save({"format": "shion-native-optimizer-v1", "step": step,
                         "summary": summary, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "python_random": randomizer.getstate(),
                         "torch_random": torch.get_rng_state(),
                         "cuda_random": torch.cuda.get_rng_state_all() if device == "cuda" else (),
                         "tokens": tokens, "elapsed": time.monotonic() - start}, resume_path)


def report(path, data, external, focus=False):
    from .model import load_model

    source = data["test"]
    if focus:
        source = [r for r in source if r["task"] in ("generate", "chat")]
    model = load_model(path)
    return {"checkpoint_sha256": digest_file(path), "literal_mode": model.literal_mode,
            "legacy_test_sha256": dataset_signature(source),
            "external_sha256": dataset_signature(external),
            "legacy": evaluate(source, model.generate), "external": evaluate(external, model.generate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--focus", action="store_true", help="Uniquement génération et dialogue sur le test gelé")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--lr", type=float, default=0.00024)
    args = parser.parse_args()
    if args.evaluate and (args.init or args.out) or not args.evaluate and not (args.init and args.out):
        parser.error("Désigner --evaluate ou la paire --init/--out.")
    if min(args.threads, args.steps, args.interval, args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Hyperparamètres invalides.")
    if args.evaluate and sys.platform != "linux":
        parser.error("L'évaluation du code candidat exige le bac VM isolé Linux.")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé mais indisponible.")
    data, external = datasets()
    if args.evaluate:
        print(json.dumps(report(args.evaluate, data, external, args.focus), ensure_ascii=False, indent=2))
    else:
        train(args, data, external)


if __name__ == "__main__":
    main()
