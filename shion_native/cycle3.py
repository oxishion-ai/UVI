"""Reproducible, first-party Shion Cycle 3 continuation and held-out comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2
from .data import evaluate
from .layout import LAYOUT_MODE, MARGINS, pack_layout

BASELINE = "53ebeba995e9c553395d2d5599b18198ee5765310d62cfacbd6069cd35cef842"
CYCLE2_DATA = "16b7be7b331669617f68d27c6e90289d411f7eb5ea392e63518df5366cd5853b"
CYCLE2_EXTERNAL = "5b9c25f530c2f5591d025adc08af1eda330d346b7e3d8a58e68e1bc2437f4d10"
MIX = {"generate": 37, "chat": 43, "diagnose": 5, "repair": 6, "explain": 6, "optimize": 3}


def _partition(rows):
    train, val = [], []
    for row in rows:
        digest = hashlib.sha256(("cycle3-group:" + row["group"]).encode()).digest()
        (val if digest[0] < 30 else train).append(row)
    if not train or not val:
        raise ValueError("Jeux supplémentaires incomplets.")
    return train, val


def datasets():
    from . import cycle3_chat, cycle3_code

    data, earlier_holdout = cycle2.datasets()
    if cycle2.dataset_signature(data) != CYCLE2_DATA or cycle2.dataset_signature(earlier_holdout) != CYCLE2_EXTERNAL:
        raise ValueError("Le corpus ou le test gelés du Cycle 2 ont changé.")
    old = {key: tuple(rows) for key, rows in data.items()}
    new_train_prompts = set()
    for module in (cycle3_code, cycle3_chat):
        addition_train, addition_val = _partition(module.training_rows())
        for key, additional in (("train", addition_train), ("validation", addition_val)):
            data[key].extend(additional)
        new_train_prompts.update(row["prompt"] for row in addition_train)
    novel = cycle3_code.external_rows() + cycle3_chat.external_rows()
    frozen = {"legacy": data["test"], "cycle2_external": earlier_holdout, "cycle3_external": novel}
    all_sets = [data["train"], data["validation"], *frozen.values()]
    for idx, left in enumerate(all_sets):
        for right in all_sets[idx+1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux : {key}.")
    for key in ("train", "validation"):
        seen = {}
        for row in data[key]:
            if seen.setdefault(row["prompt"], row["answer"]) != row["answer"]:
                raise ValueError(f"Invite contradictoire du corpus {key} : {row['group']}.")
        data[key] = list({r["prompt"]: r for r in data[key]}.values())
    assert tuple(data["test"]) == old["test"]
    additions = sum(len(data[key]) - len(old[key]) for key in ("train", "validation"))
    return data, frozen, new_train_prompts, additions


def prepare(row, use_slots=True):
    updated = cycle2._prepared(row, use_slots=use_slots)
    return {**updated, "answer": pack_layout(updated["answer"])} if row["task"] == "generate" else updated


def warm_start(path, seed, device):
    import torch
    from .model import Decoder, Tokenizer, load_model
    if cycle2.digest_file(path) != BASELINE:
        raise ValueError("Le Cycle 3 exige le checkpoint natif mesuré du Cycle 2.")
    parent = load_model(path, "cpu")
    assert parent.layout_mode is None
    pieces = tuple(dict.fromkeys([*parent.tokenizer.pieces, *(m.encode() for m in MARGINS)]))
    tok = Tokenizer(pieces)
    cfg = replace(parent.model.cfg, vocab=len(tok), context=512)
    torch.manual_seed(seed)
    model = Decoder(cfg)
    previous = parent.model.state_dict()
    state = model.state_dict()
    npos = previous["position.weight"].shape[0]
    with torch.no_grad():
        state["position.weight"][:npos].copy_(previous["position.weight"])
        state["tokens.weight"][:len(parent.tokenizer)].copy_(previous["tokens.weight"])
        for piece in pieces[len(parent.tokenizer.pieces):]:
            pos = tok.lookup[piece]
            vector = previous["tokens.weight"][parent.tokenizer.encode(piece.decode())].mean(dim=0)
            state["tokens.weight"][pos].copy_(vector)
        for key in previous.keys() - {"tokens.weight", "position.weight"}:
            state[key].copy_(previous[key])
    model.load_state_dict(state, strict=True)
    return model.to(device), tok


def report(path, frozen, focus=False):
    from .model import load_model
    model = load_model(path)
    sets = {**frozen}
    if focus:
        sets["legacy"] = [r for r in sets["legacy"] if r["task"] in ("generate", "chat")]
    results = {name: evaluate(rows, model.generate) for name, rows in sets.items()}
    if model.layout_mode:
        # Comparison with the same weights and prompts, not used to select them.
        without = {name: evaluate([r for r in rows if r["task"] == "generate"],
                                  lambda prompt: model.generate(prompt, constrain_layout=False))
                   for name, rows in sets.items()}
    else:
        without = {}
    return {"checkpoint_sha256": cycle2.digest_file(path), "layout_mode": model.layout_mode,
            "test_sha256": {name: cycle2.dataset_signature(rows) for name, rows in sets.items()},
            "active": results, "without_layout_mask": without}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--focus", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=653)
    parser.add_argument("--lr", type=float, default=0.00022)
    args = parser.parse_args()
    if args.evaluate and (args.init or args.out) or not args.evaluate and not (args.init and args.out):
        parser.error("Désigner --evaluate ou la paire --init/--out.")
    if min(args.threads, args.steps, args.interval, args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Hyperparamètres invalides.")
    if args.evaluate and sys.platform != "linux":
        parser.error("Le bac VM isolé Linux est requis pour l'évaluation.")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé mais indisponible.")
    data, frozen, new, additions = datasets()
    if args.evaluate:
        print(json.dumps(report(args.evaluate, frozen, args.focus), ensure_ascii=False, indent=2))
    else:
        external = frozen["cycle2_external"] + frozen["cycle3_external"]
        cycle2.train(args, data, external, warm_start=warm_start, prepare=prepare, mixture=MIX,
                     replay_weight=lambda row: 2 if row["prompt"] in new else 1,
                     extra_meta={"parent_sha256": BASELINE, "layout_mode": LAYOUT_MODE,
                                 "new_examples": additions,
                                 "test_partitions": {k: cycle2.dataset_signature(v)
                                                     for k,v in frozen.items()}})


if __name__ == "__main__":
    main()
