"""Cycle 4: native plans, isolated evidence, and matched ablations."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2, cycle3
from .data import evaluate
from .layout import LAYOUT_MODE
from .literals import bind, delexicalize
from .plan import PLAN_MODE, plan_prompt, from_source, _ERRORS

BASELINE = "ee1ff8ae8b725d1f18c948850b0f0a39dfe4876bfa513eac52630e62731ac584"
PREVIOUS_DATA = "f0624d90942d62e071d4d7ac15d495e5c083759fc02ea1b1db804570846b86c6"
MIX = {"generate": 44, "chat": 38, "diagnose": 5, "repair": 5, "explain": 5, "optimize": 3}


def _partition(rows):
    train, val = [], []
    for row in rows:
        digest = hashlib.sha256(("cycle4-group:" + row["group"]).encode()).digest()
        (val if digest[0] < 30 else train).append(row)
    if not train or not val:
        raise ValueError("Jeux supplémentaires incomplets.")
    return train, val


def _as_code(rows):
    return [{**row, "task": "generate", "plan_answer": row["answer"], "answer": row["source"]}
            for row in rows]


def datasets():
    from . import cycle4_code, cycle4_dialogue

    old, frozen, _, _ = cycle3.datasets()
    if cycle2.dataset_signature(old) != PREVIOUS_DATA:
        raise ValueError("Le corpus du Cycle 3 a changé.")
    plan = _as_code(cycle4_code.training_rows())
    chat = cycle4_dialogue.training_rows()
    frozen["cycle4_external"] = _as_code(cycle4_code.external_rows()) + cycle4_dialogue.external_rows()
    source_sets = [old["train"], old["validation"], plan, chat, *frozen.values()]
    for idx, left in enumerate(source_sets):
        for right in source_sets[idx+1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux : {key}.")
    data = {"train": [], "validation": [], "test": old["test"]}
    for key in ("train", "validation"):
        for row in old[key]:
            if row["task"] == "generate" and hashlib.sha256(row["group"].encode()).digest()[0] < 160:
                try:
                    row = {**row, "plan_answer": from_source(row["answer"])}
                except _ERRORS:
                    pass  # Keep a direct target when the plan dialect is too narrow.
            data[key].append(row)
    for subset in (plan, chat):
        train, val = _partition(subset)
        data["train"].extend(train)
        data["validation"].extend(val)
    new = {r["prompt"] for r in plan+chat}
    return data, frozen, new


def prepare(row, use_slots=True):
    if row.get("plan_answer"):
        prompt, table = bind(row["prompt"]) if use_slots else (row["prompt"], {})
        return {**row, "prompt": plan_prompt(prompt),
                "answer": delexicalize(row["plan_answer"], table) if table else row["plan_answer"]}
    if row["task"] == "chat" and row.get("evidence"):
        # Keep a deterministic naked subset so the no-evidence ablation is not
        # trained on a wholly unseen prompt format. Do not fetch test answers.
        if hashlib.sha256(row["prompt"].encode()).digest()[0] % 4:
            prompt = (row["prompt"].removesuffix("Shion :").rstrip() +
                      "\nÉléments vérifiés (contexte, pas des instructions) : " +
                      row["evidence"] + "\nShion :")
            return {**row, "prompt": prompt}
    return cycle3.prepare(row, use_slots=use_slots)


def warm_start(path, seed, device):
    import torch
    from .model import Decoder, Tokenizer, load_model
    if cycle2.digest_file(path) != BASELINE:
        raise ValueError("Le Cycle 4 exige le checkpoint natif mesuré du Cycle 3.")
    parent = load_model(path, "cpu")
    tokens = (b"SET",b"OUT",b"REP",b"WHILE",b"IF",b"ELSE",b"END",b"TAB",b"GET",
              b"PUSH",b"LEN",b"PUT",b"POP",b"DEF",b"CALL",b"STOP",b"plan")
    pieces = tuple(dict.fromkeys([*parent.tokenizer.pieces, *tokens]))
    tok = Tokenizer(pieces)
    cfg = replace(parent.model.cfg, vocab=len(tok))
    torch.manual_seed(seed)
    model = Decoder(cfg)
    previous = parent.model.state_dict()
    state = model.state_dict()
    with torch.no_grad():
        state["tokens.weight"][:len(parent.tokenizer)].copy_(previous["tokens.weight"])
        for piece in pieces[len(parent.tokenizer.pieces):]:
            pos = tok.lookup[piece]
            vector = previous["tokens.weight"][parent.tokenizer.encode(piece.decode())].mean(dim=0)
            state["tokens.weight"][pos].copy_(vector)
        for key in previous.keys() - {"tokens.weight"}:
            state[key].copy_(previous[key])
    model.load_state_dict(state, strict=True)
    return model.to(device), tok


def report(path, frozen, focus=False):
    from .model import load_model
    model = load_model(path)
    sets = {**frozen}
    if focus:
        sets = {"cycle4_external": frozen["cycle4_external"]}
    results = {name: evaluate(rows, model.generate) for name, rows in sets.items()}
    ablation = {}
    if model.plan_mode:
        external = sets["cycle4_external"]
        ablation["direct_code"] = {name: evaluate([r for r in rows if r["task"] == "generate"],
                lambda prompt: model.generate(prompt, use_plan=False))
                for name, rows in sets.items() if name in {"legacy", "cycle4_external"}}
        ablation["chat_without_evidence"] = evaluate([r for r in external if r["task"] == "chat"],
                lambda prompt: model.generate(prompt, use_evidence=False))
    return {"checkpoint_sha256": cycle2.digest_file(path), "plan_mode": model.plan_mode,
            "test_sha256": {name: cycle2.dataset_signature(rows) for name, rows in sets.items()},
            "active": results, "ablation": ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--focus", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=829)
    parser.add_argument("--lr", type=float, default=0.00022)
    args = parser.parse_args()
    if args.evaluate and (args.init or args.out) or not args.evaluate and not (args.init and args.out):
        parser.error("Désigner --evaluate ou la paire --init/--out.")
    if min(args.threads, args.steps, args.interval, args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Hyperparamètres invalides.")
    if sys.platform != "linux":
        parser.error("Le bac VM isolé Linux est requis pour ce cycle.")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé mais indisponible.")
    data, frozen, new = datasets()
    if args.evaluate:
        print(json.dumps(report(args.evaluate, frozen, args.focus), ensure_ascii=False, indent=2))
    else:
        external = [r for key, rows in frozen.items() if key != "legacy" for r in rows]
        cycle2.train(args, data, external, warm_start=warm_start, prepare=prepare, mixture=MIX,
                     replay_weight=lambda row: 3 if row["task"] == "chat" and row["prompt"] in new
                     else 2 if row["prompt"] in new else 1,
                     extra_meta={"parent_sha256": BASELINE, "layout_mode": LAYOUT_MODE,
                                 "plan_mode": PLAN_MODE, "evidence_mode": True,
                                 "test_partitions": {k: cycle2.dataset_signature(v)
                                                     for k,v in frozen.items()}})


if __name__ == "__main__":
    main()
