"""Cycle 6: contrastive first-party curricula and bounded neural plan search."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2, cycle4, cycle5
from .data import evaluate
from .layout import LAYOUT_MODE
from .literals import GENERATION_HEADER
from .plan import PLAN_MODE, _ERRORS

PREVIOUS_DATA = "7cb55f72cecc7fa5d455238060aa3e7896924a789d774ab5da286518d7d84ea1"
MIX = {"generate": 43, "chat": 47, "diagnose": 3, "repair": 3, "explain": 3, "optimize": 1}


def _key(value):
    return hashlib.sha256(("cycle6:" + value).encode()).digest()


def _extend(row):
    if row["task"] == "generate" and not row.get("plan_answer"):
        try:
            from .plan_v2 import from_source_v2
            return {**row, "plan_answer": from_source_v2(row["answer"])}
        except _ERRORS:
            pass
    if row["task"] == "chat":
        from .cycle4_dialogue import ground
        return {**row, "evidence": ground(row["prompt"])}
    return row


def datasets():
    from . import cycle6_construct_data, cycle6_data
    old, frozen, _ = cycle5.datasets()
    if cycle2.dataset_signature(old) != PREVIOUS_DATA:
        raise ValueError("Le corpus gelé du Cycle 5 a changé.")
    novel = [_extend(row) for row in cycle6_data.training_rows()+cycle6_construct_data.training_rows()]
    frozen["cycle6_external"] = cycle6_data.external_rows()
    sources = [old["train"], old["validation"], novel, *frozen.values()]
    for idx, left in enumerate(sources):
        for right in sources[idx + 1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux du Cycle 6 : {key}.")
    def programs(rows):
        return {r["answer"].strip() for r in rows if r["task"] in {"generate", "repair", "optimize"}}
    if programs(frozen["cycle6_external"]) & programs(old["train"]+old["validation"]+novel):
        raise ValueError("Programme de référence du test vu à l’entraînement ou en validation.")
    train = list(old["train"])
    new_validation = []
    for row in novel:
        (new_validation if _key(row["group"])[0] < 42 else train).append(row)
    # Pin a mixture for checkpoint selection: include every contrastive
    # validation example (up to 64 per task) before selecting replay examples.
    valid = [r for r in new_validation + old["validation"] if r["task"] not in {"generate", "chat"}]
    for task in ("generate", "chat"):
        current = sorted((r for r in new_validation if r["task"] == task), key=lambda r: _key(r["prompt"]))[:64]
        if not current:
            raise ValueError(f"Aucun groupe contrastif {task} réservé à la validation.")
        replay = sorted((r for r in old["validation"] if r["task"] == task), key=lambda r: _key(r["prompt"]))
        valid.extend(current + replay[:160 - len(current)])
    return {"train": train, "validation": valid, "test": old["test"]}, frozen, {r["prompt"] for r in novel}


def warm_start(path, expected):
    def load(path_arg, seed, device):
        del seed
        from .model import load_model
        if path_arg != path or cycle2.digest_file(path) != expected:
            raise ValueError("Empreinte du checkpoint natif Cycle 5 différente.")
        model = load_model(path, device)
        if not model.experimental or not model.constrained_plans:
            raise ValueError("Checkpoint natif expérimental Cycle 5 attendu.")
        return model.model, model.tokenizer
    return load


def report(path, frozen, *, baseline=False):
    from .model import load_model
    from .plan_search import search_plan
    from .plan_v2 import lower_plan_v2
    model = load_model(path)
    if not model.experimental or not model.constrained_plans:
        raise ValueError("Checkpoint natif expérimental avec masque attendu.")
    stats = Counter()
    def generate(prompt, use_search=True):
        if prompt.startswith(GENERATION_HEADER):
            budgets = {} if use_search else {"beam_width": 1, "branch_width": 1, "max_forwards": 160}
            result = search_plan(model, prompt, dialect=2, **budgets)
            if use_search:
                for name in ("forwards", "checks", "rejected", "dead_ends", "completed", "budget_exhausted"):
                    stats[name] += int(getattr(result.stats, name))
                stats["calls"] += 1
            return lower_plan_v2(result.plan) if result.plan else ""
        return model.generate(prompt, max_tokens=192 if prompt.startswith("Conversation") else 160,
                              constrain_plan=True)
    partitions = {k: v for k,v in frozen.items() if not baseline or k in {"cycle5_external", "cycle6_external"}}
    active = {k: evaluate(rows, generate) for k, rows in partitions.items()}
    greedy = {k: evaluate([r for r in partitions[k] if r["task"] == "generate"],
                          lambda p: generate(p, use_search=False))
              for k in ("cycle5_external", "cycle6_external")}
    return {"checkpoint_sha256": cycle2.digest_file(path),
            "test_sha256": {k: cycle2.dataset_signature(v) for k, v in partitions.items()},
            "active": active, "ablation_greedy": greedy, "search_budget_stats": dict(stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--parent-sha")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.00019)
    args = parser.parse_args()
    modes = sum((bool(args.evaluate), bool(args.freeze), bool(args.init and args.out)))
    if modes != 1 or bool(args.init) != bool(args.out) or (args.baseline and not args.evaluate):
        parser.error("Désigner --evaluate, --freeze ou --init/--out/--parent-sha.")
    if bool(args.init) != bool(args.parent_sha):
        parser.error("L’empreinte stable du parent est obligatoire pour l’entraînement.")
    if min(args.threads,args.steps,args.interval,args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Hyperparamètres invalides.")
    data, frozen, novel = datasets()
    hashes = {k: cycle2.dataset_signature(v) for k,v in frozen.items()}
    if args.freeze:
        print(json.dumps({"data_sha256": cycle2.dataset_signature(data), "test_sha256": hashes,
                          "counts": {k: dict(Counter(r["task"] for r in v)) for k,v in frozen.items()}},
                         ensure_ascii=False, indent=2))
        return
    if sys.platform != "linux":
        parser.error("Le bac VM isolé Linux est requis pour ce cycle.")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé mais indisponible.")
    if args.evaluate:
        print(json.dumps(report(args.evaluate, frozen, baseline=args.baseline), ensure_ascii=False, indent=2))
    else:
        external = [r for k,v in frozen.items() if k != "legacy" for r in v]
        cycle2.train(args,data,external,warm_start=warm_start(args.init,args.parent_sha),
                     prepare=cycle4.prepare,mixture=MIX,
                     replay_weight=lambda row: 10 if row["prompt"] in novel else 1,
                     extra_meta={"parent_sha256":args.parent_sha,"layout_mode":LAYOUT_MODE,
                                 "plan_mode":PLAN_MODE,"evidence_mode":True,"constrained_plans":True,
                                 "contrastive_curriculum":True,"experimental_search_dialect":2,"test_partitions":hashes})


if __name__=="__main__":
    main()
