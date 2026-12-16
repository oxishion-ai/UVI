"""Cycle 5: genuine parse-as-you-generate and broader native UVI supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2, cycle4
from .data import evaluate
from .layout import LAYOUT_MODE
from .plan import PLAN_MODE, _ERRORS, from_source

BASELINE = "da0c3abb3bd1dc801082da77a897c6c461c697873a8c3ff29a2a5eedb543e06a"
PREVIOUS_DATA = "c1bd56e9c0d1ae69649cdfa605917627b1c67bdaa1a86b579a8a858166c4ce8c"
MIX = {"generate": 43, "chat": 39, "diagnose": 5, "repair": 5, "explain": 6, "optimize": 2}


def datasets():
    from . import cycle5_data
    old, frozen, _ = cycle4.datasets()
    if cycle2.dataset_signature(old) != PREVIOUS_DATA:
        raise ValueError("Le corpus du Cycle 4 a changé.")
    plan = []
    for row in cycle5_data.training_rows():
        if row["task"] == "generate" and not row.get("plan_answer"):
            try:
                row = {**row, "plan_answer": from_source(row["answer"])}
            except _ERRORS:
                pass  # The direct code decoder still learns these valid constructions.
        plan.append(row)
    frozen["cycle5_external"] = cycle5_data.external_rows()
    sources = [old["train"], old["validation"], plan, *frozen.values()]
    for idx, left in enumerate(sources):
        for right in sources[idx + 1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux du Cycle 5 : {key}.")
    data = {k: list(v) for k, v in old.items()}
    for row in plan:
        digest = hashlib.sha256(("cycle5-group:" + row["group"]).encode()).digest()
        data["validation" if digest[0] < 30 else "train"].append(row)
    return data, frozen, {r["prompt"] for r in plan}


def warm_start(path, seed, device):
    del seed
    from .model import load_model
    if cycle2.digest_file(path) != BASELINE:
        raise ValueError("Le Cycle 5 exige le checkpoint natif mesuré du Cycle 4.")
    model = load_model(path, device)
    if model.experimental is not True:
        raise ValueError("Shion doit rester expérimental.")
    return model.model, model.tokenizer


def report(path, frozen, *, baseline=False):
    from .model import load_model
    model = load_model(path)
    if not model.experimental or model.plan_mode != PLAN_MODE:
        raise ValueError("Checkpoint natif expérimental avec dialecte plan attendu.")
    if baseline:
        partitions = {"cycle5_external": frozen["cycle5_external"]}
    else:
        partitions = frozen
    def generate(prompt):
        # Longer dialogue budget for libre-form multi-turn cases; matched for all runs.
        return model.generate(prompt, max_tokens=192 if prompt.startswith("Conversation") else 160,
                              constrain_plan=True)
    active = {name: evaluate(rows, generate) for name, rows in partitions.items()}
    ablation = evaluate([r for r in frozen["cycle5_external"] if r["task"] == "generate"],
                       lambda p: model.generate(p, constrain_plan=False))
    return {"checkpoint_sha256": cycle2.digest_file(path),
            "test_sha256": {name: cycle2.dataset_signature(rows) for name, rows in partitions.items()},
            "active": active, "ablation_unconstrained": ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--interval", type=int, default=180)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=924)
    parser.add_argument("--lr", type=float, default=0.00022)
    args = parser.parse_args()
    modes = sum((bool(args.evaluate), bool(args.freeze), bool(args.init and args.out)))
    if modes != 1 or bool(args.init) != bool(args.out) or (args.baseline and not args.evaluate):
        parser.error("Désigner --evaluate, --freeze ou la paire --init/--out.")
    if min(args.threads, args.steps, args.interval, args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Hyperparamètres invalides.")
    data, frozen, new = datasets()
    hashes = {k: cycle2.dataset_signature(v) for k, v in frozen.items()}
    if args.freeze:
        from collections import Counter
        print(json.dumps({"data_sha256": cycle2.dataset_signature(data), "test_sha256": hashes,
                          "counts": {k: dict(Counter(r["task"] for r in v)) for k, v in frozen.items()}},
                         ensure_ascii=False, indent=2))
        return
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
    if args.evaluate:
        print(json.dumps(report(args.evaluate, frozen, baseline=args.baseline), ensure_ascii=False, indent=2))
    else:
        external = [r for key, rows in frozen.items() if key != "legacy" for r in rows]
        cycle2.train(args, data, external, warm_start=warm_start, prepare=cycle4.prepare,
                     mixture=MIX, replay_weight=lambda row: 6 if row["prompt"] in new else 1,
                     extra_meta={"parent_sha256": BASELINE, "layout_mode": LAYOUT_MODE,
                                 "plan_mode": PLAN_MODE, "evidence_mode": True, "constrained_plans": True,
                                 "test_partitions": hashes})


if __name__ == "__main__":
    main()
