"""Cycle 7 experiment: resumable native training and VM-checked code admission."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2, cycle4, cycle6
from .data import evaluate
from .layout import LAYOUT_MODE
from .literals import GENERATION_HEADER
from .plan import PLAN_MODE
from .plan_v2 import from_source_v2, lower_plan_v2

PREVIOUS_DATA = "bf9be26e149cf0357f77cb782ef854b504a39d590ea1deb23f03d7a84afc59d2"
MIX = {"generate": 41, "chat": 49, "diagnose": 3, "repair": 3, "explain": 3, "optimize": 1}


def _key(value):
    return hashlib.sha256(("cycle7:" + value).encode()).digest()


def datasets():
    from . import cycle7_data
    old, frozen, _ = cycle6.datasets()
    if cycle2.dataset_signature(old) != PREVIOUS_DATA:
        raise ValueError("Le corpus gelé du Cycle 6 a changé.")
    novel = [cycle6._extend(row) for row in cycle7_data.training_rows()]
    frozen["cycle7_external"] = cycle7_data.external_rows()
    sources = [old["train"], old["validation"], novel, *frozen.values()]
    for idx, left in enumerate(sources):
        for right in sources[idx + 1:]:
            for key in ("group", "prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux du Cycle 7 : {key}.")
    def programs(rows):
        return {r["answer"].strip() for r in rows if r["task"] in {"generate","repair","optimize"}}
    if programs(frozen["cycle7_external"]) & programs(old["train"]+old["validation"]+novel):
        raise ValueError("Programme de test déjà vu en entraînement ou en validation.")
    for row in frozen["cycle7_external"]:
        if row["task"] == "generate":
            from_source_v2(row["answer"])
    train, new_validation = list(old["train"]), []
    for row in novel:
        (new_validation if _key(row["group"])[0] < 47 else train).append(row)
    valid = [r for r in new_validation+old["validation"] if r["task"] not in {"generate","chat"}]
    for task in ("generate", "chat"):
        current = sorted((r for r in new_validation if r["task"] == task), key=lambda r: _key(r["prompt"]))[:64]
        if not current:
            raise ValueError(f"Aucun groupe {task} réservé à la validation.")
        replay = sorted((r for r in old["validation"] if r["task"] == task), key=lambda r: _key(r["prompt"]))
        valid.extend(current+replay[:160-len(current)])
    return {"train":train,"validation":valid,"test":old["test"]},frozen,{r["prompt"] for r in novel}


def warm_start(path, expected):
    def load(path_arg, seed, device):
        del seed
        from .model import load_model
        if path_arg != path or cycle2.digest_file(path) != expected:
            raise ValueError("Empreinte du checkpoint natif Cycle 6 différente.")
        model = load_model(path,device)
        if not model.experimental or not model.constrained_plans:
            raise ValueError("Checkpoint natif expérimental Cycle 6 attendu.")
        return model.model,model.tokenizer
    return load


def report(path, frozen, *, baseline=False):
    from .model import load_model
    from .cycle7_decode import search_admitted_plan
    from .plan_search import search_plan
    model = load_model(path)
    if not model.experimental or not model.constrained_plans:
        raise ValueError("Checkpoint natif expérimental attendu.")
    stats = Counter()
    def generate(prompt, admit=True):
        if prompt.startswith(GENERATION_HEADER):
            result = search_admitted_plan(model, prompt) if admit else search_plan(model,prompt,dialect=2)
            if admit:
                for name in result.admission.__dataclass_fields__:
                    stats[name] += int(getattr(result.admission,name))
                stats["calls"] += 1
            return lower_plan_v2(result.plan) if result.plan else ""
        return model.generate(prompt,max_tokens=192 if prompt.startswith("Conversation") else 160,
                              constrain_plan=True)
    paired = ("cycle5_external","cycle6_external","cycle7_external")
    partitions = {k:v for k,v in frozen.items() if not baseline or k in paired}
    active = {k:evaluate(rows,generate) for k,rows in partitions.items()}
    ablation = {k:evaluate([r for r in partitions[k] if r["task"]=="generate"],
                          lambda p:generate(p,admit=False)) for k in paired}
    return {"checkpoint_sha256":cycle2.digest_file(path),
            "test_sha256":{k:cycle2.dataset_signature(v) for k,v in partitions.items()},
            "active":active,"ablation_no_admission":ablation,"admission_stats":dict(stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--parent-sha")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--evaluate",type=Path)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=7)
    parser.add_argument("--steps",type=int,default=660)
    parser.add_argument("--interval",type=int,default=165)
    parser.add_argument("--resume-every",type=int,default=55)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--seed",type=int,default=1111)
    parser.add_argument("--lr",type=float,default=0.00016)
    args = parser.parse_args()
    modes = sum((bool(args.evaluate),bool(args.freeze),bool(args.init and args.out)))
    if modes != 1 or bool(args.init)!=bool(args.out) or (args.baseline and not args.evaluate):
        parser.error("Désigner --evaluate, --freeze ou --init/--out/--parent-sha.")
    if bool(args.init) != bool(args.parent_sha):
        parser.error("Empreinte stable du parent obligatoire.")
    if min(args.threads,args.steps,args.interval,args.batch,args.resume_every)<1 or not 0<args.lr<1:
        parser.error("Hyperparamètres invalides.")
    data,frozen,novel = datasets()
    hashes = {k:cycle2.dataset_signature(v) for k,v in frozen.items()}
    if args.freeze:
        print(json.dumps({"data_sha256":cycle2.dataset_signature(data),"test_sha256":hashes,
                          "counts":{k:dict(Counter(r["task"] for r in v)) for k,v in frozen.items()}},
                         ensure_ascii=False,indent=2))
        return
    if sys.platform!="linux":
        parser.error("Le bac VM isolé Linux est requis.")
    if args.device=="cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé mais indisponible.")
    if args.evaluate:
        print(json.dumps(report(args.evaluate,frozen,baseline=args.baseline),ensure_ascii=False,indent=2))
    else:
        external = [r for k,v in frozen.items() if k!="legacy" for r in v]
        cycle2.train(args,data,external,warm_start=warm_start(args.init,args.parent_sha),
                     prepare=cycle4.prepare,mixture=MIX,
                     replay_weight=lambda row:14 if row["prompt"] in novel else 1,
                     extra_meta={"parent_sha256":args.parent_sha,"layout_mode":LAYOUT_MODE,
                                 "plan_mode":PLAN_MODE,"evidence_mode":True,"constrained_plans":True,
                                 "experimental_search_dialect":2,"experiment_vm_admission":True,
                                 "resume_every":args.resume_every,"test_partitions":hashes})


if __name__=="__main__":
    main()
