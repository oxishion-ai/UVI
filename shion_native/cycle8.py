"""Cycle 8 experiment: first-party counterfactual data and verified fact copying."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

from . import cycle2, cycle4, cycle6, cycle7
from .cycle8_grounding import encode_target, ground_prompt, restore_reply
from .cycle8_literals import STRING_SLOTS, bind_code, encode_code_target
from .data import evaluate
from .layout import LAYOUT_MODE
from .literals import GENERATION_HEADER
from .plan import PLAN_MODE, plan_prompt
from .plan_v2 import from_source_v2, lower_plan_v2

PREVIOUS_DATA = "bfbaeca8d750e3bc0cd1010a939965c8d9351c1f4927adad188bcab27fc89ce2"
MIX = {"generate": 43,"chat":47,"diagnose":3,"repair":3,"explain":3,"optimize":1}


def _key(value):
    return hashlib.sha256(("cycle8:" + value).encode()).digest()


@lru_cache(maxsize=1024)
def _ground(prompt):
    result = ground_prompt(prompt)
    suffix = "Shion :"
    if result.status in {"ambiguous","invalid-envelope-or-open-fence","unsupported-fence"} and prompt.endswith(suffix):
        message = ("Constats : aucun bloc UVI courant unique et vérifiable. "
                   "Pas de résultat d’exécution disponible.\n")
        return replace(result,prompt=prompt.removesuffix(suffix)+message+suffix)
    return result


def prepare(row, use_slots=True):
    if row["task"] == "generate" and row.get("plan_answer"):
        prompt,nums,strings = bind_code(row["prompt"],numbers=use_slots)
        return {**row,"prompt":plan_prompt(prompt),
                "answer":encode_code_target(row["plan_answer"],nums,strings)}
    if row["task"] == "chat":
        facts = _ground(row["prompt"])
        return {**row,"prompt":facts.prompt,"answer":encode_target(row["answer"],facts)}
    return cycle4.prepare(row,use_slots=use_slots)


def datasets():
    from . import cycle8_data
    old,frozen,_ = cycle7.datasets()
    if cycle2.dataset_signature(old) != PREVIOUS_DATA:
        raise ValueError("Le corpus gelé du Cycle 7 a changé.")
    novel = [cycle6._extend(row) if row["task"] != "chat" else row for row in cycle8_data.training_rows()]
    frozen["cycle8_external"] = cycle8_data.external_rows()
    sources = [old["train"],old["validation"],novel,*frozen.values()]
    for idx,left in enumerate(sources):
        for right in sources[idx+1:]:
            for key in ("group","prompt"):
                if not {r[key] for r in left}.isdisjoint(r[key] for r in right):
                    raise ValueError(f"Fuite entre jeux du Cycle 8 : {key}.")
    def programs(rows):
        return {r["answer"].strip() for r in rows if r["task"] in {"generate","repair","optimize"}}
    if programs(frozen["cycle8_external"]) & programs(old["train"]+old["validation"]+novel):
        raise ValueError("Programme de test vu en entraînement ou en validation.")
    for row in frozen["cycle8_external"]:
        if row["task"] == "generate":
            from_source_v2(row["answer"])
    train,new_validation=list(old["train"]),[]
    for row in novel:
        (new_validation if _key(row["group"])[0] < 43 else train).append(row)
    valid=[r for r in new_validation+old["validation"] if r["task"] not in {"generate","chat"}]
    for task in ("generate","chat"):
        current=sorted((r for r in new_validation if r["task"]==task),key=lambda r:_key(r["prompt"]))[:72]
        if not current:
            raise ValueError(f"Aucun groupe {task} réservé à la validation.")
        replay=sorted((r for r in old["validation"] if r["task"]==task),key=lambda r:_key(r["prompt"]))
        valid.extend(current+replay[:160-len(current)])
    return {"train":train,"validation":valid,"test":old["test"]},frozen,{r["prompt"] for r in novel}


def warm_start(path,expected):
    def load(path_arg,seed,device):
        import torch
        from .model import Decoder,Tokenizer,load_model
        if path_arg != path or cycle2.digest_file(path) != expected:
            raise ValueError("Empreinte de la graine native Cycle 6 différente.")
        parent=load_model(path)
        if not parent.experimental or not parent.constrained_plans:
            raise ValueError("Checkpoint natif expérimental Cycle 7 attendu.")
        new_pieces = [marker.encode() for slot in (*STRING_SLOTS,*(f"FACTREF{i:02d}" for i in range(12)))
                      for marker in (slot," "+slot)]
        pieces=tuple(dict.fromkeys([*parent.tokenizer.pieces,*new_pieces]))
        tokenizer=Tokenizer(pieces)
        torch.manual_seed(seed)
        model=Decoder(replace(parent.model.cfg,vocab=len(tokenizer)))
        previous=parent.model.state_dict()
        state=model.state_dict()
        with torch.no_grad():
            state["tokens.weight"][:len(parent.tokenizer)].copy_(previous["tokens.weight"])
            for p in pieces[len(parent.tokenizer.pieces):]:
                state["tokens.weight"][tokenizer.lookup[p]].copy_(
                    previous["tokens.weight"][parent.tokenizer.encode(p.decode())].mean(dim=0))
            for key in previous.keys()-{"tokens.weight"}:
                state[key].copy_(previous[key])
        model.load_state_dict(state,strict=True)
        return model.to(device),tokenizer
    return load


def report(path,frozen,*,baseline=False,cache_path=None):
    from .model import load_model
    from .cycle7_decode import search_admitted_plan
    from .cycle8_decode import search_grounded_plan
    model=load_model(path)
    if not model.experimental or not model.constrained_plans:
        raise ValueError("Checkpoint natif expérimental attendu.")
    stats=Counter()
    def generate(prompt,grounded=True,count=True):
        if prompt.startswith(GENERATION_HEADER):
            r=(search_grounded_plan if grounded else search_admitted_plan)(model,prompt)
            if count:
                stats["code_calls"]+=1
                stats["vm_executed"]+=r.admission.executed
                stats["vm_admitted"]+=r.admission.admitted
            return lower_plan_v2(r.plan) if r.plan else ""
        if grounded and prompt.startswith("Conversation"):
            facts=_ground(prompt)
            output=model.generate(facts.prompt,use_evidence=False,max_tokens=192)
            restored=restore_reply(output,facts)
            if count:
                stats["dialogue_calls"]+=1
                stats["dialogue_with_facts"]+=bool(facts.slots)
                stats["dialogue_unbound_refs"]+=restored is None
            return restored or ""
        return model.generate(prompt,max_tokens=192 if prompt.startswith("Conversation") else 160,
                              constrain_plan=True)
    paired=("cycle5_external","cycle7_external","cycle8_external")
    partitions={k:v for k,v in frozen.items() if not baseline or k in paired}
    hashes={k:cycle2.dataset_signature(v) for k,v in partitions.items()}
    sha=cycle2.digest_file(path)
    identity={"format":"cycle8-evaluation-v1","baseline":baseline,"checkpoint_sha256":sha,
              "test_sha256":hashes}
    cache={"identity":identity,"runs":{}}
    if cache_path is not None and cache_path.is_file():
        cache=json.loads(cache_path.read_text(encoding="utf-8"))
        if cache["identity"]!=identity:
            raise ValueError("Cache d’évaluation non compatible avec le checkpoint et les jeux.")
    def cached(key, rows, *, grounded, count):
        stats.clear()
        if key not in cache["runs"]:
            result=evaluate(rows,lambda p:generate(p,grounded=grounded,count=count))
            cache["runs"][key]={"result":result,"stats":dict(stats)}
            if cache_path is not None:
                pending=cache_path.with_suffix(".pending")
                pending.write_text(json.dumps(cache,ensure_ascii=False),encoding="utf-8")
                pending.replace(cache_path)
        return cache["runs"][key]
    active={}
    aggregate=Counter()
    for k,rows in partitions.items():
        record=cached("active:"+k,rows,grounded=not baseline,count=True)
        active[k]=record["result"]
        aggregate.update(record["stats"])
    ablation={} if baseline else {
        k:cached("ablation:"+k,[r for r in partitions[k] if r["task"] in {"generate","chat"}],
                 grounded=False,count=False)["result"]
        for k in ("cycle5_external","cycle8_external")}
    return {"checkpoint_sha256":sha,"test_sha256":hashes,
            "active":active,"ablation_no_copy_grounding":ablation,"stats":dict(aggregate)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--parent-sha")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--evaluate",type=Path)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--eval-cache",type=Path)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=7)
    parser.add_argument("--steps",type=int,default=660)
    parser.add_argument("--interval",type=int,default=165)
    parser.add_argument("--resume-every",type=int,default=55)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--seed",type=int,default=1228)
    parser.add_argument("--lr",type=float,default=0.00019)
    args=parser.parse_args()
    modes=sum((bool(args.evaluate),bool(args.freeze),bool(args.init and args.out)))
    if modes!=1 or bool(args.init)!=bool(args.out) or ((args.baseline or args.eval_cache) and not args.evaluate):
        parser.error("Désigner --evaluate, --freeze ou --init/--out/--parent-sha.")
    if bool(args.init)!=bool(args.parent_sha):
        parser.error("Empreinte stable du parent obligatoire.")
    if min(args.threads,args.steps,args.interval,args.batch,args.resume_every)<1 or not 0<args.lr<1:
        parser.error("Hyperparamètres invalides.")
    data,frozen,novel=datasets()
    hashes={k:cycle2.dataset_signature(v) for k,v in frozen.items()}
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
        print(json.dumps(report(args.evaluate,frozen,baseline=args.baseline,cache_path=args.eval_cache),ensure_ascii=False,indent=2))
    else:
        external=[r for k,v in frozen.items() if k!="legacy" for r in v]
        from .train import pack
        model_start=warm_start(args.init,args.parent_sha)
        context=[]
        def start(path,seed,device):
            model,tokenizer=model_start(path,seed,device)
            context[:]=[tokenizer,model.cfg.context]
            return model,tokenizer
        def bounded_prepare(row,use_slots=True):
            candidate=prepare(row,use_slots)
            if row["task"]=="chat" and pack(candidate,*context) is None:
                # The raw response stays authoritative; omit optional evidence
                # rather than truncating the supplied script or target.
                return row
            return candidate
        cycle2.train(args,data,external,warm_start=start,
                     prepare=bounded_prepare,mixture=MIX,
                     replay_weight=lambda row:14 if row["prompt"] in novel else 1,
                     extra_meta={"parent_sha256":args.parent_sha,"layout_mode":LAYOUT_MODE,
                                 "plan_mode":PLAN_MODE,"evidence_mode":True,"constrained_plans":True,
                                 "experimental_search_dialect":2,"experiment_vm_admission":True,
                                 "experiment_fact_copying":True,"resume_every":args.resume_every,
                                 "test_partitions":hashes})


if __name__=="__main__":
    main()
