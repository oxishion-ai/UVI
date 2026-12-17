"""Opt-in contrastive UVI data with VM witnesses and grouped validation (no evaluation cases)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from shion_native import cycle8, intent_eval, pilot_intent
from shion_native.data import make_prompt, run_pure
from .corpus import _hash, _json, _messages, _quarantine, _reference_sources, _texts, _verify

ORIGIN = "first-party-contrast-scope-v1"
SCENARIOS = (
    "inventaire de la cantine", "carnet de bus", "station météo", "journal de pêche",
    "suivi d'arrosage", "planning d'atelier", "compteur de vélo", "registre du cinéma",
    "suivi de tournage", "gestion du marché", "journal du refuge", "caisse du musée",
    "suivi de la pépinière", "registre des radios", "journal du laboratoire", "tournoi scolaire",
)
NAMES = (
    ("avance", "appoint", "longueur"), ("elan", "credit", "manches"),
    ("repere", "surplus", "duree"), ("pointage", "hausse", "passages"),
)
VALIDATION_SCENARIOS = frozenset({3, 10, 15})


def _code(group, dimension, text, body, requires, cases):
    return {"task": "generate", "group": group, "contrast": dimension, "origin": ORIGIN,
            "prompt": make_prompt("generate", text), "answer": "@UVI\n"+body,
            "requires": requires, "behavior_cases": cases}


def _chat(group, text, value):
    return {"task": "chat", "group": group, "contrast": "trace-evidence", "origin": ORIGIN,
            "prompt": make_prompt("chat", text), "answer": value}


def _case(inputs, values, state=None):
    return {"inputs":inputs, "output":[str(v) for v in values], "state":state or {}}


def _alternative_witness(row, other):
    if row["task"] == "chat":
        # The grounded variant is already verified against the VM when created.
        # An abstention and an observed trace have opposite admissibility.
        return row["answer"] != other["answer"]
    for declarations, case in intent_eval._prepare_cases(row["behavior_cases"]):
        result = run_pure("@UVI\n"+declarations+other["answer"].partition("\n")[2])
        if result.trapped is not None or [str(x) for x in result.output] != case["output"]:
            return True
        if any(type(result.variables.get(k)) is not type(v) or result.variables.get(k)!=v
               for k,v in {**case["state"],**case["inputs"]}.items()):
            return True
    return False


def pair_groups():
    for i, site in enumerate(SCENARIOS):
        a,b,n=NAMES[i%len(NAMES)]
        # Vary both situations and structure. The two forms of a single group
        # stay together; validation uses a reserved set of scenarios, not a row shuffle.
        prefix=f"contrast-scope-v1:{i:02d}"
        split="validation" if i in VALIDATION_SCENARIOS else "train"
        base=f"Dans le {site}, les entiers {a}, {b} et {n} sont fournis, et restent inchangés. "
        lead=f"compte = {a}\n% {n} ->\n    compte = compte + {b}"
        variants = (
            ("à chaque tour, après l'addition, et jamais après la boucle", lead+"\n    ! compte"),
            ("une seule fois après la boucle, sans affichage pendant les tours", lead+"\n! compte"),
        )
        samples = ((7+i,2+i%4,0),(3-i,-2,1),(i+1,3,3))
        rows=[]
        for j,(when,source) in enumerate(variants):
            text=base+f"Partir de {a}. Avec une boucle fixe de {n} tours, ajouter {b} à un cumul. Afficher le cumul {when}."
            results=[]
            for x,y,z in samples:
                trace=[x+k*y for k in range(1,z+1)] if j==0 else [x+z*y]
                results.append(_case({a:x,b:y,n:z},trace,{"compte":x+z*y}))
            rows.append(_code(prefix+":scope","scope",text,source,["ForNode"],results))
        yield split, rows

        value=43+i*7
        case_data=((-7-i,0),(0,0),(21-i,3))
        rows=[]
        for sign,action in (("+","additionne"),("-","soustrais")):
            op=(lambda x,y:x+y) if sign=="+" else (lambda x,y:x-y)
            text=(f"Pour le {site}, {a} et {b} sont des entrées en lecture seule. Définis la fonction "
                  f"mesure(x, y) : {action} y à x et renvoie le résultat sans rien afficher dans la fonction. "
                  f"Appelle-la avec {a} et {b}, affiche le résultat puis la valeur initiale de {a}.")
            source=(f"DEF mesure(x, y) ->\n    _retour = x {sign} y\n"
                    f"CALL mesure({a}, {b}) -> note\n! note\n! {a}")
            rows.append(_code(prefix+":return","return-sign",text,source,["DefNode","CallNode"],
                       [_case({a:x,b:y},[op(x,y),x],{"note":op(x,y)}) for x,y in case_data]))
        yield split,rows

        rows=[]
        for word,operator in (("avant et non à partir de","<"),("à partir de et non avant",">=")):
            text=(f"Dans le {site}, l'entier {a} est fourni. Avec une condition, affiche « matin » "
                  f"{word} {value}. Dans le cas contraire affiche « soir ». Conserve {a}.")
            source=f'~ {a} {operator} {value} ->\n    ! "matin"\n|| ->\n    ! "soir"'
            f=(lambda x: x<value) if operator=="<" else (lambda x:x>=value)
            rows.append(_code(prefix+":threshold","threshold-tie",text,source,["IfNode"],
                       [_case({a:x},["matin" if f(x) else "soir"]) for x in (value-1,value,value+1)]))
        yield split,rows

        question=(f"Le relevé ancien du {site} indiquait {value}. Que produit le script UVI courant ? "
                  "Réponds uniquement par la sortie exacte, ou indique en une phrase ce qui manque.")
        code=f"@UVI\n{a} = {value}\n% 2 ->\n    {a} = {a} - {2+i%5}\n! {a}"
        expected=str(value-2*(2+i%5))
        evidence=run_pure(code)
        if evidence.trapped is not None or list(map(str,evidence.output)) != [expected]:
            raise ValueError("Écart de preuve VM dans le dialogue.")
        fence="`"*3
        yield split,[
            _chat(prefix+":chat",question+f"\n{fence}uvi\n{code}\n{fence}",expected),
            _chat(prefix+":chat",question,"Il me manque le script courant pour vérifier la sortie."),
        ]


def build():
    base,historical,_=cycle8.datasets()
    h={**historical,"cycle1-test":base["test"]}
    bank=pilot_intent.benchmarks()
    blocked_groups,blocked_prompts,blocked_sources=_quarantine(bank,h)
    sft={"train":[],"validation":[]}
    preferences={"train":[],"validation":[]}
    seen_groups=set()
    seen_prompts=set()
    verification=Counter()
    for split,pair in pair_groups():
        group=pair[0]["group"]
        if group in blocked_groups or group in seen_groups or len(pair)!=2 or pair[1]["group"]!=group:
            raise ValueError("Collision ou paire incomplète.")
        seen_groups.add(group)
        for row,other in (pair,pair[::-1]):
            if (row["prompt"] in seen_prompts or _texts(row)&blocked_prompts or
                _reference_sources(row)&blocked_sources):
                raise ValueError("Fuite de consigne ou de référence.")
            seen_prompts.add(row["prompt"])
            _verify(row)
            if not _alternative_witness(row,other):
                raise ValueError("Le mauvais côté est indiscernable pour le comportement.")
            transformed=_messages(row)
            sft[split].append(transformed)
            preferences[split].append({
                "group":group,"task":row["task"],"contrast":row["contrast"],
                "prompt":transformed["messages"][:-1],"chosen":row["answer"],
                "rejected":other["answer"],
            })
            verification[row["contrast"]]+=1
    return sft,preferences,{
        "frozen_suite_sha256":{k:_hash(_json(v).encode()) for k,v in bank.items()},
        "verified_examples":dict(verification),
        "partition_policy":"whole-scenario-held-out",
    }


def export(path):
    sft, prefs, stats=build()
    path.mkdir(parents=True,exist_ok=False)
    manifest={"format":"shion-gpu-messages-v1","assistant_supervision":"final-assistant-only",**stats}
    for split in sft:
        for name,rows in ((split,sft[split]),("preferences-"+split,prefs[split])):
            raw="".join(_json(row)+"\n" for row in rows).encode()
            (path/f"{name}.jsonl").write_bytes(raw)
            manifest[name]={"rows":len(rows),"sha256":_hash(raw)}
    (path/"manifest.json").write_text(_json(manifest)+"\n",encoding="utf-8")
    return manifest


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    print(json.dumps(export(cli.parse_args().out),ensure_ascii=False,indent=2))
