"""Export first-party Shion instruction data, with quarantined benchmark groups."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import uvi_engine as U
from shion_native import cycle8, intent_eval, pilot_intent
from shion_native.data import _nodes, _output_from_answer, make_prompt, parse_source, run_pure
from shion_native.pilot_pairs import composed_rows, contrastive_rows

_CODE_TASKS = {"generate", "repair", "optimize"}
_SYSTEM = ("Tu es Shion, assistant UVI. Réponds en français. Utilise @UVI pour les programmes complets. "
           "Ne prétends pas avoir exécuté un code ni vu un fichier absent. Si l’information manque, dis-le.")
_HEADER = re.compile(r"^(Utilisateur|Shion) :(?: ?(.*))?$")
_FENCED = re.compile(r"(?m)^```(?:uvi)?[ \t]*\n(@UVI\n[\s\S]*?)\n```[ \t]*$")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _norm(s):
    return "\n".join(line.rstrip() for line in unicodedata.normalize("NFC", s).strip().splitlines())


def _programs(text):
    text = _norm(text)
    found = {_norm(x) for x in _FENCED.findall(text)}
    if text.startswith("@UVI\n"):
        found.add(text)
    return found


def _texts(row):
    text = _norm(row["prompt"])
    return {_norm(text), _norm(text.partition("\n")[2])}


def _reference_sources(row, *, answer="answer"):
    text = row["prompt"].partition("\n")[2]
    return _programs(text) | _programs(row.get(answer, ""))


def _quarantine(banks, historical):
    fixtures = [f for suite in banks.values() for f in suite]
    held_prompts = {_norm(intent_eval.fixture_prompt(f)) for f in fixtures}
    held_prompts.update(_norm(f["prompt"]) for f in fixtures)
    held_sources = set()
    for fixture in fixtures:
        held_sources.update(_reference_sources(fixture, answer="reference"))
    held_groups = set()
    for rows in historical.values():
        for row in rows:
            held_groups.add(row["group"])
            held_prompts.update(_texts(row))
            held_sources.update(_reference_sources(row))
    return held_groups, held_prompts, held_sources


def _messages(row):
    task = row["task"]
    prompt, answer = row["prompt"], row["answer"].strip()
    if not answer:
        raise ValueError("Réponse cible vide.")
    first, _, rest = prompt.partition("\n")
    if task != "chat":
        expected = make_prompt(task, "").splitlines()[0]
        if first != expected or not rest.strip():
            raise ValueError("Enveloppe d’instruction UVI inconnue.")
        turns = [dict(role="user",content=prompt)]
    else:
        if first != "Conversation" or not rest.endswith("\nShion :"):
            raise ValueError("Enveloppe de dialogue inconnue.")
        rest = rest.removesuffix("\nShion :")
        turns = []
        fenced = False
        for line in rest.splitlines():
            match = None if fenced else _HEADER.fullmatch(line)
            if match:
                role = "user" if match[1] == "Utilisateur" else "assistant"
                if role != ("user" if len(turns)%2==0 else "assistant"):
                    raise ValueError("Historique de dialogue ambigu.")
                turns.append(dict(role=role,content=match[2] or ""))
            elif turns:
                turns[-1]["content"] += "\n" + line
            else:
                raise ValueError("Début de dialogue mal formé.")
            if re.match(r"^`{3}(?:[a-z]*)\s*$",line):
                fenced = not fenced
        if fenced or not turns or turns[-1]["role"]!="user":
            raise ValueError("Tour utilisateur final manquant ou bloc non fermé.")
    if any(not t["content"].strip() for t in turns):
        raise ValueError("Tour de dialogue vide.")
    messages=[dict(role="system",content=_SYSTEM),*turns,dict(role="assistant",content=answer)]
    return dict(task=task, group=row["group"], origin=row.get("origin","first-party-uvi"),
                messages=messages, supervised_message_indices=[len(messages)-1])


def prompt_messages(task, prompt):
    """Build the exact inference turns, without adding a gold reply."""
    return _messages({"task":task,"prompt":prompt,"answer":"placeholder","group":"inference"})["messages"][:-1]


def _trace(source, expected):
    result=run_pure(source)
    if result.trapped is not None or [str(v) for v in result.output] != list(map(str,expected)):
        raise ValueError("Trace UVI de référence non reproductible.")
    return result


def _verify(row):
    task, answer=row["task"], row["answer"]
    source=row["prompt"].partition("\n")[2]
    if task in _CODE_TASKS:
        nodes={type(n).__name__ for n in _nodes(parse_source(answer))}
        if not set(row.get("requires",())) <= nodes:
            raise ValueError("Construction UVI de référence manquante.")
        cases=row.get("behavior_cases",())
        if cases:
            for initializer,case in intent_eval._prepare_cases(cases):
                result=_trace("@UVI\n"+initializer+answer.partition("\n")[2],case["output"])
                values={**case.get("state",{}),**case["inputs"]}
                if any(type(result.variables.get(k)) is not type(v) or result.variables.get(k)!=v
                       for k,v in values.items()):
                    raise ValueError("État final UVI de référence non reproductible.")
        else:
            result=_trace(answer,row["output"])
            if task=="optimize":
                if result.steps>=row["steps"] or any(result.variables.get(k)!=v for k,v in row["state"].items()):
                    raise ValueError("Optimisation UVI de référence non reproductible.")
    elif task=="explain":
        _trace(source,row["output"])
        if _output_from_answer(answer)!=row["output"]:
            raise ValueError("Trace du corrigé d’explication non reproductible.")
    elif task=="diagnose":
        try:
            parse_source(source)
        except U.UVISyntaxError as error:
            if error.diagnostic.to_dict()!=row["diagnostic"]:
                raise ValueError("Diagnostic UVI de référence non reproductible.") from error
        else:
            raise ValueError("Un exemple de diagnostic est désormais accepté.")
    elif task=="chat":
        folded=answer.casefold()
        if (len(answer.split())>120 or
            not all(str(c).casefold() in folded for c in row.get("clues",())) or
            any(str(c).casefold() in folded for c in row.get("forbidden",()))):
            raise ValueError("Contrat de dialogue non reproductible.")
    else:
        raise ValueError(f"Tâche inconnue : {task}")


def build():
    base,historical,_=cycle8.datasets()
    historical = {**historical,"cycle1-test":base["test"]}
    banks=pilot_intent.benchmarks()
    held_groups,held_prompts,held_sources=_quarantine(banks,historical)
    novel=contrastive_rows()+composed_rows()
    novel=[{**row,"origin":"first-party-pilot-contrast"} for row in novel]
    novel_groups={row["group"] for row in novel}
    if novel_groups & {row["group"] for split in ("train","validation") for row in base[split]}:
        raise ValueError("Groupe pilote redéfini dans le corpus historique.")
    raw={name:[*base[name]] for name in ("train","validation")}
    for row in novel:
        where="validation" if int(_hash(row["group"].encode())[:2],16)<44 else "train"
        raw[where].append(row)

    # Quarantine complete groups: neither a near paired exposure nor exact
    # program and prompt transfers silently into either train/validation.
    blocked=set(held_groups)
    for split in raw.values():
        for row in split:
            if _texts(row)&held_prompts or _reference_sources(row)&held_sources:
                blocked.add(row["group"])
    stats=Counter()
    result={}
    seen=set()
    for name in ("validation","train"):
        entries=[]
        for row in raw[name]:
            if row["group"] in blocked:
                stats[f"{name}:quarantine"]+=1
                continue
            if row["prompt"] in seen:
                stats[f"{name}:duplicate"]+=1
                continue
            # Exclude old dialogue whose wording predates factual constraints
            # rather than exporting a contradictory target.
            try:
                _verify(row)
                converted=_messages(row)
            except ValueError:
                if row["group"] in novel_groups:
                    raise
                stats[f"{name}:legacy-nonverified"]+=1
                continue
            entries.append(converted)
            seen.add(row["prompt"])
        result[name]=sorted(entries,key=lambda r:_hash(_json(r).encode()))
    t,v=({r["group"] for r in result[k]} for k in ("train","validation"))
    if not t or not v or t&v or any({"generate","chat"}-{r["task"] for r in rows} for rows in result.values()):
        raise ValueError("Partitions du corpus GPU incomplètes ou non disjointes.")
    signatures={
        "intent":{k:_hash(_json(s).encode()) for k,s in sorted(banks.items())},
        "historical":{k:_hash(_json(s).encode()) for k,s in sorted(historical.items())},
    }
    return result, {"exclusions":dict(stats),"frozen_suite_sha256":signatures}


def export(out):
    data,meta=build()
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(format="shion-gpu-messages-v1",assistant_supervision="final-assistant-only",**meta)
    for name in ("train","validation"):
        content="".join(_json(row)+"\n" for row in data[name]).encode("utf-8")
        (out/f"{name}.jsonl").write_bytes(content)
        spec[name]=dict(rows=len(data[name]),sha256=_hash(content),
                        tasks=dict(Counter(r["task"] for r in data[name])),
                        origins=dict(Counter(r["origin"] for r in data[name])))
    (out/"manifest.json").write_text(_json(spec)+"\n",encoding="utf-8")
    return spec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(export(args.out),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
