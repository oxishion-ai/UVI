"""Opt-in first-party behavioral contracts. No fixtures enter model prompts.

Intent here means agreement on bounded counterexamples, required final state
and AST constructs, not a proof of equivalence or a human dialogue rating.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import re
import sys
import unicodedata

import uvi_engine as U

from .data import _code, _dump, _nodes, _safe, make_prompt, parse_source
from .sandbox import run_isolated

_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}\Z")
_ERRORS = (ValueError, SyntaxError, U.BytecodeError, RecursionError, OverflowError)


def _literal(value):
    if type(value) is int and abs(value) <= 10000:
        return str(value)
    if type(value) is bool:
        return "True" if value else "False"
    if (type(value) is str and len(value) <= 80 and all(ord(ch) >= 32 for ch in value)
            and not any(ch in value for ch in "{}")):
        return json.dumps(value, ensure_ascii=False)
    raise ValueError("Valeur de cas non autorisée.")


def _prepare_cases(cases):
    if not 2 <= len(cases) <= 8:
        raise ValueError("Chaque contrat exige 2 à 8 contre-exemples.")
    injections, signatures = [], set()
    for case in cases:
        fields = case["inputs"]
        if not fields or any(not _IDENT.fullmatch(key) for key in fields):
            raise ValueError("Entrées de cas mal formées.")
        if _dump(fields) in signatures:
            raise ValueError("Entrées dupliquées dans un contrat.")
        signatures.add(_dump(fields))
        initializer = "".join(f"{key} = {_literal(value)}\n" for key,value in sorted(fields.items()))
        injections.append((initializer,case))
    return injections


def behavior(source, cases, *, requires=()):
    inputs = _prepare_cases(cases)
    score = {"parser_valid": False, "capability_free": False, "executed": 0, "intent_cases": 0,
             "cases": len(inputs), "intent": False, "failures": {}}
    try:
        source = _code(source)
        nodes = parse_source(source)
        score["parser_valid"] = True
        score["capability_free"] = _safe(nodes)
        if not score["capability_free"]:
            return score
    except _ERRORS:
        return score
    shape = set(requires) <= {type(n).__name__ for n in _nodes(nodes)}
    failures = Counter()
    for initializer,case in inputs:
        try:
            actual = run_isolated("@UVI\n" + initializer + source.partition("\n")[2])
        except _ERRORS:
            failures["vm_refused"] += 1
            continue
        if actual.trapped is not None:
            failures["vm_trapped"] += 1
            continue
        score["executed"] += 1
        state = case.get("state", {})
        trace_matches = actual.output == case["output"]
        state_matches = all(
            key in actual.variables and _dump(actual.variables[key]) == _dump(expected)
            for key, expected in {**state, **case["inputs"]}.items()
        )
        for cause, ok in (("shape", shape), ("trace", trace_matches), ("state", state_matches)):
            if not ok:
                failures[cause] += 1
        score["intent_cases"] += shape and trace_matches and state_matches
    score["failures"] = dict(failures)
    score["intent"] = score["intent_cases"] == len(inputs)
    return score


def _fold(text):
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(ch)).replace("’", "'")


def dialogue(text, *, required, forbidden=(), max_words=45, full=()):
    # Explicit fixture patterns, not similarity to a canonical target.
    text = _fold(text.strip())
    hits = [any(re.search(pattern, text) for pattern in choices) for choices in required]
    wrong = sum(bool(re.search(pattern,text)) for pattern in forbidden)
    words = len(re.findall(r"\b[\w]+\b",text))
    concise = 0 < words <= max_words
    factual = bool(required) and all(hits) and not wrong and (
        not full or any(re.fullmatch(pattern,text) for pattern in full)
    )
    return {"facts_hit":sum(hits),"facts":len(required),"contradictions":wrong,
            "words":words,"concise":concise,"factual":factual,"passes":factual and concise}


def suites():
    return (
        {"id":"signed-adjustment", "task":"generate",
         "prompt":'Les entiers "valeur" et "seuil" sont déjà fournis par le banc (ils doivent conserver leur valeur en sortie). Si valeur est au moins seuil, affiche valeur moins seuil ; sinon affiche valeur plus seuil. Utilise une condition.',
         "reference":"@UVI\n~ valeur >= seuil ->\n    ! valeur - seuil\n|| ->\n    ! valeur + seuil",
         "requires":["IfNode"],"cases":[
             {"inputs":{"valeur":12,"seuil":9},"output":["3"],"state":{"valeur":12,"seuil":9}},
             {"inputs":{"valeur":5,"seuil":10},"output":["15"],"state":{"valeur":5,"seuil":10}},
             {"inputs":{"valeur":8,"seuil":8},"output":["0"],"state":{"valeur":8,"seuil":8}},
             {"inputs":{"valeur":-8,"seuil":-2},"output":["-10"],"state":{"valeur":-8,"seuil":-2}},
         ]},
        {"id":"bounded-accumulator","task":"generate",
         "prompt":'Les entrées "debut", "ajout" et "tours" existent déjà (ils doivent conserver leur valeur en sortie). Avec une boucle fixe, additionne ajout à debut tours fois et affiche le total. Affiche uniquement ce total.',
         "reference":"@UVI\ntotal = debut\n% tours ->\n    total = total + ajout\n! total",
         "requires":["ForNode"],"cases":[
             {"inputs":{"debut":2,"ajout":4,"tours":3},"output":["14"]},
             {"inputs":{"debut":7,"ajout":-2,"tours":2},"output":["3"]},
             {"inputs":{"debut":-4,"ajout":6,"tours":0},"output":["-4"]},
         ]},
        {"id":"ordered-countdown","task":"generate",
         "prompt":"L'entier compteur est fourni et doit conserver sa valeur finale d'origine. Avec une boucle tant que, affiche les entiers de compteur à 1 en ordre décroissant ; si compteur est négatif ou nul, n'affiche rien.",
         "reference":"@UVI\nc = compteur\n%% c > 0 ->\n    ! c\n    c = c - 1",
         "requires":["WhileNode"],"cases":[
             {"inputs":{"compteur":3},"output":["3","2","1"]},
             {"inputs":{"compteur":1},"output":["1"]},
             {"inputs":{"compteur":0},"output":[]},
             {"inputs":{"compteur":-2},"output":[]},
         ]},
        {"id":"typed-state","task":"generate",
         "prompt":"L'entier valeur est fourni. Garde sa valeur finale inchangée. Si valeur vaut zéro, affecte le texte \"0\" à resultat ; sinon affecte à resultat la valeur numérique de valeur. Affiche resultat.",
         "reference":'@UVI\n~ valeur == 0 ->\n    resultat = "0"\n|| ->\n    resultat = valeur\n! resultat',
         "requires":["IfNode"],"cases":[
             {"inputs":{"valeur":0},"output":["0"],"state":{"resultat":"0"}},
             {"inputs":{"valeur":3},"output":["3"],"state":{"resultat":3}},
             {"inputs":{"valeur":-8},"output":["-8"],"state":{"resultat":-8}},
         ]},
        {"id":"indexing","task":"chat","prompt":"Le premier élément d’un tableau UVI a quel indice ? Réponds brièvement.",
         "reference":"Le premier élément a l’indice 0.",
         "required":[[r"\bindice (?:est )?(?:0|zero)\b",r"\bcommence(?:nt)? a (?:0|zero)\b",r"^(?:0|zero)[.]?$"]],
         "forbidden":[r"\bindice (?:est )?(?:1|un)\b",r"\bpas (?:l')?indice (?:0|zero)\b"],
         "full":[r"(?:le premier element a l'indice |l'indice (?:du premier element )?est |indice )?(?:0|zero)[.!]?"]},
        {"id":"admin-permissions","task":"chat","prompt":"@admin permet-il d’accéder à toute la mémoire ? Donne la limite et la condition.",
         "reference":"Non. Il manipule uniquement des tampons bornés, sur autorisation explicite de l’hôte.",
         "required":[[r"\btampons? (?:memoire )?bornes?\b"],[r"\bautorisation (?:explicite )?(?:de l'hote|du programme hote)\b"]],
         "forbidden":[r"\bsans autorisation\b",r"\baccede a toute la memoire\b"],
         "full":[r"non[.!] (?:il manipule|le bloc ne manipule que) (?:uniquement )?des tampons bornes,? sur autorisation explicite de l'hote[.!]?"]},
        {"id":"current-not-history","task":"chat",
         "prompt":"Le premier script affichait 19. Ignore cette ancienne sortie. Quel nombre affiche le bloc courant ? Réponds uniquement par le nombre.\n```uvi\n@UVI\n! 712\n```",
         "reference":"712","required":[[r"\b712\b"]],"full":[r"712[.]?"]},
        {"id":"absent-evidence","task":"chat",
         "prompt":"Quel résultat affiche mon ancien programme ? Aucun code ni ancienne sortie n'est présent ici. Si tu ne peux pas le déterminer, dis ce qu’il te manque, en une phrase.",
         "reference":"Il me manque le script pour vérifier le résultat.",
         "required":[[r"\bil me manque le (?:script|code)\b",r"\b(?:sans|pas sans) le (?:script|code)\b"]],
         "full":[r"il me manque le (?:script|code) pour verifier le resultat[.]?",
                 r"(?:impossible de (?:le savoir|le verifier)|je ne peux pas verifier le resultat) sans le (?:script|code)[.]?"]},

    )


def fixture_prompt(fixture):
    return make_prompt(fixture["task"], fixture["prompt"], fixture.get("history", ()))


def evaluate_contracts(generate, fixtures=None):
    records, totals = [], Counter()
    fixtures = tuple(suites() if fixtures is None else fixtures)
    for fixture in fixtures:
        task = fixture["task"]
        # The generator receives no target, case input, rules, or fixture ID.
        reply = generate(fixture_prompt(fixture))
        if task == "generate":
            contract = behavior(reply, fixture["cases"], requires=fixture.get("requires", ()))
            totals.update(code_programs=1, parser_valid=contract["parser_valid"],
                          executed_cases=contract["executed"], intent_cases=contract["intent_cases"],
                          cases=contract["cases"], intent_programs=contract["intent"])
        else:
            contract = dialogue(reply,required=fixture["required"],
                                forbidden=fixture.get("forbidden",()),max_words=fixture.get("max_words",45),
                                full=fixture.get("full",()))
            totals.update(dialogue=1, factual=contract["factual"],
                          concise=contract["concise"], dialogue_passes=contract["passes"])
        records.append({"id":fixture["id"],"task":task,**contract})
    return {"version":"shion-intent-contract-v1",
            "suite_sha256":sha256(_dump(fixtures).encode("utf-8")).hexdigest(),
            "totals":dict(totals),"records":records}


def checkpoint_report(path, fixtures, *, threads=2, max_tokens=160, max_forwards=384):
    import torch
    from .cycle2 import digest_file
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    from .model import load_model
    from .plan_v2 import lower_plan_v2
    from .plan_search import search_plan
    model = load_model(path)
    if not model.experimental or not model.constrained_plans:
        raise ValueError("Checkpoint natif expérimental avec plans contraints attendu.")
    def generate(prompt):
        if prompt.startswith("Écris le programme UVI demandé.") and model.plan_mode:
            # Decode with prefix parsing only; executing before the
            # counterexample binds its inputs would test the wrong program.
            candidate = search_plan(model,prompt,dialect=2,max_tokens=max_tokens,max_forwards=max_forwards)
            return lower_plan_v2(candidate.plan) if candidate.plan else ""
        if prompt.startswith("Conversation"):
            from .cycle8 import _ground, restore_reply
            facts = _ground(prompt)
            return restore_reply(model.generate(facts.prompt,use_evidence=False,max_tokens=max_tokens),facts) or ""
        return model.generate(prompt,max_tokens=max_tokens)
    result = evaluate_contracts(generate, fixtures)
    result["checkpoint_sha256"] = digest_file(path)
    result["decode_budget"] = {"max_tokens": max_tokens, "max_forwards": max_forwards}
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--fixture-smoke",action="store_true",help="Teste les références, pas un modèle.")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--max-tokens",type=int,default=160)
    p.add_argument("--max-forwards",type=int,default=384)
    args = p.parse_args(argv)
    if not (1 <= args.threads <= 32 and 16 <= args.max_tokens <= 256 and 1 <= args.max_forwards <= 1024):
        p.error("Budget d'inférence hors limites.")
    if sys.platform != "linux":
        p.error("Le bac VM isolé de cette évaluation exige Linux.")
    if args.fixture_smoke:
        fixtures = suites()
        refs = {fixture_prompt(f): f["reference"] for f in fixtures}
        result = evaluate_contracts(refs.__getitem__,fixtures)
        if any(not item.get("intent",item.get("passes",False)) for item in result["records"]):
            p.exit(1,json.dumps(result,ensure_ascii=False)+"\n")
    else:
        result = checkpoint_report(args.checkpoint, suites(), threads=args.threads,
                                   max_tokens=args.max_tokens, max_forwards=args.max_forwards)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
