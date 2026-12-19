"""Panel dev élargi v10, préenregistré (Ylan, suite PR #13).

Diagnostic transfert : dev v8 = constructions uniques, consignes
~130 car. ; figé = composé/état/traces/diagnostics, ~354 car.
Ce panel dev distinct couvre composé/état/diagnostic en consignes
longues, familles ``dev-v10/*`` disjointes des familles du banc
figé, jamais entraîné, disjoint de l'éval par empreintes épinglées.
Manifeste (hashes seuls) commité : son empreinte est l'ancre
enregistrée avant tout run. Synthétique vérifié par exécution,
corpus historique jamais lu, éval jamais entraînée, CPU.
"""
from __future__ import annotations

import random
from typing import Dict, List, Set

from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "dev-panel-v10-2026-12-19"
PANEL_SEED = 20261227
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("composed_state_loop", "composed_def_named",
              "state_trace_order", "diagnostic_repair_long",
              "composed_nested_label", "def_loop_named")
PER_CATEGORY = 15
REQUIRED = {
    "composed_state_loop": ("while_loop", "condition_in_loop"),
    "composed_def_named": ("function", "condition_in_function"),
    "state_trace_order": ("while_loop",),
    "diagnostic_repair_long": ("condition",),
    "composed_nested_label": ("nested_loops",),
    "def_loop_named": ("function", "loop"),
}
IMPOSED = {"composed_def_named", "def_loop_named"}
_VARS = ["compteur", "total", "solde", "stock", "points", "niveau",
         "reserve", "panier", "score", "jauge", "compte", "somme"]
_DOMAINS = ["à la boulangerie", "au potager", "dans l'atelier",
            "à la bibliothèque", "au marché", "dans la serre",
            "à la chorale", "au gymnase", "dans le verger",
            "à la poissonnerie", "au dépôt", "dans la cave"]
_LABELS = [("plein", "vide"), ("ouvert", "fermé"), ("prêt", "en attente"),
           ("chaud", "froid"), ("haut", "bas"), ("rapide", "lent")]
_FN = ["Evaluer", "Classer", "Noter", "Juger", "Mesurer", "Compter"]
_FN2 = ["Stock", "Niveau", "Panier", "Score", "Reserve", "Jauge"]
_CONTEXT = (
    "Contexte : {domain}, le registre du jour doit être produit par "
    "un seul programme UVI complet, en syntaxe indentée, sans "
    "modifier les valeurs fournies ci-dessous. Reprends chaque "
    "nombre et chaque nom exactement comme ils sont écrits, "
    "n'ajoute aucune valeur inventée, et affiche uniquement les "
    "lignes demandées, dans l'ordre indiqué. ")


def _prog(body):
    return HEADER + body.rstrip("\n") + "\n"


def _gen(category, rng):
    var = rng.choice(_VARS)
    domain = rng.choice(_DOMAINS)
    ctx = _CONTEXT.format(domain=domain)
    if category == "composed_state_loop":
        base, start, end, mod = (rng.randint(20, 90),
                                 rng.randint(0, 3),
                                 rng.randint(9, 18),
                                 rng.choice([2, 3, 4]))
        code = _prog(
            f"reserve_initiale = {base}\n{var} = {start}\n"
            f"%% {var} <= {end} ->\n"
            f"    ~ {var} % {mod} == 0 ->\n        ! {var}\n"
            f"    {var} = {var} + 1\n! reserve_initiale")
        expected = [str(x) for x in range(start, end + 1)
                    if x % mod == 0] + [str(base)]
        core = (f"État fourni : `reserve_initiale` vaut {base} et ne "
                f"doit pas changer. Avec une boucle WHILE (`%%`) sur "
                f"`{var}` de {start} à {end}, affiche d'abord "
                f"seulement les multiples de {mod} (condition `~` "
                f"dans la boucle), puis affiche `reserve_initiale` "
                f"en dernière ligne, inchangée.")
    elif category == "composed_def_named":
        seuil, k = rng.randint(5, 30), rng.randint(2, 5)
        fn = rng.choice(_FN) + rng.choice(_FN2)
        a1 = seuil  # frontière: >= vs > départagés
        a2 = seuil - rng.randint(1, 4)
        code = _prog(
            f"DEF {fn}(n) ->\n    ~ n >= {seuil} ->\n"
            f"        _retour = n * {k}\n    || ->\n"
            f"        _retour = n + {k}\n"
            f"CALL {fn}({a1}) -> premier\n! premier\n"
            f"CALL {fn}({a2}) -> second\n! second")
        expected = [str(a1 * k), str(a2 + k)]
        core = (f"Définis exactement `DEF {fn}(n)` — ce nom imposé, "
                f"aucun autre — qui renvoie n*{k} si n atteint "
                f"{seuil}, sinon n+{k}, avec une condition dans la "
                f"fonction. Appelle ensuite `{fn}` avec {a1} et "
                f"affiche le résultat, puis appelle `{fn}` avec "
                f"{a2} et affiche ce second résultat, dans cet ordre.")
    elif category == "state_trace_order":
        base, start, step, end = (rng.randint(30, 99),
                                  rng.randint(1, 5),
                                  rng.choice([2, 3]),
                                  rng.randint(10, 16))
        vals = list(range(start, end + 1, step))
        code = _prog(
            f"temoin = {base}\n{var} = {start}\n"
            f"%% {var} <= {end} ->\n    ! {var}\n"
            f"    {var} = {var} + {step}\n! temoin")
        expected = [str(x) for x in vals] + [str(base)]
        core = (f"État fourni : `temoin` vaut {base} et doit rester "
                f"inchangé du début à la fin. Avec une boucle WHILE "
                f"(`%%`), parcours `{var}` de {start} à {end} par "
                f"pas de {step} en affichant chaque valeur dans "
                f"l'ordre, puis affiche `temoin` en toute dernière "
                f"ligne pour prouver que l'état est conservé.")
    elif category == "diagnostic_repair_long":
        seuil = rng.randint(10, 80)
        value = seuil  # égalité: > donne la mauvaise branche
        oui, non = rng.choice(_LABELS)
        # Un seul défaut (Ylan 6424377164) : l'opérateur. Les
        # libellés restent corrects, sinon à l'égalité le mauvais
        # `>` tombe sur le `else` inversé et la copie du bloc
        # fautif passe à tort.
        buggy = (f"{var} = {value}\n~ {var} > {seuil} ->\n"
                 f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                 f"    ! \"{non} : {{{var}}}\"")
        code = _prog(
            f"{var} = {value}\n~ {var} >= {seuil} ->\n"
            f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
            f"    ! \"{non} : {{{var}}}\"")
        expected = [f"{oui if value >= seuil else non} : {value}"]
        core = (f"Le programme suivant est faux et doit être "
                f"corrigé :\n```uvi\n{HEADER}{buggy}\n```\n"
                f"Consigne d'origine : avec `{var}` = {value} et un "
                f"seuil de {seuil}, affiche « {oui} : <{var}> » si "
                f"`{var}` atteint le seuil, sinon « {non} : "
                f"<{var}> », avec une condition (`~` / `||`). "
                f"Donne uniquement le programme corrigé complet.")
    elif category == "composed_nested_label":
        a, b, delta, base = (rng.randint(2, 4), rng.randint(2, 5),
                             rng.randint(1, 6), rng.randint(5, 40))
        code = _prog(
            f"{var} = {base}\n% {a} ->\n    % {b} ->\n"
            f"        {var} = {var} + {delta}\n! {var}")
        expected = [str(base + a * b * delta)]
        core = (f"État fourni : `{var}` commence à {base}, pas à "
                f"zéro. Avec deux répétitions imbriquées (`% {a}` "
                f"autour de `% {b}`), ajoute {delta} à `{var}` à "
                f"chaque tour intérieur, sans rien afficher pendant "
                f"les boucles, puis affiche `{var}` une seule fois "
                f"à la toute fin.")
    else:  # def_loop_named
        fn = rng.choice(_FN) + rng.choice(_FN2)
        n, delta = rng.randint(3, 8), rng.randint(2, 9)
        code = _prog(
            f"DEF {fn}(depart) ->\n    total_local = depart\n"
            f"    % {n} ->\n"
            f"        total_local = total_local + {delta}\n"
            f"    _retour = total_local\n"
            f"CALL {fn}({rng.randint(0, 20)}) -> resultat\n"
            f"! resultat")
        start = int(code.split("CALL %s(" % fn)[1].split(")")[0])
        expected = [str(start + n * delta)]
        core = (f"Définis exactement `DEF {fn}(depart)` — ce nom "
                f"imposé, aucun autre — qui part de `depart`, ajoute "
                f"{delta} exactement {n} fois avec une répétition "
                f"(`% {n}`) à l'intérieur de la fonction, et "
                f"renvoie le total. Appelle ensuite `{fn}` avec "
                f"{start} et affiche le résultat, une seule ligne.")
    prompt = ctx + core
    group = "dev-v10-group/%s/%s" % (category, core)
    return prompt, code, expected, group


def generate_panel(per_category: int = PER_CATEGORY,
                   seed: int = PANEL_SEED,
                   eval_prompt_hashes: Set[str] = frozenset(),
                   eval_output_hashes: Set[str] = frozenset()):
    rng = random.Random(seed)
    records: List[dict] = []
    seen_p, seen_c, seen_g = set(), set(), set()
    stats = {"attempts": 0, "accepted": 0,
             "verification_rejects": 0, "duplicates": 0,
             "eval_overlap_rejects": 0, "by_category": {}}
    for category in CATEGORIES:
        made = 0
        while made < per_category:
            stats["attempts"] += 1
            if stats["attempts"] > per_category * len(CATEGORIES) * 80:
                raise RuntimeError("génération panel v10 épuisée")
            prompt, code, expected, group = _gen(category, rng)
            p, o, c = (prompt_digest(prompt), output_digest(expected),
                       code_digest(code))
            if p in seen_p or c in seen_c or group in seen_g:
                stats["duplicates"] += 1
                continue
            if p in eval_prompt_hashes or o in eval_output_hashes:
                stats["eval_overlap_rejects"] += 1
                continue
            check = verify_code(code, expected)
            if not (check["parse"] and check["run"]
                    and check["vm_agree"] and check["output_match"]):
                stats["verification_rejects"] += 1
                continue
            seen_p.add(p); seen_c.add(c); seen_g.add(group)
            protected = {"composed_state_loop": ["reserve_initiale"],
                         "state_trace_order": ["temoin"]}.get(
                             category, [])
            records.append({
                "protected_vars": protected,
                "id": "v10dev-%s-%04d" % (category, made),
                "category": category,
                "generator_family": "dev-v10/%s" % category,
                "contrast_group": group,
                "prompt_sha256": p, "code_sha256": c,
                "expected_output": expected,
                "expected_output_sha256": o,
                "structural_applicable": True,
                "imposed_name_applicable": category in IMPOSED,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant",
                     "content": "Voici :\n\n```uvi\n" +
                     code.rstrip("\n") + "\n```"}]})
            stats["by_category"][category] = \
                stats["by_category"].get(category, 0) + 1
            made += 1
            stats["accepted"] += 1
    return records, stats


def panel_manifest(records) -> Dict:
    return {
        "panel_version": PANEL_VERSION,
        "sampling_plan": {
            "seed": PANEL_SEED, "per_category": PER_CATEGORY,
            "categories": list(CATEGORIES),
            "families": ["dev-v10/%s" % c for c in CATEGORIES],
            "decoding": "pinned T=0.2/top_p=0.9/rep=1 seed 1234",
            "never_trained": True,
            "frozen_families_excluded": True},
        "cases": [{
            "id": r["id"], "family": r["generator_family"],
            "prompt_sha256": r["prompt_sha256"],
            "code_sha256": r["code_sha256"],
            "structural_applicable": r["structural_applicable"],
            "imposed_name_applicable": r["imposed_name_applicable"],
            "protected_vars": r.get("protected_vars", [])}
            for r in records]}


def protected_state_preserved(code, protected_vars):
    """Aucune écriture après l'affectation initiale, même restaurée.

    La trace finale ne prouve pas l'absence d'écriture (mutation
    suivie de restauration, contrôle négatif Ylan 6424351794) :
    on compte les AssignNode sur chaque variable protégée dans
    tout l'AST, blocs imbriqués compris. Exactement une écriture
    (l'initiale fournie) est exigée ; zéro (littéral affiché) ou
    deux et plus (mutation, même restaurée) refusent.
    """
    if not protected_vars:
        return True
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return False
    counts = {name: 0 for name in protected_vars}
    unknown = []

    def visit(children):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                unknown.append(node)
            if type(node).__name__ == "AssignNode" and \
                    getattr(node, "var", None) in counts:
                counts[node.var] += 1
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub)

    visit(nodes)
    return not unknown and all(v == 1 for v in counts.values())
