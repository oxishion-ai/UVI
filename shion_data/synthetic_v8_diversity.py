"""Lot diversité v8 (recommandation Ylan PR #12, 7863497430).

Diagnostic : v5 reste la référence ; rajouter des époques au même
corpus ne sert plus (v6/v7 reculent). Le pool v5+v6 ne contient
AUCUNE boucle ni condition (0 occurrence de ``%``/``%%``/``~`` dans
les 4 000 exemples v7) alors que la construction imposée est absente
dans 17/19 tâches structurales. Ce lot est donc un lot de
DIVERSITÉ distinct : structures de contrôle (répétition ``%``,
boucle ``%%``, condition ``~``/``||``, imbrications), registres et
domaines nouveaux, familles ``train-v8-diversity/*`` disjointes de
l'éval et de v5/v6.

Protocole : mesuré D'ABORD sur un jeu de développement distinct
(graine et gabarits de registre réservés, jamais entraîné) à
décodage identique à la référence v5, avant toute prochaine mesure
figée sur les 40 IDs. Synthétique vérifié par exécution uniquement
(tree-walker == VM == trace indépendante), corpus historique jamais
lu, éval jamais entraînée (empreintes épinglées, voir
``eval_guardrails``), CPU uniquement.
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Set

from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

GENERATOR_VERSION = "v8-diversity"
DEFAULT_SEED = 20261225
DEV_SEED = 20261226
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("while_count", "repeat_accumulate", "if_else_label",
              "loop_filter", "nested_repeat", "def_with_if")
QUOTAS = {c: 500 for c in CATEGORIES}
DEFAULT_COUNT = sum(QUOTAS.values())
TRAIN_GENERATOR_FAMILIES = tuple(
    "train-v8-diversity/%s" % c for c in CATEGORIES)

_VARS = ["compteur", "total", "solde", "stock", "points", "niveau",
         "reserve", "panier", "score", "jauge", "compte", "somme"]
_DOMAINS = ["à la boulangerie", "au potager", "dans l'atelier",
            "à la bibliothèque", "au marché", "dans la serre",
            "à la chorale", "au gymnase", "dans le verger",
            "à la poissonnerie"]
_LABELS = [("plein", "vide"), ("ouvert", "fermé"), ("prêt", "en attente"),
           ("chaud", "froid"), ("haut", "bas"), ("rapide", "lent")]
_INTROS = ["Voici :", "Voilà :", "Voici le programme :",
           "Code complet :", "C'est parti :"]
# Gabarits de registre : l'index 0..2 entraîne, 3..4 réservés au dev
# (formulations jamais vues à l'entraînement du lot).
_REGISTERS = ["terse", "question", "informal", "formal_dev",
              "story_dev"]


def _prog(body: str) -> str:
    return HEADER + body.rstrip("\n") + "\n"


def _wrap(register: int, core: str, rng: random.Random) -> str:
    if register == 0:
        return core
    if register == 1:
        return "Tu peux écrire un programme UVI qui " + core[0].lower() \
            + core[1:] + " ?"
    if register == 2:
        return rng.choice(_DOMAINS).capitalize() + ", " + \
            core[0].lower() + core[1:] + ", stp."
    if register == 3:  # dev uniquement
        return ("Veuillez rédiger un programme UVI accomplissant "
                "ceci : " + core[0].lower() + core[1:] + ".")
    return ("Petite histoire : " + rng.choice(_DOMAINS) +
            ", on a besoin d'un programme qui " + core[0].lower() +
            core[1:] + ". À toi de l'écrire en UVI.")


def _gen(category: str, rng: random.Random, register: int,
         dev: bool = False):
    if dev:
        return _gen_dev(category, rng, register)
    var = rng.choice(_VARS)
    if category == "while_count":
        start, end, step = rng.randint(0, 5), rng.randint(6, 12), \
            rng.choice([1, 1, 2])
        code = _prog(f"{var} = {start}\n%% {var} <= {end} ->\n"
                     f"    ! {var}\n    {var} = {var} + {step}")
        expected = [str(x) for x in range(start, end + 1, step)]
        core = (f"compte dans `{var}` de {start} à {end} par pas de "
                f"{step} avec une boucle WHILE (`%%`), en affichant "
                f"chaque valeur")
    elif category == "repeat_accumulate":
        n, delta, start = rng.randint(2, 9), rng.randint(2, 15), \
            rng.randint(0, 40)
        code = _prog(f"{var} = {start}\n% {n} ->\n"
                     f"    {var} = {var} + {delta}\n! {var}")
        expected = [str(start + n * delta)]
        core = (f"pars de `{var}` = {start}, ajoute {delta} exactement "
                f"{n} fois avec une répétition (`% {n}`), puis "
                f"affiche `{var}`")
    elif category == "if_else_label":
        seuil = rng.randint(10, 90)
        value = seuil + rng.choice([-1, 1]) * rng.randint(1, 20)
        oui, non = rng.choice(_LABELS)
        code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                     f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                     f"    ! \"{non} : {{{var}}}\"")
        expected = [f"{oui if value >= seuil else non} : {value}"]
        core = (f"avec `{var}` = {value} et un seuil de {seuil}, "
                f"affiche « {oui} : <{var}> » si `{var}` atteint le "
                f"seuil, sinon « {non} : <{var}> », avec une "
                f"condition (`~` / `||`)")
    elif category == "loop_filter":
        # Espace élargi (départ/module/fin) : 12 variables x 4
        # départs x 11 fins x 3 modules, sinon les 500 exemples
        # sans doublon de code/groupe épuisent la catégorie.
        start = rng.randint(0, 3)
        end, mod = rng.randint(8, 18), rng.choice([2, 3, 4])
        code = _prog(f"{var} = {start}\n%% {var} <= {end} ->\n"
                     f"    ~ {var} % {mod} == 0 ->\n"
                     f"        ! {var}\n    {var} = {var} + 1")
        expected = [str(x) for x in range(start, end + 1)
                    if x % mod == 0]
        core = (f"avec une boucle WHILE (`%%`) sur `{var}` de "
                f"{start} à {end}, affiche seulement les multiples "
                f"de {mod} (condition `~` dans la boucle)")
    elif category == "nested_repeat":
        a, b, delta = rng.randint(2, 4), rng.randint(2, 5), \
            rng.randint(1, 6)
        code = _prog(f"{var} = 0\n% {a} ->\n    % {b} ->\n"
                     f"        {var} = {var} + {delta}\n! {var}")
        expected = [str(a * b * delta)]
        core = (f"avec deux répétitions imbriquées (`% {a}` autour de "
                f"`% {b}`), ajoute {delta} à `{var}` parti de 0 à "
                f"chaque tour intérieur, puis affiche `{var}`")
    else:  # def_with_if
        seuil, k = rng.randint(5, 30), rng.randint(2, 5)
        fn = rng.choice(["Evaluer", "Classer", "Noter", "Juger"]) + \
            rng.choice(["Stock", "Niveau", "Panier", "Score"])
        arg = seuil + rng.choice([-1, 1]) * rng.randint(1, 10)
        oui, non = rng.choice(_LABELS)
        code = _prog(
            f"DEF {fn}(n) ->\n    ~ n >= {seuil} ->\n"
            f"        _retour = n * {k}\n    || ->\n"
            f"        _retour = n + {k}\n"
            f"CALL {fn}({arg}) -> resultat\n! resultat")
        expected = [str(arg * k if arg >= seuil else arg + k)]
        core = (f"définis `DEF {fn}(n)` qui renvoie n*{k} si n "
                f"atteint {seuil}, sinon n+{k} (condition dans la "
                f"fonction), appelle-la avec {arg} et affiche le "
                f"résultat")
    prompt = _wrap(register, core, rng)
    # Groupe de variantes : signature des paramètres de la tâche
    # (sans registre ni domaine). Train/dev ne doivent partager
    # aucun groupe (revue Ylan PR #12, 6422458067).
    group = "v8div-group/%s/%s" % (category, core)
    return prompt, code, expected, group


def _gen_dev(category: str, rng: random.Random, register: int):
    """Formes de tâche RÉSERVÉES au dev, jamais entraînées.

    Registres formel/récit ET formes inédites (revue Ylan PR #12) :
    compte descendant, soustraction répétée, condition inversée,
    filtre impair, triple imbrication, fonction à deux seuils.
    """
    var = rng.choice(_VARS)
    if category == "while_count":
        start, end, step = rng.randint(8, 14), rng.randint(0, 5), \
            rng.choice([1, 1, 2])
        code = _prog(f"{var} = {start}\n%% {var} >= {end} ->\n"
                     f"    ! {var}\n    {var} = {var} - {step}")
        expected = [str(x) for x in range(start, end - 1, -step)]
        core = (f"compte à rebours dans `{var}` de {start} jusqu'à "
                f"{end} par pas de {step} avec une boucle WHILE "
                f"(`%%`), en affichant chaque valeur")
    elif category == "repeat_accumulate":
        n, delta, start = rng.randint(2, 9), rng.randint(2, 15), \
            rng.randint(60, 120)
        code = _prog(f"{var} = {start}\n% {n} ->\n"
                     f"    {var} = {var} - {delta}\n! {var}")
        expected = [str(start - n * delta)]
        core = (f"pars de `{var}` = {start}, retire {delta} "
                f"exactement {n} fois avec une répétition "
                f"(`% {n}`), puis affiche `{var}`")
    elif category == "if_else_label":
        seuil = rng.randint(10, 90)
        value = seuil + rng.choice([-1, 1]) * rng.randint(1, 20)
        oui, non = rng.choice(_LABELS)
        code = _prog(f"{var} = {value}\n~ {var} < {seuil} ->\n"
                     f"    ! \"{non} : {{{var}}}\"\n|| ->\n"
                     f"    ! \"{oui} : {{{var}}}\"")
        expected = [f"{oui if value >= seuil else non} : {value}"]
        core = (f"avec `{var}` = {value} et un seuil de {seuil}, "
                f"affiche « {non} : <{var}> » si `{var}` est sous "
                f"le seuil, sinon « {oui} : <{var}> », avec une "
                f"condition (`~` / `||`)")
    elif category == "loop_filter":
        end = rng.randint(8, 15)
        code = _prog(f"{var} = 1\n%% {var} <= {end} ->\n"
                     f"    ~ {var} % 2 != 0 ->\n"
                     f"        ! {var}\n    {var} = {var} + 1")
        expected = [str(x) for x in range(1, end + 1) if x % 2]
        core = (f"avec une boucle WHILE (`%%`) sur `{var}` de 1 à "
                f"{end}, affiche seulement les nombres impairs "
                f"(condition `~` dans la boucle)")
    elif category == "nested_repeat":
        a, b, c, delta = (rng.randint(2, 3), rng.randint(2, 3),
                          rng.randint(2, 3), rng.randint(1, 6))
        code = _prog(f"{var} = 0\n% {a} ->\n    % {b} ->\n"
                     f"        % {c} ->\n"
                     f"            {var} = {var} + {delta}\n"
                     f"! {var}")
        expected = [str(a * b * c * delta)]
        core = (f"avec trois répétitions imbriquées (`% {a}` "
                f"autour de `% {b}` autour de `% {c}`), ajoute "
                f"{delta} à `{var}` parti de 0 à chaque tour le "
                f"plus intérieur, puis affiche `{var}`")
    else:  # def_with_if, deux seuils imbriqués
        seuil, k = rng.randint(5, 20), rng.randint(2, 5)
        seuil2 = seuil + rng.randint(5, 15)
        fn = rng.choice(["Evaluer", "Classer", "Noter", "Juger"]) + \
            rng.choice(["Stock", "Niveau", "Panier", "Score"])
        arg = rng.randint(1, seuil2 + 10)
        code = _prog(
            f"DEF {fn}(n) ->\n    ~ n >= {seuil2} ->\n"
            f"        _retour = n * {k}\n    || ->\n"
            f"        ~ n >= {seuil} ->\n"
            f"            _retour = n + {k}\n"
            f"        || ->\n"
            f"            _retour = n\n"
            f"CALL {fn}({arg}) -> resultat\n! resultat")
        expected = [str(arg * k if arg >= seuil2 else
                        arg + k if arg >= seuil else arg)]
        core = (f"définis `DEF {fn}(n)` qui renvoie n*{k} si n "
                f"atteint {seuil2}, n+{k} si n atteint {seuil} "
                f"mais pas {seuil2}, sinon n (conditions imbriquées "
                f"dans la fonction), appelle-la avec {arg} et "
                f"affiche le résultat")
    prompt = _wrap(register, core, rng)
    group = "v8dev-group/%s/%s" % (category, core)
    return prompt, code, expected, group


# Constructions requises par catégorie, vérifiées sur l'AST (jamais
# par sous-chaîne : un `! "%%"` ou un modulo ne sont pas des
# boucles, revue Ylan PR #12, 6422458067).
REQUIRED_CONSTRUCTS = {
    "while_count": ("while_loop",),
    "repeat_accumulate": ("for_loop",),
    "if_else_label": ("condition",),
    "loop_filter": ("while_loop", "condition_in_loop"),
    "nested_repeat": ("nested_loops",),
    "def_with_if": ("function", "condition_in_function"),
}


def ast_constructs(code: str) -> dict:
    """Constructions présentes dans l'AST du candidat.

    Même principe que le contrôle structurel du banc corrigé
    (``eval_v7.constrained._constructs``) : nœuds réels, imbrication
    réelle, fonction définie ET appelée. Code non parsable ou
    UnknownNode : tout à False.
    """
    found = {"loop": False, "for_loop": False, "while_loop": False,
             "nested_loops": False, "condition": False,
             "condition_in_loop": False,
             "condition_in_function": False, "function": False,
             "function_defs": [], "function_calls": []}
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return found

    def visit(children, loop_depth, in_function):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                found["unknown"] = True
            depth, fn = loop_depth, in_function
            if isinstance(node, (engine.ForNode, engine.WhileNode)):
                found["loop"] = True
                found["for_loop" if isinstance(node, engine.ForNode)
                      else "while_loop"] = True
                if loop_depth:
                    found["nested_loops"] = True
                depth = loop_depth + 1
            elif isinstance(node, engine.IfNode):
                found["condition"] = True
                if loop_depth:
                    found["condition_in_loop"] = True
                if in_function:
                    found["condition_in_function"] = True
            elif isinstance(node, engine.DefNode):
                if node.name not in found["function_defs"]:
                    found["function_defs"].append(node.name)
                fn = True
            elif isinstance(node, engine.CallNode):
                if node.name not in found["function_calls"]:
                    found["function_calls"].append(node.name)
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, depth, fn)

    visit(nodes, 0, False)
    if found.pop("unknown", False):
        return {k: (False if isinstance(v, bool) else [])
                for k, v in found.items()}
    found["function"] = bool(
        set(found["function_defs"]) & set(found["function_calls"]))
    return found


def structural_compliance(category: str, code: str):
    """True/False selon l'AST, None si rien n'est imposé."""
    required = REQUIRED_CONSTRUCTS.get(category, ())
    if not required:
        return None
    present = ast_constructs(code)
    return all(present.get(name) for name in required)


def generate_dataset(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED,
                     dev: bool = False,
                     eval_prompt_hashes: Set[str] = frozenset(),
                     eval_output_hashes: Set[str] = frozenset(),
                     exclude_prompt_hashes: Set[str] = frozenset(),
                     exclude_code_hashes: Set[str] = frozenset(),
                     exclude_groups: Set[str] = frozenset(),
                     max_attempts_per_category: int = 0):
    """Génère ``count`` exemples vérifiés, déterministe à graine donnée.

    ``dev=True`` : registres réservés (formel/récit), jamais entraînés.
    """
    rng = random.Random(seed)
    registers = [3, 4] if dev else [0, 1, 2]
    records: List[dict] = []
    seen: Set[str] = set()
    seen_codes: Set[str] = set()
    seen_groups: Set[str] = set()
    stats = {"attempts": 0, "accepted": 0, "verification_rejects": 0,
             "duplicates": 0, "eval_overlap_rejects": 0,
             "by_category": {}}
    per = {c: count // len(CATEGORIES) for c in CATEGORIES}
    for c in CATEGORIES[:count % len(CATEGORIES)]:
        per[c] += 1
    for category in CATEGORIES:
        made = 0
        attempts_cat = 0
        cap = max_attempts_per_category or max(2000, per[category] * 60)
        while made < per[category]:
            attempts_cat += 1
            if attempts_cat > cap:
                raise RuntimeError(
                    "génération v8 épuisée pour %s : %d tentatives "
                    "pour %d/%d exemples (plafond %d) ; catégorie ou "
                    "exclusions trop étroites, refus de boucler"
                    % (category, attempts_cat, made,
                       per[category], cap))
            stats["attempts"] += 1
            register = registers[stats["attempts"] % len(registers)]
            prompt, code, expected, group = _gen(
                category, rng, register, dev=dev)
            p_hash, o_hash = prompt_digest(prompt), \
                output_digest(expected)
            c_hash = code_digest(code)
            if p_hash in seen or p_hash in exclude_prompt_hashes \
                    or c_hash in seen_codes \
                    or c_hash in exclude_code_hashes \
                    or group in exclude_groups:
                stats["duplicates"] += 1
                continue
            if p_hash in eval_prompt_hashes or \
                    o_hash in eval_output_hashes:
                stats["eval_overlap_rejects"] += 1
                continue
            check = verify_code(code, expected)
            if not (check["parse"] and check["run"]
                    and check["vm_agree"] and check["output_match"]):
                stats["verification_rejects"] += 1
                continue
            seen.add(p_hash)
            seen_codes.add(c_hash)
            seen_groups.add(group)
            intro = _INTROS[stats["attempts"] % len(_INTROS)]
            records.append({
                "id": "%s-%s-%04d" % (
                    "v8dev" if dev else "v8div", category, made),
                "category": category,
                "subcategory": _REGISTERS[register],
                "generator_version": GENERATOR_VERSION,
                "generator_family": "%s-v8-diversity/%s" % (
                    "dev" if dev else "train", category),
                "contrast_group": group,
                "prompt_sha256": p_hash,
                "code_sha256": c_hash,
                "expected_output": expected,
                "expected_output_sha256": o_hash,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant",
                     "content": intro + "\n\n```uvi\n" +
                     code.rstrip("\n") + "\n```"}]})
            stats["by_category"][category] = \
                stats["by_category"].get(category, 0) + 1
            made += 1
            stats["accepted"] += 1
    rng.shuffle(records)
    return records, stats


def separation_report(train_records, dev_records) -> dict:
    """Collisions train/dev comptées, jamais supposées.

    IDs, consignes, codes de référence et groupes de variantes
    doivent être à 0 ; le recouvrement de traces (valeurs de sortie
    communes, ex. un même total) est rapporté tel quel, séparément.
    """
    def inter(key):
        return len({r[key] for r in train_records}
                   & {r[key] for r in dev_records})
    return {
        "train_n": len(train_records), "dev_n": len(dev_records),
        "id_collisions": inter("id"),
        "prompt_collisions": inter("prompt_sha256"),
        "code_collisions": inter("code_sha256"),
        "group_collisions": inter("contrast_group"),
        "trace_overlap_distinct": inter("expected_output_sha256"),
        "dev_traces_distinct": len(
            {r["expected_output_sha256"] for r in dev_records}),
    }
