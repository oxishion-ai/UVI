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


def _gen(category: str, rng: random.Random, register: int):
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
        end, mod = rng.randint(8, 15), rng.choice([2, 3])
        code = _prog(f"{var} = 1\n%% {var} <= {end} ->\n"
                     f"    ~ {var} % {mod} == 0 ->\n"
                     f"        ! {var}\n    {var} = {var} + 1")
        expected = [str(x) for x in range(1, end + 1) if x % mod == 0]
        core = (f"avec une boucle WHILE (`%%`) sur `{var}` de 1 à "
                f"{end}, affiche seulement les multiples de {mod} "
                f"(condition `~` dans la boucle)")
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
    return prompt, code, expected


def generate_dataset(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED,
                     dev: bool = False,
                     eval_prompt_hashes: Set[str] = frozenset(),
                     eval_output_hashes: Set[str] = frozenset(),
                     exclude_prompt_hashes: Set[str] = frozenset()):
    """Génère ``count`` exemples vérifiés, déterministe à graine donnée.

    ``dev=True`` : registres réservés (formel/récit), jamais entraînés.
    """
    rng = random.Random(seed)
    registers = [3, 4] if dev else [0, 1, 2]
    records: List[dict] = []
    seen: Set[str] = set()
    stats = {"attempts": 0, "accepted": 0, "verification_rejects": 0,
             "duplicates": 0, "eval_overlap_rejects": 0,
             "by_category": {}}
    per = {c: count // len(CATEGORIES) for c in CATEGORIES}
    for c in CATEGORIES[:count % len(CATEGORIES)]:
        per[c] += 1
    for category in CATEGORIES:
        made = 0
        while made < per[category]:
            stats["attempts"] += 1
            register = registers[stats["attempts"] % len(registers)]
            prompt, code, expected = _gen(category, rng, register)
            p_hash, o_hash = prompt_digest(prompt), \
                output_digest(expected)
            if p_hash in seen or p_hash in exclude_prompt_hashes:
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
            intro = _INTROS[stats["attempts"] % len(_INTROS)]
            records.append({
                "id": "v8div-%s-%04d" % (category, made),
                "category": category,
                "subcategory": _REGISTERS[register],
                "generator_version": GENERATOR_VERSION,
                "generator_family": "train-v8-diversity/%s" % category,
                "contrast_group": None,
                "prompt_sha256": p_hash,
                "code_sha256": code_digest(code),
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
