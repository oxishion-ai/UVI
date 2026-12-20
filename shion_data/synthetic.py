"""Générateur de données d'entraînement synthétiques UVI v7 (Track B).

TRAINING-ONLY — jeu d'entraînement de Shion, strictement disjoint du jeu
d'évaluation v7 (PR #3, ``eval_v7/tasks_public.jsonl``) : tout candidat
dont l'empreinte de consigne OU l'empreinte de trace attendue figure
dans le jeu d'évaluation public est rejeté avant acceptation.

Catégories (complémentaires de l'évaluation, gabarits nouveaux) :
``write_program``, ``fix_bug``, ``complete_function``, ``explain_code``
et ``edit_proposal``, en grammaire indentée v7 (``@SYNTAX INDENT``).

Chaque exemple accepté est vérifié par exécution avec le moteur v7
courant : le programme de référence parse sans nœud inconnu, le
tree-walker et la VM bytecode produisent la même sortie, et cette
sortie égale exactement la trace attendue calculée indépendamment en
Python. Pour ``fix_bug``, le code cassé doit en outre échouer ou
produire une sortie différente ; pour ``edit_proposal``, les lignes
non concernées du programme d'origine doivent être conservées telles
quelles et la sortie doit changer. Un candidat qui échoue est rejeté
et compté, jamais corrigé en silence.

Provenance : 100 % synthétique, gabarits paramétrés de ce fichier,
aucune donnée externe, aucune sortie de modèle propriétaire.
Licence : celle du dépôt (GPL-3.0). Bibliothèque standard uniquement.

Version 2 du générateur (lot « scale data ») : 16 000 exemples par
défaut (contre 4 000 en v1), 82 sous-catégories (formes composées :
boucles imbriquées, accumulateurs/compteurs filtrés, fonctions à
garde/plusieurs paramètres/récursives, tableaux construits et
filtrés, chaînes scannées/jointes, conditions composées), bassins de
noms/valeurs élargis, formulations de consignes variées. La
vérification par exécution et la disjonction par empreintes vis-à-vis
de l'évaluation sont inchangées et toujours strictes.

Génération déterministe : graine par défaut 20261220 (v2 ; la v1
utilisait 20261219), documentée dans le manifeste. Régénération
depuis la racine du dépôt :

    python3 -m shion_data.synthetic

(par défaut, les empreintes publiques d'évaluation commitées dans
``data/eval_digests.json`` sont utilisées ; ``--eval-tasks`` permet de relire
directement ``tasks_public.jsonl`` de la PR #3.)

Limite honnête de la disjonction : le filtrage par empreintes exactes
(consigne/trace) rejette les recouvrements identiques, mais ne prouve
pas une séparation sémantique — un scénario quasi identique avec
d'autres valeurs passerait. Des familles de générateurs/scénarios
entières doivent être réservées (jamais entraînées) pour confirmer la
généralisation sur un jeu inédit ; ce lot ne prétend pas le contraire.

``--eval-tasks <tasks_public.jsonl>`` relit directement le jeu public
figé de la PR #3 au lieu des empreintes commitées ; ``--count N`` met les quotas à l'échelle proportionnellement,
``--seed`` change la graine, ``--v1-jsonl`` mesure le recouvrement
avec le jeu v1 (rapporté au manifeste, jamais bloquant).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

HEADER = "@UVI\n@SYNTAX INDENT\n"
GENERATOR_VERSION = "v2"
DEFAULT_SEED = 20261220
REFERENCE_COMMIT = "0eaa05354ddd0c9e5468069829239da1c79537aa"
# Jeu public d'évaluation PR #3 FIGÉ (revue Ylan PR #7) : la
# régénération v2 n'est définie que contre ces empreintes exactes.
# tasks_public.jsonl à b6be874 (même fichier qu'à 6df1784, banc gelé) ;
# data/eval_digests.json en est l'extraction commise. Toute autre
# source d'empreintes est refusée : elle produirait un autre jeu en
# silence (c'est l'origine de l'écart historique ci-dessous).
PINNED_EVAL_TASKS_SHA256 = (
    "48a9284b9885bd7cf21f6f5c4611f277b2feab8b77f4d04b33ee4c46b0e3140d")
PINNED_EVAL_SOURCE_COMMIT = "b6be8747998af4681fec7a3cdd0dfc73c5a62ed6"
PINNED_EVAL_TASK_COUNT = 200
# Octets canoniques du sidecar commité data/eval_digests.json :
# déclarer source_file_sha256/source_commit ne prouve pas le contenu
# des listes (revue Ylan PR #9, 6416976194 : un sidecar sans aucune
# empreinte de trace passait). Épingler le fichier entier, fail-closed.
PINNED_EVAL_DIGESTS_SHA256 = (
    "7fae1b8894c91f3e7ee535f6aa203f7ef4b459b905698a3475958533756e9103")
PINNED_EVAL_OUTPUT_DIGEST_COUNT = 178  # traces distinctes (200 tâches)
# Corpus v2 HISTORIQUE du run Micro « scale » (checkpoint hors dépôt,
# 15/40 parse, 0/40 vm_faithful, chiffres rapportés non rejoués) :
# généré contre le jeu d'évaluation PR #3 archivé
# tasks_public_standalone_v1.jsonl (sha256 7e188af0…, avant le
# contrat bench_provided ; 37 collisions de sortie rejetées,
# contre 29 contre le jeu figé),
# d'où un SHA différent à graine et générateur identiques. Le corpus
# régénéré contre le jeu figé est un NOUVEAU corpus : ne pas attribuer
# les chiffres du checkpoint historique au nouveau jeu, ni l'inverse.
SUPERSEDED_HISTORICAL_DATASET_SHA256 = (
    "8a7e9c2d705c21ec288310badfebf7b9f7dfc42e9e3d652067160616002b540d")

SYSTEM_PROMPT = (
    "Tu es Shion, l'assistant intégré à l'IDE UVI. Tu réponds en français, "
    "brièvement. Quand tu proposes du code UVI, mets le programme COMPLET "
    "dans un seul bloc ```uvi ... ```, en grammaire indentée v7 : le "
    "programme commence par les lignes `@UVI` puis `@SYNTAX INDENT`, les "
    "blocs sont indentés de quatre espaces, `! expr` affiche, "
    "`~ cond ->` ouvre un test et `|| ->` son alternative, `% N ->` "
    "répète N fois, `%% cond ->` répète tant que la condition est vraie, "
    "`DEF nom(a) ->` définit une fonction dont `_retour` est la valeur, "
    "`CALL nom(x) -> dest` récupère le résultat. Pour une correction ou "
    "une modification, renvoie le programme complet corrigé ou modifié, "
    "en conservant les lignes qui ne changent pas."
)

QUOTAS = {
    "write_program": 4800,
    "fix_bug": 3200,
    "complete_function": 2800,
    "explain_code": 2400,
    "edit_proposal": 2800,
}

# Vocabulaire propre à ce lot (distinct de celui du générateur d'évaluation).
_VARS = ["solde", "quota", "réserve", "marge", "charge", "cumul",
         "écart", "butin", "palier", "débit", "reste", "jauge",
         "stock", "crédit", "avance", "plafond", "seuil2", "bonus",
         "points", "jetons", "niveau", "score", "total2", "compte"]
_WORDS = ["cascade", "velours", "phare", "grenier", "boussole", "atelier",
          "marée", "orchestre", "sentier", "cristal", "murmure", "horizon",
          "prairie", "tonnerre", "librairie", "cabane", "lanterne",
          "ruisseau", "jardin", "montagne", "rivière", "soleil", "nuage",
          "forêt", "désert", "océan", "vallée", "colline", "brume",
          "étoile", "comète", "planète", "galaxie", "météore", "aurore",
          "crépuscule", "tempête", "avalanche", "volcan", "glacier",
          "savane", "jungle", "oasis", "lagune", "falaises", "dunes",
          "prairies", "verger"]
_PEOPLE = ["Inès", "Ruben", "Sofia", "Elias", "Anna", "Milo", "Célia",
           "Yanis", "Nora", "Tomas", "Léa", "Hugo", "Emma", "Louis",
           "Jade", "Raphaël", "Chloé", "Nathan", "Mia", "Adam",
           "Zoé", "Ethan", "Lina", "Maël"]
_FUNCS = ["Ajuster", "Jauger", "Calibrer", "Majorer", "Sommer", "Baliser",
          "Reduire", "Etalonner", "Ponderer", "Amplifier", "Borner",
          "Plafonner", "Cumuler", "Filtrer", "Compter", "Mesurer",
          "Convertir", "Arrondir", "Doubler", "Tripler", "Partager",
          "Classer", "Noter", "Estimer"]
_ARRAYS = ["relevés2", "mesures2", "jauges", "charges", "paliers",
           "valeurs", "nombres", "scores", "points2", "lectures",
           "échantillons", "données2"]
_INTROS = ["Voici le programme :", "Voilà ce que je propose :",
           "Voici une version qui fait exactement cela :",
           "D'accord, voici le code complet :",
           "Voici le code, en syntaxe indentée v7 :",
           "Je te propose ce programme :",
           "Voilà, tout est dans ce bloc :",
           "Voici une solution complète :"]
_OPENERS = ["", "", "", "Salut Shion, ", "Petit défi : ",
            "J'ai besoin d'aide : ", "Dans mon projet UVI, ",
            "Question de code : "]


# ---------------------------------------------------------------------------
# Vérification par exécution avec le moteur v7 courant (même approche que
# le générateur d'évaluation : parse, tree-walker, VM, trace exacte).
# ---------------------------------------------------------------------------

def _engine():
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import uvi_engine
    return uvi_engine


def run_tree_walker(code: str) -> Tuple[List[str], List[dict]]:
    engine = _engine()
    host = engine.HeadlessHost()
    moteur = engine.UVIEngine(host, engine.InMemoryVFS())
    moteur.run_sequence((code or "").splitlines())
    diagnostics = [
        {"kind": e.kind, "line": e.line, "column": e.column,
         "message": e.message}
        for e in moteur.last_errors
    ]
    return list(host.sortie), diagnostics


def run_vm(code: str) -> Tuple[List[str], Optional[str]]:
    engine = _engine()
    parser = engine.UVIParser(engine.UVILexer())
    try:
        result = engine.compile_and_run(
            (code or "").splitlines(), parser,
            engine.UVIBytecodeCompilerV2(), vfs=engine.InMemoryVFS())
    except Exception as exc:  # compilation impossible = échec
        return [], "%s: %s" % (type(exc).__name__, exc)
    return [str(x) for x in result.output], result.trapped


def parse_ok(code: str) -> Tuple[bool, str]:
    engine = _engine()
    try:
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            (code or "").splitlines())
    except Exception as exc:
        return False, str(exc)
    for node in nodes or []:
        if type(node).__name__ == "UnknownNode":
            return False, "UnknownNode: %r" % getattr(node, "raw", "")
    return True, ""


def verify_code(code: str, expected_output: List[str]) -> Dict[str, object]:
    """Parse + tree-walker + VM + trace exacte. Aucune tolérance."""
    expected = [str(x) for x in expected_output]
    ok, msg = parse_ok(code)
    if not ok:
        return {"parse": False, "run": False, "vm_agree": False,
                "output_match": False, "error": msg}
    try:
        sortie, diagnostics = run_tree_walker(code)
    except Exception as exc:
        return {"parse": True, "run": False, "vm_agree": False,
                "output_match": False, "error": str(exc)}
    vm_sortie, trapped = run_vm(code)
    return {
        "parse": True,
        "run": not diagnostics,
        "vm_agree": trapped is None and vm_sortie == sortie,
        "output_match": sortie == expected,
        "actual_output": sortie,
        "vm_output": vm_sortie,
        "vm_trapped": trapped,
        "diagnostics": diagnostics,
        "error": "" if not diagnostics else diagnostics[0]["message"],
    }


def output_digest(expected_output: List[str]) -> str:
    """Même convention que le générateur d'évaluation (liste JSON canonique)."""
    canonical = json.dumps([str(x) for x in expected_output],
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prompt_digest(instruction: str) -> str:
    """Même convention que l'évaluation : sha256 du texte de consigne."""
    return hashlib.sha256(instruction.encode("utf-8")).hexdigest()


def code_digest(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


@dataclass
class Candidate:
    category: str
    subcategory: str
    instruction: str
    code: str                        # programme de référence (réponse)
    expected_output: List[str]
    assistant: str                   # réponse complète de l'assistant
    broken_code: str = ""            # fix_bug : doit échouer / différer
    original_code: str = ""          # edit_proposal : sortie doit changer
    preserve_lines: List[str] = field(default_factory=list)


def _prog(body: str) -> str:
    return HEADER + body.rstrip("\n") + "\n"


def _block(code: str) -> str:
    return "```uvi\n" + code.rstrip("\n") + "\n```"


_SUFFIXES = [
    " Réponds avec le programme complet en grammaire indentée v7 "
    "(en-tête `@UVI` / `@SYNTAX INDENT`, blocs indentés de quatre "
    "espaces) dans un bloc ```uvi.",
    " Donne le programme complet en syntaxe indentée v7, dans un seul "
    "bloc ```uvi.",
    " Écris le programme entier (en-tête `@UVI` puis `@SYNTAX INDENT`) "
    "dans un bloc ```uvi.",
]


def _ask(rng: random.Random, body_instruction: str) -> str:
    opener = rng.choice(_OPENERS)
    if opener and body_instruction:
        body_instruction = (opener + body_instruction[0].lower()
                            + body_instruction[1:])
    return body_instruction + rng.choice(_SUFFIXES)


def _answer(rng: random.Random, code: str) -> str:
    return rng.choice(_INTROS) + "\n\n" + _block(code)


# ---------------------------------------------------------------------------
# write_program : écrire un programme complet depuis une consigne.
# ---------------------------------------------------------------------------

def _write_arithmetic(rng):
    var = rng.choice(_VARS)
    a, b, c = rng.randint(4, 90), rng.randint(3, 60), rng.randint(2, 30)
    forme = rng.choice(["mul_add", "add_mul", "sub_mul"])
    if forme == "mul_add":
        expr, valeur = f"{a} * {b} + {c}", a * b + c
        desc = f"{a} multiplié par {b}, plus {c}"
    elif forme == "add_mul":
        expr, valeur = f"({a} + {b}) * {c}", (a + b) * c
        desc = f"la somme de {a} et {b}, multipliée par {c}"
    else:
        expr, valeur = f"{a} * {c} - {b}", a * c - b
        desc = f"{a} multiplié par {c}, moins {b}"
    d = rng.choice([7, 9, 11, 13])
    reste = valeur % d
    code = _prog(
        f"{var} = {expr}\n"
        f'! "{var}={{{var}}}"\n'
        f"reste = {var} % {d}\n"
        f'! "reste par {d} : {{reste}}"')
    return Candidate(
        "write_program", "arithmetic_chain",
        _ask(rng, f"Dans l'IDE, crée un programme qui calcule {desc}, "
                  f"range le résultat dans `{var}`, affiche "
                  f"`{var}=<valeur>`, puis affiche le reste de la division "
                  f"de `{var}` par {d} sous la forme "
                  f"`reste par {d} : <reste>`."),
        code, [f"{var}={valeur}", f"reste par {d} : {reste}"],
        _answer(rng, code))


def _write_tiers(rng):
    var = rng.choice(_VARS)
    valeur = rng.randint(5, 240)
    bas, haut = sorted(rng.sample([40, 60, 80, 100, 120, 150, 180], 2))
    bonus = rng.randint(3, 25)
    if valeur >= haut:
        palier, final = "palier haut", valeur + bonus
    elif valeur >= bas:
        palier, final = "palier moyen", valeur + bonus // 2
    else:
        palier, final = "palier bas", valeur
    code = _prog(
        f"{var} = {valeur}\n"
        f"~ {var} >= {haut} ->\n"
        f'    ! "palier haut"\n'
        f"    {var} = {var} + {bonus}\n"
        f"|| ->\n"
        f"    ~ {var} >= {bas} ->\n"
        f'        ! "palier moyen"\n'
        f"        {var} = {var} + {bonus // 2}\n"
        f"    || ->\n"
        f'        ! "palier bas"\n'
        f'! "{var} final={{{var}}}"')
    return Candidate(
        "write_program", "conditional_tiers",
        _ask(rng, f"Objectif : `{var}` vaut {valeur}. Si `{var}` atteint "
                  f"{haut}, affiche « palier haut » et ajoute {bonus}. "
                  f"Sinon, s'il atteint {bas}, affiche « palier moyen » "
                  f"et ajoute {bonus // 2}. Sinon affiche « palier bas » "
                  f"sans rien changer. Termine en affichant "
                  f"`{var} final=<valeur>`."),
        code, [palier, f"{var} final={final}"], _answer(rng, code))


def _write_repeat(rng):
    var = rng.choice(_VARS)
    depart, pas, n = rng.randint(0, 50), rng.randint(2, 17), rng.randint(3, 9)
    trace = [f"étape {i} : {depart + pas * i}" for i in range(1, n + 1)]
    code = _prog(
        f"{var} = {depart}\nétape = 0\n% {n} ->\n"
        f"    étape = étape + 1\n"
        f"    {var} = {var} + {pas}\n"
        f'    ! "étape {{étape}} : {{{var}}}"\n'
        f'! "{var}={{{var}}}"')
    return Candidate(
        "write_program", "repeat_accumulate",
        _ask(rng, f"Écris un programme où `{var}` démarre à {depart}. "
                  f"Répète {n} fois : ajoute {pas} à `{var}` et affiche "
                  f"`étape <numéro> : <{var}>` (numéro à partir de 1). "
                  f"À la fin, affiche `{var}=<{var}>`."),
        code, trace + [f"{var}={depart + pas * n}"], _answer(rng, code))


def _write_while_drain(rng):
    var = rng.choice(["réserve", "charge", "quota", "solde", "butin"])
    depart, pas = rng.randint(35, 300), rng.randint(3, 17)
    seuil = rng.randint(0, 25)
    reste, tours = depart, 0
    while reste > seuil:
        reste -= pas
        tours += 1
    code = _prog(
        f"{var} = {depart}\ntours = 0\n%% {var} > {seuil} ->\n"
        f"    {var} = {var} - {pas}\n"
        f"    tours = tours + 1\n"
        f'! "tours={{tours}} {var}={{{var}}}"')
    return Candidate(
        "write_program", "while_drain",
        _ask(rng, f"Avec une boucle WHILE : `{var}` commence à {depart}. "
                  f"Tant que `{var}` dépasse {seuil}, retire-lui {pas} et "
                  f"compte un tour de plus. Affiche ensuite exactement "
                  f"`tours=<tours> {var}=<{var}>`."),
        code, [f"tours={tours} {var}={reste}"], _answer(rng, code))


def _write_function_two_args(rng):
    fn = rng.choice(_FUNCS)
    k, c = rng.randint(2, 12), rng.randint(1, 30)
    a1, b1 = rng.randint(2, 40), rng.randint(1, 40)
    a2, b2 = rng.randint(2, 40), rng.randint(1, 40)
    code = _prog(
        f"DEF {fn}(a, b) ->\n    _retour = a * {k} + b + {c}\n"
        f"CALL {fn}({a1}, {b1}) -> premier\n"
        f"CALL {fn}({a2}, {b2}) -> second\n"
        f'! "premier={{premier}} second={{second}}"')
    return Candidate(
        "write_program", "function_two_args",
        _ask(rng, f"Définis une fonction `{fn}` à deux paramètres a et b "
                  f"qui renvoie a * {k} + b + {c}. Appelle-la avec "
                  f"({a1}, {b1}) puis avec ({a2}, {b2}), et affiche "
                  f"`premier=<résultat> second=<résultat>` sur une ligne."),
        code,
        [f"premier={a1 * k + b1 + c} second={a2 * k + b2 + c}"],
        _answer(rng, code))


def _write_array_stats(rng):
    vals = [rng.randint(2, 80) for _ in range(5)]
    nom = rng.choice(["relevés2", "mesures2", "jauges", "charges", "paliers"])
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\n"
        "i = 0\nsomme = 0\nmaximum = 0\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        "    somme = somme + v\n"
        "    ~ v > maximum ->\n"
        "        maximum = v\n"
        "    i = i + 1\n"
        '! "somme={somme} maximum={maximum} n={n}"')
    return Candidate(
        "write_program", "array_sum_max",
        _ask(rng, f"Stocke {', '.join(map(str, vals))} dans un tableau "
                  f"`{nom}`. Parcours-le avec une boucle WHILE et un "
                  f"indice, calcule la somme et le maximum, puis affiche "
                  f"`somme=<somme> maximum=<maximum> n=<taille>`."),
        code, [f"somme={sum(vals)} maximum={max(vals)} n=5"],
        _answer(rng, code))


def _write_string_ops(rng):
    mot_a, mot_b = rng.sample(_WORDS, 2)
    k = rng.randint(2, 4)
    code = _prog(
        f'premier = "{mot_a}"\nsecond = "{mot_b}"\n'
        "STR.LEN premier -> la\nSTR.LEN second -> lb\n"
        "STR.UPPER premier -> maj\n"
        f"STR.SLICE premier -> 0 -> {k} -> début\n"
        '! "{maj} ({la}) / {second} ({lb}) / début={début}"')
    return Candidate(
        "write_program", "string_ops",
        _ask(rng, f"Programme sur les chaînes : premier vaut "
                  f"« {mot_a} », second vaut « {mot_b} ». Affiche sur une "
                  f"ligne `<PREMIER EN MAJUSCULES> (<sa longueur>) / "
                  f"<second> (<sa longueur>) / début=<{k} premières "
                  f"lettres de premier>`."),
        code,
        [f"{mot_a.upper()} ({len(mot_a)}) / {mot_b} ({len(mot_b)}) / "
         f"début={mot_a[:k]}"],
        _answer(rng, code))


def _write_string_contains(rng):
    mot = rng.choice(_WORDS)
    personne = rng.choice(_PEOPLE)
    if rng.random() < 0.5:
        debut = rng.randint(0, max(0, len(mot) - 3))
        fragment = mot[debut:debut + 3]
    else:
        fragment = rng.choice(["zz", "qx", "w", "yy", "kk"])
    present = fragment in mot
    lettre_a, lettre_b = rng.sample("aeioustnrl", 2)
    remplace = mot.replace(lettre_a, lettre_b)
    code = _prog(
        f'mot = "{mot}"\n'
        f'STR.CONTAINS mot -> "{fragment}" -> présent\n'
        "~ présent ->\n"
        f'    ! "{personne} : fragment trouvé"\n'
        "|| ->\n"
        f'    ! "{personne} : fragment absent"\n'
        f'STR.REPLACE mot -> "{lettre_a}" -> "{lettre_b}" -> variante\n'
        '! "variante={variante}"')
    verdict = "fragment trouvé" if present else "fragment absent"
    return Candidate(
        "write_program", "string_contains_replace",
        _ask(rng, f"Le mot est « {mot} ». Cherche si le fragment "
                  f"« {fragment} » s'y trouve : affiche "
                  f"`{personne} : fragment trouvé` si oui, "
                  f"`{personne} : fragment absent` sinon. Remplace "
                  f"ensuite chaque « {lettre_a} » du mot par "
                  f"« {lettre_b} » et affiche `variante=<mot modifié>`."),
        code, [f"{personne} : {verdict}", f"variante={remplace}"],
        _answer(rng, code))


def _write_modulo(rng):
    depart = rng.randint(0, 30)
    n = rng.randint(6, 20)
    d = rng.choice([3, 4, 5, 6])
    trace = []
    for i in range(depart + 1, depart + n + 1):
        trace.append(f"{i} : multiple de {d}" if i % d == 0
                     else f"{i} : autre")
    code = _prog(
        f"i = {depart}\n% {n} ->\n"
        "    i = i + 1\n"
        f"    ~ i % {d} == 0 ->\n"
        f'        ! "{{i}} : multiple de {d}"\n'
        "    || ->\n"
        '        ! "{i} : autre"')
    return Candidate(
        "write_program", "modulo_classify",
        _ask(rng, f"Pour chaque nombre de {depart + 1} à {depart + n} "
                  f"(dans l'ordre), affiche `<nombre> : multiple de {d}` "
                  f"si le nombre est divisible par {d}, sinon "
                  f"`<nombre> : autre`."),
        code, trace, _answer(rng, code))


def _write_grid(rng):
    lignes, colonnes = rng.randint(2, 8), rng.randint(2, 8)
    base = rng.randint(0, 15)
    trace = [f"{i + base} x {j} = {(i + base) * j}"
             for i in range(1, lignes + 1)
             for j in range(1, colonnes + 1)]
    code = _prog(
        "i = 0\n"
        f"% {lignes} ->\n"
        "    i = i + 1\n"
        "    j = 0\n"
        f"    % {colonnes} ->\n"
        "        j = j + 1\n"
        f"        ligne = i + {base}\n"
        "        produit = ligne * j\n"
        '        ! "{ligne} x {j} = {produit}"')
    return Candidate(
        "write_program", "nested_loops_grid",
        _ask(rng, f"Avec deux boucles imbriquées, affiche la table des "
                  f"produits : pour ligne de {base + 1} à {base + lignes} "
                  f"et, pour chaque ligne, j de 1 à {colonnes}, affiche "
                  f"`<ligne> x <j> = <produit>`."),
        code, trace, _answer(rng, code))


# ---------------------------------------------------------------------------
# fix_bug : programme fautif dans la consigne, version corrigée vérifiée.
# Le code cassé doit échouer ou produire une autre sortie (contrôlé).
# ---------------------------------------------------------------------------

def _fix_candidate(rng, subcategory, goal, broken, fixed, expected):
    sortie = "\n".join(expected)
    instruction = _ask(
        rng,
        f"Ce programme ne fait pas ce qu'il devrait. Objectif : {goal} "
        f"La sortie attendue est exactement :\n{sortie}\n"
        f"Trouve l'erreur, corrige-la et renvoie le programme complet "
        f"corrigé :\n{_block(broken)}")
    return Candidate("fix_bug", subcategory, instruction, fixed, expected,
                     _answer(rng, fixed), broken_code=broken)


def _fix_wrong_operator(rng):
    var = rng.choice(_VARS)
    a, b = rng.randint(12, 95), rng.randint(3, 60)
    if rng.random() < 0.5:
        broken = _prog(f"{var} = {a} - {b}\n! \"{var}={{{var}}}\"")
        fixed = _prog(f"{var} = {a} + {b}\n! \"{var}={{{var}}}\"")
        goal = f"additionner {a} et {b} dans `{var}` et afficher `{var}=<résultat>`."
        expected = [f"{var}={a + b}"]
    else:
        broken = _prog(f"{var} = {a} + {b}\n! \"{var}={{{var}}}\"")
        fixed = _prog(f"{var} = {a} * {b}\n! \"{var}={{{var}}}\"")
        goal = f"multiplier {a} par {b} dans `{var}` et afficher `{var}=<résultat>`."
        expected = [f"{var}={a * b}"]
    return _fix_candidate(rng, "wrong_operator", goal, broken, fixed,
                          expected)


def _fix_off_by_one(rng):
    var = rng.choice(_VARS)
    depart, pas, n = rng.randint(0, 40), rng.randint(2, 15), rng.randint(3, 9)
    def body(count):
        return (f"{var} = {depart}\n% {count} ->\n"
                f"    {var} = {var} + {pas}\n"
                f'    ! "{{{var}}}"')
    broken = _prog(body(n - 1))
    fixed = _prog(body(n))
    expected = [str(depart + pas * i) for i in range(1, n + 1)]
    goal = (f"`{var}` démarre à {depart}, on lui ajoute {pas} à chaque "
            f"tour pendant {n} tours en affichant `{var}` à chaque tour.")
    return _fix_candidate(rng, "off_by_one_loop", goal, broken, fixed,
                          expected)


def _fix_inverted_condition(rng):
    var = rng.choice(_VARS)
    seuil = rng.choice([30, 50, 70, 90, 120])
    valeur = seuil + rng.choice([-25, -10, 10, 25, 40])
    mot_oui, mot_non = rng.choice(
        [("au-dessus du seuil", "sous le seuil"),
         ("quota atteint", "quota manqué"),
         ("réserve suffisante", "réserve faible")])
    attendu = mot_oui if valeur >= seuil else mot_non
    broken = _prog(
        f"{var} = {valeur}\n~ {var} < {seuil} ->\n"
        f'    ! "{mot_oui}"\n|| ->\n    ! "{mot_non}"')
    fixed = _prog(
        f"{var} = {valeur}\n~ {var} >= {seuil} ->\n"
        f'    ! "{mot_oui}"\n|| ->\n    ! "{mot_non}"')
    goal = (f"afficher « {mot_oui} » quand `{var}` ({valeur}) atteint "
            f"au moins {seuil}, sinon « {mot_non} ».")
    return _fix_candidate(rng, "inverted_condition", goal, broken, fixed,
                          [attendu])


def _fix_wrong_initial(rng):
    var = rng.choice(["cumul", "butin", "solde", "jauge"])
    mot = rng.choice(_WORDS)
    pas, n = rng.randint(2, 14), rng.randint(3, 8)
    depart_faux = rng.randint(1, 20)
    broken = _prog(
        f"{var} = {depart_faux}\n% {n} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'! "{mot} : {var}={{{var}}}"')
    fixed = _prog(
        f"{var} = 0\n% {n} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'! "{mot} : {var}={{{var}}}"')
    goal = (f"partir de `{var}` = 0, ajouter {pas} pendant {n} tours, "
            f"puis afficher `{mot} : {var}=<valeur>`.")
    return _fix_candidate(rng, "wrong_initial_value", goal, broken, fixed,
                          [f"{mot} : {var}={pas * n}"])


def _fix_missing_indent(rng):
    var = rng.choice(_VARS)
    valeur, seuil = rng.randint(55, 140), rng.choice([40, 60, 80])
    mot = rng.choice(_WORDS)
    broken = _prog(
        f"{var} = {valeur}\n~ {var} >= {seuil} ->\n! \"{mot}\"\n")
    fixed = _prog(
        f"{var} = {valeur}\n~ {var} >= {seuil} ->\n    ! \"{mot}\"\n")
    expected = [mot] if valeur >= seuil else []
    goal = (f"afficher « {mot} » quand `{var}` ({valeur}) atteint au "
            f"moins {seuil}. Le programme actuel ne démarre même pas.")
    return _fix_candidate(rng, "missing_block_indent", goal, broken, fixed,
                          expected)


def _fix_wrong_index(rng):
    vals = rng.sample(range(3, 90), 4)
    nom = rng.choice(["jauges", "charges", "paliers", "mesures2"])
    broken = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.GET {nom} -> 0 -> choisi\n"
        '! "dernier={choisi}"')
    fixed = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.GET {nom} -> 3 -> choisi\n"
        '! "dernier={choisi}"')
    goal = (f"afficher le dernier élément du tableau `{nom}` sous la "
            f"forme `dernier=<valeur>`.")
    return _fix_candidate(rng, "wrong_array_index", goal, broken, fixed,
                          [f"dernier={vals[3]}"])


def _fix_function_return(rng):
    fn = rng.choice(_FUNCS)
    k, arg = rng.randint(3, 12), rng.randint(3, 40)
    broken = _prog(
        f"DEF {fn}(n) ->\n    _retour = n + {k}\n"
        f"CALL {fn}({arg}) -> r\n! \"résultat={{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k}\n"
        f"CALL {fn}({arg}) -> r\n! \"résultat={{r}}\"")
    goal = (f"la fonction `{fn}` doit multiplier son argument par {k} ; "
            f"on l'appelle avec {arg} et on affiche `résultat=<valeur>`.")
    return _fix_candidate(rng, "wrong_function_return", goal, broken, fixed,
                          [f"résultat={arg * k}"])


def _fix_while_direction(rng):
    var = rng.choice(["reste", "charge", "réserve", "quota"])
    depart, pas = rng.randint(30, 160), rng.randint(3, 13)
    reste, tours = depart, 0
    while reste > 0:
        reste -= pas
        tours += 1
    broken = _prog(
        f"{var} = {depart}\ntours = 0\n%% {var} < 0 ->\n"
        f"    {var} = {var} - {pas}\n"
        "    tours = tours + 1\n"
        f'! "tours={{tours}} {var}={{{var}}}"')
    fixed = _prog(
        f"{var} = {depart}\ntours = 0\n%% {var} > 0 ->\n"
        f"    {var} = {var} - {pas}\n"
        "    tours = tours + 1\n"
        f'! "tours={{tours}} {var}={{{var}}}"')
    goal = (f"`{var}` commence à {depart} ; tant qu'il est strictement "
            f"positif, retire {pas} et compte un tour, puis affiche "
            f"`tours=<tours> {var}=<{var}>`.")
    return _fix_candidate(rng, "while_condition_direction", goal, broken,
                          fixed, [f"tours={tours} {var}={reste}"])


# ---------------------------------------------------------------------------
# complete_function : squelette avec TODO, fonction à compléter.
# ---------------------------------------------------------------------------

def _complete_candidate(rng, subcategory, description, stub, fixed,
                        expected):
    instruction = _ask(
        rng,
        f"Complète la fonction de ce programme : {description} "
        f"Garde le reste du programme inchangé et renvoie le programme "
        f"complet :\n{_block(stub)}")
    return Candidate("complete_function", subcategory, instruction, fixed,
                     expected, _answer(rng, fixed))


def _complete_affine(rng):
    fn = rng.choice(_FUNCS)
    k, c, arg = rng.randint(2, 13), rng.randint(1, 40), rng.randint(2, 45)
    stub = _prog(
        f"# TODO : renvoyer n * {k} + {c}\n"
        f"DEF {fn}(n) ->\n    _retour = n\n"
        f"CALL {fn}({arg}) -> r\n! \"{fn}({arg})={{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({arg}) -> r\n! \"{fn}({arg})={{r}}\"")
    return _complete_candidate(
        rng, "affine",
        f"`{fn}` doit renvoyer n * {k} + {c}.", stub, fixed,
        [f"{fn}({arg})={arg * k + c}"])


def _complete_square(rng):
    fn = rng.choice(_FUNCS)
    c, arg = rng.randint(1, 30), rng.randint(2, 20)
    stub = _prog(
        f"# TODO : renvoyer le carré de n, plus {c}\n"
        f"DEF {fn}(n) ->\n    _retour = 0\n"
        f"CALL {fn}({arg}) -> r\n! \"carré décalé : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * n + {c}\n"
        f"CALL {fn}({arg}) -> r\n! \"carré décalé : {{r}}\"")
    return _complete_candidate(
        rng, "square_plus",
        f"`{fn}` doit renvoyer n * n + {c}.", stub, fixed,
        [f"carré décalé : {arg * arg + c}"])


def _complete_tiered(rng):
    fn = rng.choice(_FUNCS)
    seuil = rng.choice([20, 30, 40, 50, 60])
    bonus_haut, bonus_bas = rng.randint(8, 30), rng.randint(1, 7)
    arg = seuil + rng.choice([-15, -5, 5, 15, 30])
    resultat = arg + (bonus_haut if arg >= seuil else bonus_bas)
    stub = _prog(
        f"# TODO : bonus de {bonus_haut} si n >= {seuil}, sinon {bonus_bas}\n"
        f"DEF {fn}(n) ->\n    _retour = n\n"
        f"CALL {fn}({arg}) -> r\n! \"avec bonus : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        f"    ~ n >= {seuil} ->\n"
        f"        _retour = n + {bonus_haut}\n"
        "    || ->\n"
        f"        _retour = n + {bonus_bas}\n"
        f"CALL {fn}({arg}) -> r\n! \"avec bonus : {{r}}\"")
    return _complete_candidate(
        rng, "tiered_bonus",
        f"`{fn}` ajoute {bonus_haut} à n quand n >= {seuil}, et "
        f"{bonus_bas} sinon.", stub, fixed,
        [f"avec bonus : {resultat}"])


def _complete_sum_loop(rng):
    fn = rng.choice(_FUNCS)
    arg = rng.randint(3, 14)
    k = rng.randint(2, 9)
    stub = _prog(
        f"# TODO : renvoyer {k} * (1 + 2 + ... + n)\n"
        f"DEF {fn}(n) ->\n    _retour = 0\n"
        f"CALL {fn}({arg}) -> r\n! \"somme pondérée jusqu'à {arg} : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        "    cumul = 0\n"
        "    i = 0\n"
        "    % n ->\n"
        "        i = i + 1\n"
        f"        cumul = cumul + i * {k}\n"
        "    _retour = cumul\n"
        f"CALL {fn}({arg}) -> r\n! \"somme pondérée jusqu'à {arg} : {{r}}\"")
    return _complete_candidate(
        rng, "sum_loop_inside",
        f"`{fn}` doit renvoyer {k} * (1 + 2 + ... + n), calculée avec "
        f"une boucle `% n ->` dans la fonction.", stub, fixed,
        [f"somme pondérée jusqu'à {arg} : {k * arg * (arg + 1) // 2}"])


def _complete_max_two(rng):
    fn = rng.choice(_FUNCS)
    a, b = rng.sample(range(2, 95), 2)
    stub = _prog(
        "# TODO : renvoyer le plus grand des deux paramètres\n"
        f"DEF {fn}(a, b) ->\n    _retour = a\n"
        f"CALL {fn}({a}, {b}) -> r\n! \"le plus grand : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(a, b) ->\n"
        "    ~ a >= b ->\n"
        "        _retour = a\n"
        "    || ->\n"
        "        _retour = b\n"
        f"CALL {fn}({a}, {b}) -> r\n! \"le plus grand : {{r}}\"")
    return _complete_candidate(
        rng, "max_of_two",
        f"`{fn}` doit renvoyer le plus grand de ses deux paramètres.",
        stub, fixed, [f"le plus grand : {max(a, b)}"])


def _complete_string_length(rng):
    fn = rng.choice(_FUNCS)
    mot = rng.choice(_WORDS)
    bonus = rng.randint(1, 12)
    stub = _prog(
        f"# TODO : renvoyer la longueur du mot, plus {bonus}\n"
        f"DEF {fn}(mot) ->\n    _retour = 0\n"
        f'CALL {fn}("{mot}") -> r\n! "longueur majorée : {{r}}"')
    fixed = _prog(
        f"DEF {fn}(mot) ->\n"
        "    STR.LEN mot -> taille\n"
        f"    _retour = taille + {bonus}\n"
        f'CALL {fn}("{mot}") -> r\n! "longueur majorée : {{r}}"')
    return _complete_candidate(
        rng, "string_length_plus",
        f"`{fn}` reçoit un mot et renvoie sa longueur plus {bonus} "
        f"(utilise `STR.LEN`).", stub, fixed,
        [f"longueur majorée : {len(mot) + bonus}"])


def _complete_while_steps(rng):
    fn = rng.choice(_FUNCS)
    pas = rng.randint(2, 9)
    depart = rng.randint(15, 90)
    reste, tours = depart, 0
    while reste > pas:
        reste -= pas
        tours += 1
    stub = _prog(
        f"# TODO : compter les retraits de {pas} jusqu'à <= {pas}\n"
        f"DEF {fn}(n) ->\n    _retour = 0\n"
        f"CALL {fn}({depart}) -> r\n! \"retraits : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        "    reste = n\n"
        "    tours = 0\n"
        f"    %% reste > {pas} ->\n"
        f"        reste = reste - {pas}\n"
        "        tours = tours + 1\n"
        "    _retour = tours\n"
        f"CALL {fn}({depart}) -> r\n! \"retraits : {{r}}\"")
    return _complete_candidate(
        rng, "while_steps_inside",
        f"`{fn}` compte combien de fois on peut retirer {pas} à n "
        f"(boucle WHILE) avant d'obtenir une valeur <= {pas}, et "
        f"renvoie ce nombre de retraits.", stub, fixed,
        [f"retraits : {tours}"])


# ---------------------------------------------------------------------------
# explain_code : expliquer un programme vérifié et donner sa sortie exacte.
# ---------------------------------------------------------------------------

def _explain_candidate(rng, subcategory, code, expected, explication):
    amorce = rng.choice([
        "Explique ce programme UVI v7 à un débutant : dis ce que fait "
        "chaque partie importante, puis donne sa sortie exacte, ligne "
        "par ligne.",
        "Que fait ce programme UVI v7, exactement ? Explique chaque "
        "partie importante, puis donne sa sortie exacte, ligne par "
        "ligne.",
        "Je débute en UVI. Peux-tu m'expliquer ce programme pas à pas "
        "et me dire précisément ce qu'il affiche ?",
        "Analyse ce programme UVI v7 : rôle de chaque bloc, puis "
        "sortie exacte ligne par ligne."])
    instruction = amorce + f"\n{_block(code)}"
    sortie = "\n".join(expected) if expected else "(aucune sortie)"
    assistant = (explication + "\n\n" + _block(code) +
                 "\n\nSortie exacte :\n" + sortie)
    return Candidate("explain_code", subcategory, instruction, code,
                     expected, assistant)


def _explain_loop(rng):
    var = rng.choice(_VARS)
    depart, pas, n = rng.randint(1, 40), rng.randint(2, 13), rng.randint(3, 8)
    code = _prog(
        f"{var} = {depart}\n% {n} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'    ! "{var}={{{var}}}"')
    expected = [f"{var}={depart + pas * i}" for i in range(1, n + 1)]
    explication = (
        f"Le programme initialise `{var}` à {depart}, puis la boucle "
        f"`% {n} ->` répète son bloc indenté {n} fois. À chaque tour, "
        f"`{var}` augmente de {pas} et la ligne `!` affiche sa nouvelle "
        f"valeur. On obtient donc {n} lignes, de {depart + pas} à "
        f"{depart + pas * n} par pas de {pas}.")
    return _explain_candidate(rng, "repeat_loop", code, expected,
                              explication)


def _explain_condition(rng):
    var = rng.choice(_VARS)
    seuil = rng.choice([25, 40, 55, 70, 90])
    valeur = seuil + rng.choice([-20, -8, 8, 20, 35])
    mot = rng.choice(_WORDS)
    code = _prog(
        f"{var} = {valeur}\n"
        f"~ {var} >= {seuil} ->\n"
        f'    ! "{mot} : seuil atteint"\n'
        "|| ->\n"
        f'    ! "{mot} : seuil manqué"\n'
        f'! "{var}={{{var}}}"')
    verdict = "seuil atteint" if valeur >= seuil else "seuil manqué"
    expected = [f"{mot} : {verdict}", f"{var}={valeur}"]
    explication = (
        f"`{var}` vaut {valeur}. Le test `~ {var} >= {seuil} ->` "
        f"compare cette valeur au seuil {seuil} : comme {valeur} est "
        f"{'supérieur ou égal' if valeur >= seuil else 'inférieur'} à "
        f"{seuil}, c'est le bloc "
        f"{'du test' if valeur >= seuil else 'de l’alternative `|| ->`'} "
        f"qui s'exécute et affiche « {mot} : {verdict} ». La dernière "
        f"ligne affiche ensuite `{var}` inchangé.")
    return _explain_candidate(rng, "if_else", code, expected, explication)


def _explain_function(rng):
    fn = rng.choice(_FUNCS)
    k, c, arg = rng.randint(2, 11), rng.randint(1, 25), rng.randint(2, 35)
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({arg}) -> r\n"
        f'! "{fn}({arg})={{r}}"')
    explication = (
        f"`DEF {fn}(n) ->` définit une fonction qui prend un paramètre "
        f"`n` et place n * {k} + {c} dans `_retour`, sa valeur de "
        f"retour. `CALL {fn}({arg}) -> r` l'appelle avec {arg} et range "
        f"le résultat ({arg} * {k} + {c} = {arg * k + c}) dans `r`, "
        f"que la dernière ligne affiche.")
    return _explain_candidate(rng, "function_call", code,
                              [f"{fn}({arg})={arg * k + c}"], explication)


def _explain_array(rng):
    vals = [rng.randint(2, 70) for _ in range(4)]
    nom = rng.choice(["jauges", "charges", "paliers", "mesures2"])
    ajout = rng.randint(2, 70)
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.PUSH {nom} -> {ajout}\n"
        f"TAB.LEN {nom} -> n\n"
        f"TAB.GET {nom} -> 4 -> dernier\n"
        '! "n={n} dernier={dernier}"')
    explication = (
        f"`TAB {nom} = ...` crée un tableau de {len(vals)} nombres. "
        f"`TAB.PUSH` ajoute {ajout} à la fin, donc `TAB.LEN` donne "
        f"ensuite {len(vals) + 1}. `TAB.GET {nom} -> 4 -> dernier` lit "
        f"l'élément d'indice 4 (le cinquième, car on compte à partir de "
        f"0), c'est-à-dire la valeur ajoutée {ajout}. La dernière ligne "
        f"affiche la taille et ce dernier élément.")
    return _explain_candidate(rng, "array_push_get", code,
                              [f"n=5 dernier={ajout}"], explication)


def _explain_string(rng):
    mot = rng.choice(_WORDS)
    personne = rng.choice(_PEOPLE)
    k = rng.randint(2, 4)
    code = _prog(
        f'mot = "{mot}"\n'
        "STR.LEN mot -> taille\n"
        "STR.UPPER mot -> majuscules\n"
        f"STR.SLICE mot -> 0 -> {k} -> début\n"
        f'! "{personne} a choisi {{majuscules}} ({{taille}} lettres, '
        f'début {{début}})"')
    explication = (
        f"Le programme range « {mot} » dans `mot`. `STR.LEN` mesure sa "
        f"longueur ({len(mot)} lettres) dans `taille`, `STR.UPPER` "
        f"produit sa version en majuscules « {mot.upper()} » dans "
        f"`majuscules`, et `STR.SLICE mot -> 0 -> {k}` extrait ses {k} "
        f"premières lettres « {mot[:k]} » dans `début`. La ligne `!` "
        f"assemble ensuite le message final en insérant ces valeurs "
        f"entre accolades.")
    return _explain_candidate(
        rng, "string_len_upper", code,
        [f"{personne} a choisi {mot.upper()} ({len(mot)} lettres, "
         f"début {mot[:k]})"],
        explication)


def _explain_while(rng):
    var = rng.choice(["reste", "charge", "réserve"])
    depart, pas = rng.randint(20, 120), rng.randint(3, 11)
    reste, tours = depart, 0
    while reste > 0:
        reste -= pas
        tours += 1
    code = _prog(
        f"{var} = {depart}\ntours = 0\n%% {var} > 0 ->\n"
        f"    {var} = {var} - {pas}\n"
        "    tours = tours + 1\n"
        f'! "après {{tours}} tours, {var}={{{var}}}"')
    explication = (
        f"La boucle `%% {var} > 0 ->` (WHILE) répète son bloc tant que "
        f"`{var}` reste strictement positif. En partant de {depart} et "
        f"en retirant {pas} à chaque tour, il faut {tours} tours pour "
        f"passer à {reste}, valeur qui rend la condition fausse et "
        f"arrête la boucle. La dernière ligne affiche le nombre de "
        f"tours et la valeur finale.")
    return _explain_candidate(
        rng, "while_loop", code,
        [f"après {tours} tours, {var}={reste}"], explication)


# ---------------------------------------------------------------------------
# edit_proposal : programme de contexte + changement demandé ; la réponse
# est le programme complet modifié, lignes intactes conservées telles
# quelles (contrôlé), sortie vérifiée et différente de l'originale.
# ---------------------------------------------------------------------------

def _edit_candidate(rng, subcategory, demande, original, edited, expected,
                    preserve_lines):
    instruction = _ask(
        rng,
        f"Voici un programme UVI v7 existant :\n{_block(original)}\n"
        f"Modification demandée : {demande} Ne change rien d'autre : "
        f"conserve toutes les autres lignes exactement telles quelles et "
        f"renvoie le programme complet modifié.")
    return Candidate("edit_proposal", subcategory, instruction, edited,
                     expected, _answer(rng, edited),
                     original_code=original, preserve_lines=preserve_lines)


def _edit_change_threshold(rng):
    var = rng.choice(_VARS)
    ancien = rng.choice([40, 60, 80, 100])
    nouveau = ancien + rng.choice([-30, -20, 20, 30, 45])
    bas, haut = min(ancien, nouveau), max(ancien, nouveau)
    valeur = rng.randint(bas + 1, haut - 1)  # entre les deux seuils
    mot_oui, mot_non = rng.choice(
        [("seuil atteint", "seuil manqué"),
         ("quota validé", "quota en attente"),
         ("réserve ok", "réserve basse")])
    lignes = [f"{var} = {valeur}"]
    original = _prog(
        f"{var} = {valeur}\n~ {var} >= {ancien} ->\n"
        f'    ! "{mot_oui}"\n|| ->\n    ! "{mot_non}"')
    edited = _prog(
        f"{var} = {valeur}\n~ {var} >= {nouveau} ->\n"
        f'    ! "{mot_oui}"\n|| ->\n    ! "{mot_non}"')
    expected = [mot_oui if valeur >= nouveau else mot_non]
    return _edit_candidate(
        rng, "change_threshold",
        f"remplace le seuil {ancien} par {nouveau} dans le test.",
        original, edited, expected,
        lignes + [f'    ! "{mot_oui}"', "|| ->", f'    ! "{mot_non}"'])


def _edit_add_output(rng):
    var = rng.choice(_VARS)
    a, b = rng.randint(5, 80), rng.randint(2, 40)
    mot = rng.choice(_WORDS)
    corps = [f"{var} = {a} + {b}", f'! "{var}={{{var}}}"']
    original = _prog("\n".join(corps))
    edited = _prog("\n".join(corps + [f'! "mot du jour : {mot}"']))
    return _edit_candidate(
        rng, "add_output_line",
        f"ajoute à la toute fin une ligne qui affiche "
        f"« mot du jour : {mot} ».",
        original, edited, [f"{var}={a + b}", f"mot du jour : {mot}"],
        corps)


def _edit_change_label(rng):
    var = rng.choice(_VARS)
    valeur = rng.randint(5, 150)
    ancien_mot, nouveau_mot = rng.sample(_WORDS, 2)
    original = _prog(f"{var} = {valeur}\n"
                     f'! "{ancien_mot} : {{{var}}}"')
    edited = _prog(f"{var} = {valeur}\n"
                   f'! "{nouveau_mot} : {{{var}}}"')
    return _edit_candidate(
        rng, "change_label_text",
        f"dans l'affichage, remplace le libellé « {ancien_mot} » par "
        f"« {nouveau_mot} » (la valeur affichée ne change pas).",
        original, edited, [f"{nouveau_mot} : {valeur}"],
        [f"{var} = {valeur}"])


def _edit_extend_loop(rng):
    var = rng.choice(_VARS)
    depart, pas = rng.randint(0, 30), rng.randint(2, 12)
    n, delta = rng.randint(2, 5), rng.randint(1, 4)
    corps = [f"{var} = {depart}"]
    bloc = [f"    {var} = {var} + {pas}", f'    ! "{{{var}}}"']
    original = _prog("\n".join(corps + [f"% {n} ->"] + bloc))
    edited = _prog("\n".join(corps + [f"% {n + delta} ->"] + bloc))
    expected = [str(depart + pas * i) for i in range(1, n + delta + 1)]
    return _edit_candidate(
        rng, "extend_loop_count",
        f"fais répéter la boucle {n + delta} fois au lieu de {n}.",
        original, edited, expected, corps + bloc)


def _edit_add_push(rng):
    taille = rng.randint(2, 5)
    vals = [rng.randint(2, 70) for _ in range(taille)]
    ajout = rng.randint(2, 70)
    nom = rng.choice(_ARRAYS)
    mot = rng.choice(_WORDS)
    premiere = f"TAB {nom} = {', '.join(map(str, vals))}"
    suite = [f"TAB.LEN {nom} -> n", f'! "{mot} : taille={{n}}"']
    original = _prog("\n".join([premiere] + suite))
    edited = _prog("\n".join(
        [premiere, f"TAB.PUSH {nom} -> {ajout}"] + suite))
    return _edit_candidate(
        rng, "add_array_push",
        f"juste après la création du tableau, ajoute {ajout} à la fin "
        f"de `{nom}` avec `TAB.PUSH`, avant le calcul de la taille.",
        original, edited, [f"{mot} : taille={taille + 1}"],
        [premiere] + suite)


def _edit_change_multiplier(rng):
    fn = rng.choice(_FUNCS)
    ancien, nouveau = rng.sample(range(2, 14), 2)
    arg = rng.randint(2, 40)
    suite = [f"CALL {fn}({arg}) -> r", '! "résultat={r}"']
    original = _prog("\n".join(
        [f"DEF {fn}(n) ->", f"    _retour = n * {ancien}"] + suite))
    edited = _prog("\n".join(
        [f"DEF {fn}(n) ->", f"    _retour = n * {nouveau}"] + suite))
    return _edit_candidate(
        rng, "change_function_multiplier",
        f"la fonction `{fn}` doit multiplier par {nouveau} au lieu de "
        f"{ancien}.",
        original, edited, [f"résultat={arg * nouveau}"],
        [f"DEF {fn}(n) ->"] + suite)


def _edit_add_branch(rng):
    var = rng.choice(_VARS)
    mot = rng.choice(_WORDS)
    seuil = rng.choice([30, 50, 70, 90])
    valeur = seuil + rng.choice([-18, -6, 6, 18, 30])
    corps = [f"{var} = {valeur}", f'! "{mot} : {var}={{{var}}}"']
    original = _prog("\n".join(corps))
    edited = _prog("\n".join(corps + [
        f"~ {var} >= {seuil} ->",
        '    ! "au-dessus du seuil"',
        "|| ->",
        '    ! "sous le seuil"']))
    verdict = "au-dessus du seuil" if valeur >= seuil else "sous le seuil"
    return _edit_candidate(
        rng, "add_condition_branch",
        f"après l'affichage existant, ajoute un test : si `{var}` "
        f"atteint {seuil}, affiche « au-dessus du seuil », sinon "
        f"« sous le seuil ».",
        original, edited, [f"{mot} : {var}={valeur}", verdict], corps)


# ---------------------------------------------------------------------------
# Générateur v2 : formes composées supplémentaires (même vérification
# stricte, même grammaire indentée v7, traces calculées indépendamment).
# ---------------------------------------------------------------------------

def _write_nested_accumulator(rng):
    lignes, colonnes = rng.randint(2, 9), rng.randint(2, 9)
    base = rng.randint(0, 15)
    total = sum(i * j + base
                for i in range(1, lignes + 1)
                for j in range(1, colonnes + 1))
    code = _prog(
        "total = 0\ni = 0\n"
        f"% {lignes} ->\n"
        "    i = i + 1\n"
        "    j = 0\n"
        f"    % {colonnes} ->\n"
        "        j = j + 1\n"
        f"        total = total + i * j + {base}\n"
        '! "total={total}"')
    return Candidate(
        "write_program", "nested_loop_accumulator",
        _ask(rng, f"Avec deux boucles imbriquées : pour i de 1 à "
                  f"{lignes} et, pour chaque i, j de 1 à {colonnes}, "
                  f"ajoute i * j + {base} à un accumulateur `total` "
                  f"initialisé à 0. Affiche à la fin `total=<valeur>`."),
        code, [f"total={total}"], _answer(rng, code))


def _write_loop_filter(rng):
    depart = rng.randint(0, 25)
    n = rng.randint(10, 30)
    d = rng.choice([3, 4, 5, 6, 7])
    retenus = [i for i in range(depart + 1, depart + n + 1) if i % d == 0]
    code = _prog(
        f"i = {depart}\ncompteur = 0\nsomme = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    ~ i % {d} == 0 ->\n"
        "        compteur = compteur + 1\n"
        "        somme = somme + i\n"
        '! "multiples={compteur} somme={somme}"')
    return Candidate(
        "write_program", "loop_filter_count_sum",
        _ask(rng, f"Parcours les nombres de {depart + 1} à "
                  f"{depart + n} avec une boucle. "
                  f"Compte combien sont divisibles par {d} et calcule "
                  f"leur somme, puis affiche "
                  f"`multiples=<compte> somme=<somme>`."),
        code, [f"multiples={len(retenus)} somme={sum(retenus)}"],
        _answer(rng, code))


def _write_clamp_function(rng):
    fn = rng.choice(_FUNCS)
    bas = rng.choice([5, 10, 15, 20, 25])
    haut = bas + rng.choice([20, 30, 40, 50])
    dessous = bas - rng.randint(1, bas + 5)
    milieu = rng.randint(bas + 1, haut - 1)
    dessus = haut + rng.randint(1, 40)
    code = _prog(
        f"DEF {fn}(x) ->\n"
        f"    ~ x < {bas} ->\n"
        f"        _retour = {bas}\n"
        "    || ->\n"
        f"        ~ x > {haut} ->\n"
        f"            _retour = {haut}\n"
        "        || ->\n"
        "            _retour = x\n"
        f"CALL {fn}({dessous}) -> a\n"
        f"CALL {fn}({milieu}) -> b\n"
        f"CALL {fn}({dessus}) -> c\n"
        '! "borné : {a} {b} {c}"')
    return Candidate(
        "write_program", "function_guard_clamp",
        _ask(rng, f"Définis une fonction `{fn}` qui borne son argument "
                  f"x entre {bas} et {haut} : elle renvoie {bas} si "
                  f"x < {bas}, {haut} si x > {haut}, et x sinon. "
                  f"Appelle-la avec {dessous}, {milieu} puis {dessus}, "
                  f"et affiche `borné : <a> <b> <c>` sur une ligne."),
        code, [f"borné : {bas} {milieu} {haut}"], _answer(rng, code))


def _write_function_three_args(rng):
    fn = rng.choice(_FUNCS)
    k1, k2 = rng.randint(2, 9), rng.randint(2, 9)
    args = [(rng.randint(1, 30), rng.randint(1, 30), rng.randint(1, 20))
            for _ in range(2)]
    lignes = [f"DEF {fn}(a, b, c) ->",
              f"    _retour = a * {k1} + b * {k2} - c"]
    resultats = []
    for idx, (a, b, c) in enumerate(args):
        dest = "premier" if idx == 0 else "second"
        lignes.append(f"CALL {fn}({a}, {b}, {c}) -> {dest}")
        resultats.append(a * k1 + b * k2 - c)
    lignes.append('! "premier={premier} second={second}"')
    code = _prog("\n".join(lignes))
    return Candidate(
        "write_program", "function_three_args",
        _ask(rng, f"Définis une fonction `{fn}` à trois paramètres "
                  f"a, b et c qui renvoie a * {k1} + b * {k2} - c. "
                  f"Appelle-la avec {args[0]} puis avec {args[1]}, et "
                  f"affiche `premier=<résultat> second=<résultat>`."),
        code,
        [f"premier={resultats[0]} second={resultats[1]}"],
        _answer(rng, code))


def _write_array_filter(rng):
    vals = [rng.randint(2, 95) for _ in range(rng.randint(5, 8))]
    nom = rng.choice(_ARRAYS)
    seuil = rng.choice([25, 40, 50, 60, 75])
    retenus = [v for v in vals if v >= seuil]
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\n"
        "i = 0\ncompteur = 0\nsomme = 0\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        f"    ~ v >= {seuil} ->\n"
        "        compteur = compteur + 1\n"
        "        somme = somme + v\n"
        "    i = i + 1\n"
        '! "retenus={compteur} somme={somme}"')
    return Candidate(
        "write_program", "array_filter_count",
        _ask(rng, f"Stocke {', '.join(map(str, vals))} dans un tableau "
                  f"`{nom}`. Parcours-le avec une boucle WHILE : compte "
                  f"les valeurs qui atteignent au moins {seuil} et "
                  f"calcule leur somme. Affiche "
                  f"`retenus=<compte> somme=<somme>`."),
        code, [f"retenus={len(retenus)} somme={sum(retenus)}"],
        _answer(rng, code))


def _write_array_min_max(rng):
    vals = rng.sample(range(2, 120), rng.randint(5, 8))
    nom = rng.choice(_ARRAYS)
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\n"
        f"TAB.GET {nom} -> 0 -> minimum\n"
        f"TAB.GET {nom} -> 0 -> maximum\n"
        "i = 1\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        "    ~ v < minimum ->\n"
        "        minimum = v\n"
        "    ~ v > maximum ->\n"
        "        maximum = v\n"
        "    i = i + 1\n"
        "ecart = maximum - minimum\n"
        '! "min={minimum} max={maximum} écart={ecart}"')
    return Candidate(
        "write_program", "array_min_max_range",
        _ask(rng, f"Stocke {', '.join(map(str, vals))} dans un tableau "
                  f"`{nom}`. En le parcourant avec une boucle WHILE "
                  f"(minimum et maximum initialisés au premier élément), "
                  f"trouve le minimum, le maximum et leur écart, puis "
                  f"affiche `min=<min> max=<max> écart=<max-min>`."),
        code,
        [f"min={min(vals)} max={max(vals)} écart={max(vals) - min(vals)}"],
        _answer(rng, code))


def _write_array_build(rng):
    n = rng.randint(3, 9)
    k = rng.randint(2, 9)
    base = rng.randint(0, 20)
    nom = rng.choice(_ARRAYS)
    valeurs = [i * k + base for i in range(1, n + 1)]
    code = _prog(
        f"TAB.CREATE {nom}\n"
        "i = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    valeur = i * {k} + {base}\n"
        f"    TAB.PUSH {nom} -> valeur\n"
        f"TAB.LEN {nom} -> taille\n"
        f"TAB.GET {nom} -> 0 -> premier\n"
        f"TAB.GET {nom} -> {n - 1} -> dernier\n"
        '! "taille={taille} premier={premier} dernier={dernier}"')
    return Candidate(
        "write_program", "array_build_push_loop",
        _ask(rng, f"Crée un tableau vide `{nom}` avec `TAB.CREATE`. "
                  f"Avec une boucle, ajoute-lui successivement les "
                  f"valeurs i * {k} + {base} pour i de 1 à {n} : "
                  f"{k + base}, {2 * k + base}, ..., {n * k + base} "
                  f"({n} valeurs, avec `TAB.PUSH`). Affiche ensuite "
                  f"`taille=<taille> premier=<premier> "
                  f"dernier=<dernier>`."),
        code,
        [f"taille={n} premier={valeurs[0]} dernier={valeurs[-1]}"],
        _answer(rng, code))


def _write_string_build(rng):
    mot = rng.choice(_WORDS)
    sep = rng.choice(["-", "*", "/", "_"])
    n = rng.randint(2, 6)
    phrase = (mot + sep) * n
    code = _prog(
        'phrase = ""\n'
        f"% {n} ->\n"
        f'    phrase = phrase + "{mot}" + "{sep}"\n'
        "STR.LEN phrase -> longueur\n"
        '! "{phrase} ({longueur})"')
    return Candidate(
        "write_program", "string_build_repeat",
        _ask(rng, f"Construis une chaîne en répétant {n} fois le motif "
                  f"« {mot}{sep} » par concaténation dans une boucle "
                  f"(pars d'une chaîne vide). Affiche la chaîne obtenue "
                  f"suivie de sa longueur entre parenthèses, sous la "
                  f"forme `<chaîne> (<longueur>)`."),
        code, [f"{phrase} ({len(phrase)})"], _answer(rng, code))


def _write_string_checks(rng):
    mot = rng.choice(_WORDS)
    prefixe = mot[:2] if rng.random() < 0.6 else rng.choice(["zz", "qx", "w"])
    suffixe = mot[-2:] if rng.random() < 0.6 else rng.choice(["zz", "yy"])
    debut = rng.randint(0, max(0, len(mot) - 3))
    fragment = mot[debut:debut + 3]
    code = _prog(
        f'mot = "{mot}"\n'
        f'STR.STARTS mot -> "{prefixe}" -> debut_ok\n'
        f'STR.ENDS mot -> "{suffixe}" -> fin_ok\n'
        f'STR.INDEX mot -> "{fragment}" -> position\n'
        '! "début={debut_ok} fin={fin_ok} position={position}"')
    return Candidate(
        "write_program", "string_starts_ends_index",
        _ask(rng, f"Le mot est « {mot} ». Teste s'il commence par "
                  f"« {prefixe} » (`STR.STARTS`), s'il se termine par "
                  f"« {suffixe} » (`STR.ENDS`), et cherche la position "
                  f"du fragment « {fragment} » (`STR.INDEX`). Affiche "
                  f"`début=<True/False> fin=<True/False> "
                  f"position=<position>` sur une ligne."),
        code,
        [f"début={mot.startswith(prefixe)} fin={mot.endswith(suffixe)} "
         f"position={mot.index(fragment)}"],
        _answer(rng, code))


def _write_while_guard(rng):
    var = rng.choice(["réserve", "charge", "quota", "solde", "stock"])
    depart, pas = rng.randint(60, 320), rng.randint(4, 19)
    seuil = rng.randint(0, 30)
    necessaires = 0
    reste = depart
    while reste > seuil:
        reste -= pas
        necessaires += 1
    max_tours = max(1, necessaires + rng.choice([-3, -1, 0, 2, 5]))
    reste, tours = depart, 0
    while reste > seuil and tours < max_tours:
        reste -= pas
        tours += 1
    verdict = "objectif atteint" if reste <= seuil else "limite de tours"
    code = _prog(
        f"{var} = {depart}\ntours = 0\n"
        f"%% {var} > {seuil} and tours < {max_tours} ->\n"
        f"    {var} = {var} - {pas}\n"
        "    tours = tours + 1\n"
        f'! "tours={{tours}} {var}={{{var}}}"\n'
        f"~ {var} <= {seuil} ->\n"
        '    ! "objectif atteint"\n'
        "|| ->\n"
        '    ! "limite de tours"')
    return Candidate(
        "write_program", "while_compound_guard",
        _ask(rng, f"`{var}` commence à {depart}. Avec une boucle WHILE "
                  f"à condition composée, retire {pas} à `{var}` tant "
                  f"qu'il dépasse {seuil} ET que le nombre de tours "
                  f"reste inférieur à {max_tours}. Affiche "
                  f"`tours=<tours> {var}=<{var}>`, puis « objectif "
                  f"atteint » si `{var}` est descendu à {seuil} ou "
                  f"moins, sinon « limite de tours »."),
        code, [f"tours={tours} {var}={reste}", verdict],
        _answer(rng, code))


def _write_crossing(rng):
    var = rng.choice(["cumul", "score", "points", "niveau", "compte"])
    depart = rng.randint(0, 40)
    pas = rng.randint(3, 17)
    cible = depart + rng.randint(20, 160)
    valeur, tours = depart, 0
    while valeur < cible:
        valeur += pas
        tours += 1
    code = _prog(
        f"{var} = {depart}\ntours = 0\n"
        f"%% {var} < {cible} ->\n"
        f"    {var} = {var} + {pas}\n"
        "    tours = tours + 1\n"
        f'! "cible {cible} atteinte en {{tours}} tours : {var}={{{var}}}"')
    return Candidate(
        "write_program", "accumulator_threshold_crossing",
        _ask(rng, f"`{var}` démarre à {depart}. Ajoute-lui {pas} à "
                  f"chaque tour de boucle WHILE jusqu'à atteindre ou "
                  f"dépasser {cible}, en comptant les tours. Affiche "
                  f"`cible {cible} atteinte en <tours> tours : "
                  f"{var}=<valeur>`."),
        code,
        [f"cible {cible} atteinte en {tours} tours : {var}={valeur}"],
        _answer(rng, code))


def _write_composed_report(rng):
    personne = rng.choice(_PEOPLE)
    mot = rng.choice(_WORDS)
    fn = rng.choice(_FUNCS)
    k, c = rng.randint(2, 9), rng.randint(1, 25)
    base = rng.randint(3, 40)
    seuil = rng.choice([40, 60, 80, 100, 130])
    resultat = base * k + c
    verdict = "objectif atteint" if resultat >= seuil else "objectif manqué"
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({base}) -> resultat\n"
        f'! "{personne} / {mot} : résultat={{resultat}}"\n'
        f"~ resultat >= {seuil} ->\n"
        '    ! "objectif atteint"\n'
        "|| ->\n"
        '    ! "objectif manqué"')
    return Candidate(
        "write_program", "composed_report",
        _ask(rng, f"Programme en trois étapes. 1) Définis une fonction "
                  f"`{fn}` qui renvoie n * {k} + {c}. 2) Appelle-la "
                  f"avec {base} et affiche "
                  f"`{personne} / {mot} : résultat=<résultat>`. "
                  f"3) Si le résultat atteint {seuil}, affiche "
                  f"« objectif atteint », sinon « objectif manqué »."),
        code, [f"{personne} / {mot} : résultat={resultat}", verdict],
        _answer(rng, code))


def _write_array_join(rng):
    mots = rng.sample(_WORDS, 3)
    sep = rng.choice(["-", " / ", "_", " + "])
    phrase = sep.join(mots)
    code = _prog(
        f"TAB mots = {', '.join(chr(34) + m + chr(34) for m in mots)}\n"
        f'STR.JOIN mots -> "{sep}" -> phrase\n'
        "STR.LEN phrase -> longueur\n"
        "STR.UPPER phrase -> majuscules\n"
        '! "{phrase} ({longueur})"\n'
        '! "{majuscules}"')
    return Candidate(
        "write_program", "array_string_join",
        _ask(rng, f"Stocke les mots « {mots[0]} », « {mots[1]} » et "
                  f"« {mots[2]} » dans un tableau `mots`. Joins-les "
                  f"avec le séparateur « {sep} » (`STR.JOIN`), affiche "
                  f"`<phrase> (<longueur>)`, puis la phrase en "
                  f"majuscules sur la ligne suivante."),
        code, [f"{phrase} ({len(phrase)})", phrase.upper()],
        _answer(rng, code))


def _write_string_scan(rng):
    mot = rng.choice(_WORDS)
    personne = rng.choice(_PEOPLE)
    lettre = rng.choice(sorted(set(mot))) if rng.random() < 0.7 \
        else rng.choice("zqxywk")
    compte = mot.count(lettre)
    code = _prog(
        f'mot = "{mot}"\n'
        "STR.LEN mot -> n\n"
        "i = 0\ncompteur = 0\n"
        "%% i < n ->\n"
        "    j = i + 1\n"
        "    STR.SLICE mot -> i -> j -> lettre\n"
        f'    ~ lettre == "{lettre}" ->\n'
        "        compteur = compteur + 1\n"
        "    i = i + 1\n"
        f'! "{personne} : lettre {lettre} : {{compteur}} fois"')
    return Candidate(
        "write_program", "string_scan_count_letter",
        _ask(rng, f"Le mot est « {mot} ». Parcours-le lettre par "
                  f"lettre avec une boucle WHILE et `STR.SLICE` "
                  f"(extrait la lettre d'indice i), compte les "
                  f"occurrences de la lettre « {lettre} », puis "
                  f"affiche `{personne} : lettre {lettre} : <compte> "
                  f"fois`."),
        code, [f"{personne} : lettre {lettre} : {compte} fois"],
        _answer(rng, code))


def _write_recursive_sum(rng):
    fn = rng.choice(_FUNCS)
    n1, n2 = rng.sample(range(3, 16), 2)
    code = _prog(
        f"DEF {fn}(n) ->\n"
        "    ~ n <= 1 ->\n"
        "        _retour = n\n"
        "    || ->\n"
        f"        CALL {fn}(n - 1) -> precedent\n"
        "        _retour = n + precedent\n"
        f"CALL {fn}({n1}) -> premier\n"
        f"CALL {fn}({n2}) -> second\n"
        '! "sommes : {premier} et {second}"')
    return Candidate(
        "write_program", "recursive_function_sum",
        _ask(rng, f"Définis une fonction récursive `{fn}` qui renvoie "
                  f"la somme 1 + 2 + ... + n : si n <= 1, elle renvoie "
                  f"n, sinon elle s'appelle avec n - 1 et ajoute n au "
                  f"résultat. Appelle-la avec {n1} puis {n2} et "
                  f"affiche `sommes : <premier> et <second>`."),
        code,
        [f"sommes : {n1 * (n1 + 1) // 2} et {n2 * (n2 + 1) // 2}"],
        _answer(rng, code))


# fix_bug v2 : erreurs composées (accumulateur, garde, ordre, imbrication).

def _fix_accumulator_update(rng):
    n = rng.randint(4, 14)
    k = rng.randint(2, 12)
    base = rng.randint(0, 15)
    somme = k * n * (n + 1) // 2 + base * n
    broken = _prog(
        "i = 0\ntotal = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    total = i * {k} + {base}\n"
        '! "total={total}"')
    fixed = _prog(
        "i = 0\ntotal = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    total = total + i * {k} + {base}\n"
        '! "total={total}"')
    goal = (f"additionner dans `total` les valeurs i * {k} + {base} "
            f"pour i de "
            f"1 à {n}, puis afficher `total=<somme>`.")
    return _fix_candidate(rng, "wrong_accumulator_update", goal, broken,
                          fixed, [f"total={somme}"])


def _fix_counter_step(rng):
    var = rng.choice(_VARS)
    depart, pas, n = rng.randint(0, 40), rng.randint(2, 14), rng.randint(3, 9)
    def body(step):
        return (f"{var} = {depart}\nétape = 0\n% {n} ->\n"
                f"    étape = étape + {step}\n"
                f"    {var} = {var} + {pas}\n"
                f'    ! "étape {{étape}} : {{{var}}}"')
    broken, fixed = _prog(body(2)), _prog(body(1))
    expected = [f"étape {i} : {depart + pas * i}"
                for i in range(1, n + 1)]
    goal = (f"`{var}` démarre à {depart} ; à chaque tour (il y en a "
            f"{n}), le numéro d'étape augmente de 1, `{var}` augmente "
            f"de {pas}, et on affiche `étape <numéro> : <{var}>`.")
    return _fix_candidate(rng, "wrong_counter_step", goal, broken, fixed,
                          expected)


def _fix_swapped_args(rng):
    fn = rng.choice(_FUNCS)
    k = rng.randint(3, 12)
    a, b = rng.sample(range(2, 45), 2)
    broken = _prog(
        f"DEF {fn}(a, b) ->\n    _retour = a * {k} - b\n"
        f"CALL {fn}({b}, {a}) -> r\n! \"résultat={{r}}\"")
    fixed = _prog(
        f"DEF {fn}(a, b) ->\n    _retour = a * {k} - b\n"
        f"CALL {fn}({a}, {b}) -> r\n! \"résultat={{r}}\"")
    goal = (f"appeler `{fn}` (qui renvoie a * {k} - b) avec a = {a} "
            f"et b = {b}, dans cet ordre, et afficher "
            f"`résultat=<valeur>`.")
    return _fix_candidate(rng, "swapped_function_args", goal, broken,
                          fixed, [f"résultat={a * k - b}"])


def _fix_string_case_op(rng):
    mot = rng.choice(_WORDS)
    personne = rng.choice(_PEOPLE)
    broken = _prog(
        f'mot = "{mot}"\nSTR.LOWER mot -> transforme\n'
        f'! "{personne} : {{transforme}}"')
    fixed = _prog(
        f'mot = "{mot}"\nSTR.UPPER mot -> transforme\n'
        f'! "{personne} : {{transforme}}"')
    goal = (f"afficher le mot « {mot} » en MAJUSCULES sous la forme "
            f"`{personne} : <MOT>`.")
    return _fix_candidate(rng, "wrong_string_case_op", goal, broken,
                          fixed, [f"{personne} : {mot.upper()}"])


def _fix_zero_guard(rng):
    total = rng.randint(3, 60) * rng.choice([5, 10, 15, 20, 25, 30])
    mot = rng.choice(_WORDS)
    broken = _prog(
        "parts = 0\n"
        f"part = {total} / parts\n"
        f'! "{mot} : part={{part}}"')
    fixed = _prog(
        "parts = 0\n"
        "~ parts != 0 ->\n"
        f"    part = {total} / parts\n"
        f'    ! "{mot} : part={{part}}"\n'
        "|| ->\n"
        f'    ! "{mot} : division évitée, parts vaut 0"')
    goal = (f"partager {total} entre `parts` personnes, mais `parts` "
            f"vaut 0 : le programme doit tester ce cas et afficher "
            f"« {mot} : division évitée, parts vaut 0 » au lieu de "
            f"planter.")
    return _fix_candidate(
        rng, "missing_zero_guard", goal, broken, fixed,
        [f"{mot} : division évitée, parts vaut 0"])


def _fix_len_before_push(rng):
    vals = [rng.randint(2, 70) for _ in range(rng.randint(2, 5))]
    ajout = rng.randint(2, 70)
    nom = rng.choice(_ARRAYS)
    premiere = f"TAB {nom} = {', '.join(map(str, vals))}"
    broken = _prog("\n".join(
        [premiere, f"TAB.LEN {nom} -> n",
         f"TAB.PUSH {nom} -> {ajout}", '! "taille={n}"']))
    fixed = _prog("\n".join(
        [premiere, f"TAB.PUSH {nom} -> {ajout}",
         f"TAB.LEN {nom} -> n", '! "taille={n}"']))
    goal = (f"ajouter {ajout} au tableau `{nom}`, puis afficher sa "
            f"nouvelle taille sous la forme `taille=<taille>`.")
    return _fix_candidate(rng, "len_before_push_ordering", goal, broken,
                          fixed, [f"taille={len(vals) + 1}"])


def _fix_nesting_level(rng):
    n = rng.randint(3, 10)
    k = rng.randint(2, 12)
    base = rng.randint(0, 20)
    broken = _prog(
        "i = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    valeur = i * {k} + {base}\n"
        '! "{i} -> {valeur}"')
    fixed = _prog(
        "i = 0\n"
        f"% {n} ->\n"
        "    i = i + 1\n"
        f"    valeur = i * {k} + {base}\n"
        '    ! "{i} -> {valeur}"')
    expected = [f"{i} -> {i * k + base}" for i in range(1, n + 1)]
    goal = (f"pour i de 1 à {n}, afficher `<i> -> <i * {k} + {base}>` à "
            f"chaque tour de boucle (une ligne par tour).")
    return _fix_candidate(rng, "wrong_nesting_level", goal, broken,
                          fixed, expected)


def _fix_and_or_swap(rng):
    var = rng.choice(_VARS)
    bas, haut = sorted(rng.sample([20, 35, 50, 65, 80, 100], 2))
    valeur = rng.choice([bas - rng.randint(1, 15),
                         haut + rng.randint(1, 25)])
    mot = rng.choice(_WORDS)
    broken = _prog(
        f"{var} = {valeur}\n"
        f"~ {var} < {bas} and {var} > {haut} ->\n"
        f'    ! "{mot} : hors zone"\n'
        "|| ->\n"
        f'    ! "{mot} : dans la zone"')
    fixed = _prog(
        f"{var} = {valeur}\n"
        f"~ {var} < {bas} or {var} > {haut} ->\n"
        f'    ! "{mot} : hors zone"\n'
        "|| ->\n"
        f'    ! "{mot} : dans la zone"')
    goal = (f"afficher « {mot} : hors zone » quand `{var}` ({valeur}) "
            f"est inférieur à {bas} OU supérieur à {haut}, et "
            f"« {mot} : dans la zone » sinon.")
    return _fix_candidate(rng, "and_or_condition_swap", goal, broken,
                          fixed, [f"{mot} : hors zone"])


# complete_function v2 : gardes, boucles internes, récursion, tableaux.

def _complete_clamp(rng):
    fn = rng.choice(_FUNCS)
    bas = rng.choice([5, 10, 15, 20])
    haut = bas + rng.choice([25, 35, 45])
    arg = rng.choice([bas - rng.randint(1, 12),
                      rng.randint(bas + 1, haut - 1),
                      haut + rng.randint(1, 30)])
    resultat = min(max(arg, bas), haut)
    stub = _prog(
        f"# TODO : borner n entre {bas} et {haut}\n"
        f"DEF {fn}(n) ->\n    _retour = n\n"
        f"CALL {fn}({arg}) -> r\n! \"borné : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        f"    ~ n < {bas} ->\n"
        f"        _retour = {bas}\n"
        "    || ->\n"
        f"        ~ n > {haut} ->\n"
        f"            _retour = {haut}\n"
        "        || ->\n"
        "            _retour = n\n"
        f"CALL {fn}({arg}) -> r\n! \"borné : {{r}}\"")
    return _complete_candidate(
        rng, "clamp_inside",
        f"`{fn}` doit borner n entre {bas} et {haut} (renvoyer {bas} "
        f"si n < {bas}, {haut} si n > {haut}, n sinon), avec des tests "
        f"imbriqués.", stub, fixed, [f"borné : {resultat}"])


def _complete_count_multiples(rng):
    fn = rng.choice(_FUNCS)
    d = rng.choice([3, 4, 5, 6])
    arg = rng.randint(12, 45)
    compte = arg // d
    stub = _prog(
        f"# TODO : compter les multiples de {d} entre 1 et n\n"
        f"DEF {fn}(n) ->\n    _retour = 0\n"
        f"CALL {fn}({arg}) -> r\n! \"multiples de {d} : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        "    i = 0\n"
        "    compteur = 0\n"
        "    % n ->\n"
        "        i = i + 1\n"
        f"        ~ i % {d} == 0 ->\n"
        "            compteur = compteur + 1\n"
        "    _retour = compteur\n"
        f"CALL {fn}({arg}) -> r\n! \"multiples de {d} : {{r}}\"")
    return _complete_candidate(
        rng, "count_multiples_inside",
        f"`{fn}` compte, avec une boucle et un test de modulo, combien "
        f"de nombres entre 1 et n sont divisibles par {d}, et renvoie "
        f"ce compte.", stub, fixed, [f"multiples de {d} : {compte}"])


def _complete_array_sum(rng):
    fn = rng.choice(_FUNCS)
    vals = [rng.randint(2, 80) for _ in range(rng.randint(3, 7))]
    nom = rng.choice(_ARRAYS)
    stub = _prog(
        "# TODO : renvoyer la somme des éléments du tableau t\n"
        f"DEF {fn}(t) ->\n    _retour = 0\n"
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"CALL {fn}({nom}) -> r\n! \"somme du tableau : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(t) ->\n"
        "    TAB.LEN t -> n\n"
        "    i = 0\n"
        "    somme = 0\n"
        "    %% i < n ->\n"
        "        TAB.GET t -> i -> v\n"
        "        somme = somme + v\n"
        "        i = i + 1\n"
        "    _retour = somme\n"
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"CALL {fn}({nom}) -> r\n! \"somme du tableau : {{r}}\"")
    return _complete_candidate(
        rng, "array_sum_inside",
        f"`{fn}` reçoit un tableau t et renvoie la somme de ses "
        f"éléments, calculée avec `TAB.LEN`, une boucle WHILE et "
        f"`TAB.GET`.", stub, fixed, [f"somme du tableau : {sum(vals)}"])


def _complete_min_three(rng):
    fn = rng.choice(_FUNCS)
    vals = rng.sample(range(2, 99), 3)
    stub = _prog(
        "# TODO : renvoyer le plus petit des trois paramètres\n"
        f"DEF {fn}(a, b, c) ->\n    _retour = a\n"
        f"CALL {fn}({vals[0]}, {vals[1]}, {vals[2]}) -> r\n"
        '! "le plus petit : {r}"')
    fixed = _prog(
        f"DEF {fn}(a, b, c) ->\n"
        "    ~ a <= b ->\n"
        "        ~ a <= c ->\n"
        "            _retour = a\n"
        "        || ->\n"
        "            _retour = c\n"
        "    || ->\n"
        "        ~ b <= c ->\n"
        "            _retour = b\n"
        "        || ->\n"
        "            _retour = c\n"
        f"CALL {fn}({vals[0]}, {vals[1]}, {vals[2]}) -> r\n"
        '! "le plus petit : {r}"')
    return _complete_candidate(
        rng, "min_of_three",
        f"`{fn}` doit renvoyer le plus petit de ses trois paramètres, "
        f"avec des tests imbriqués.", stub, fixed,
        [f"le plus petit : {min(vals)}"])


def _complete_recursive(rng):
    fn = rng.choice(_FUNCS)
    mot = rng.choice(_WORDS)
    arg = rng.randint(4, 18)
    stub = _prog(
        "# TODO : renvoyer 1 + 2 + ... + n, par récursion\n"
        f"DEF {fn}(n) ->\n    _retour = n\n"
        f"CALL {fn}({arg}) -> r\n! \"{mot} : somme jusqu'à {arg} : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        "    ~ n <= 1 ->\n"
        "        _retour = n\n"
        "    || ->\n"
        f"        CALL {fn}(n - 1) -> precedent\n"
        "        _retour = n + precedent\n"
        f"CALL {fn}({arg}) -> r\n! \"{mot} : somme jusqu'à {arg} : {{r}}\"")
    return _complete_candidate(
        rng, "recursive_sum_inside",
        f"`{fn}` renvoie 1 + 2 + ... + n par récursion : si n <= 1, "
        f"elle renvoie n, sinon elle s'appelle avec n - 1 et ajoute n.",
        stub, fixed,
        [f"{mot} : somme jusqu'à {arg} : {arg * (arg + 1) // 2}"])


def _complete_sum_squares(rng):
    fn = rng.choice(_FUNCS)
    arg = rng.randint(3, 14)
    k = rng.randint(2, 6)
    stub = _prog(
        f"# TODO : renvoyer {k} * (1*1 + 2*2 + ... + n*n)\n"
        f"DEF {fn}(n) ->\n    _retour = 0\n"
        f"CALL {fn}({arg}) -> r\n! \"somme des carrés : {{r}}\"")
    fixed = _prog(
        f"DEF {fn}(n) ->\n"
        "    cumul = 0\n"
        "    i = 0\n"
        "    % n ->\n"
        "        i = i + 1\n"
        f"        cumul = cumul + i * i * {k}\n"
        "    _retour = cumul\n"
        f"CALL {fn}({arg}) -> r\n! \"somme des carrés : {{r}}\"")
    return _complete_candidate(
        rng, "sum_squares_inside",
        f"`{fn}` renvoie {k} * (1*1 + 2*2 + ... + n*n), calculée "
        f"avec une boucle `% n ->` et un accumulateur.", stub, fixed,
        [f"somme des carrés : "
         f"{k * sum(i * i for i in range(1, arg + 1))}"])


def _complete_starts_bonus(rng):
    fn = rng.choice(_FUNCS)
    mot = rng.choice(_WORDS)
    prefixe = mot[:2] if rng.random() < 0.6 else rng.choice(["zz", "qx"])
    bonus = rng.randint(3, 15)
    resultat = len(mot) + (bonus if mot.startswith(prefixe) else 0)
    stub = _prog(
        f"# TODO : longueur du mot, + {bonus} s'il commence par "
        f"« {prefixe} »\n"
        f"DEF {fn}(mot) ->\n    _retour = 0\n"
        f'CALL {fn}("{mot}") -> r\n! "score du mot : {{r}}"')
    fixed = _prog(
        f"DEF {fn}(mot) ->\n"
        "    STR.LEN mot -> taille\n"
        f'    STR.STARTS mot -> "{prefixe}" -> commence\n'
        "    ~ commence ->\n"
        f"        _retour = taille + {bonus}\n"
        "    || ->\n"
        "        _retour = taille\n"
        f'CALL {fn}("{mot}") -> r\n! "score du mot : {{r}}"')
    return _complete_candidate(
        rng, "starts_with_bonus",
        f"`{fn}` reçoit un mot et renvoie sa longueur, augmentée de "
        f"{bonus} si le mot commence par « {prefixe} » "
        f"(`STR.LEN` + `STR.STARTS` + test).", stub, fixed,
        [f"score du mot : {resultat}"])


# explain_code v2 : formes composées à expliquer avec sortie exacte.

def _explain_nested(rng):
    mot = rng.choice(_WORDS)
    lignes, colonnes = rng.randint(2, 6), rng.randint(2, 6)
    base = rng.randint(0, 12)
    total = sum(i * j + base for i in range(1, lignes + 1)
                for j in range(1, colonnes + 1))
    code = _prog(
        "total = 0\ni = 0\n"
        f"% {lignes} ->\n"
        "    i = i + 1\n"
        "    j = 0\n"
        f"    % {colonnes} ->\n"
        "        j = j + 1\n"
        f"        total = total + i * j + {base}\n"
        f'! "{mot} : total={{total}}"')
    explication = (
        f"Deux boucles sont imbriquées : la boucle externe fait passer "
        f"`i` de 1 à {lignes}, et pour chaque valeur de `i`, la boucle "
        f"interne (indentée de huit espaces) fait passer `j` de 1 à "
        f"{colonnes}. À chaque tour interne, on ajoute i * j + {base} à "
        f"l'accumulateur `total`, qui démarre à 0. Au bout des "
        f"{lignes * colonnes} tours internes, `total` vaut {total}, "
        f"que la dernière ligne affiche.")
    return _explain_candidate(rng, "nested_loops", code,
                              [f"{mot} : total={total}"], explication)


def _explain_array_filter(rng):
    vals = [rng.randint(2, 95) for _ in range(rng.randint(4, 7))]
    nom = rng.choice(_ARRAYS)
    seuil = rng.choice([30, 45, 60, 75])
    retenus = [v for v in vals if v >= seuil]
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\n"
        "i = 0\ncompteur = 0\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        f"    ~ v >= {seuil} ->\n"
        "        compteur = compteur + 1\n"
        "    i = i + 1\n"
        f'! "valeurs >= {seuil} : {{compteur}}"')
    explication = (
        f"Le tableau `{nom}` contient {len(vals)} nombres et "
        f"`TAB.LEN` range cette taille dans `n`. La boucle WHILE "
        f"parcourt les indices i de 0 à {len(vals) - 1} : `TAB.GET` "
        f"lit l'élément courant dans `v`, et le test imbriqué "
        f"n'incrémente `compteur` que si `v` atteint au moins {seuil}. "
        f"Parmi {', '.join(map(str, vals))}, {len(retenus)} "
        f"valeur(s) remplissent ce critère, d'où l'affichage final.")
    return _explain_candidate(
        rng, "array_filter_loop", code,
        [f"valeurs >= {seuil} : {len(retenus)}"], explication)


def _explain_clamp(rng):
    fn = rng.choice(_FUNCS)
    bas = rng.choice([5, 10, 15, 20])
    haut = bas + rng.choice([25, 35, 45])
    arg = rng.choice([bas - rng.randint(1, 12),
                      rng.randint(bas + 1, haut - 1),
                      haut + rng.randint(1, 30)])
    resultat = min(max(arg, bas), haut)
    code = _prog(
        f"DEF {fn}(x) ->\n"
        f"    ~ x < {bas} ->\n"
        f"        _retour = {bas}\n"
        "    || ->\n"
        f"        ~ x > {haut} ->\n"
        f"            _retour = {haut}\n"
        "        || ->\n"
        "            _retour = x\n"
        f"CALL {fn}({arg}) -> r\n"
        '! "borné : {r}"')
    if arg < bas:
        detail = (f"Comme {arg} est inférieur à {bas}, c'est le premier "
                  f"bloc qui s'exécute et `_retour` vaut {bas}.")
    elif arg > haut:
        detail = (f"Comme {arg} dépasse {haut}, le premier test est "
                  f"faux, le test imbriqué est vrai et `_retour` vaut "
                  f"{haut}.")
    else:
        detail = (f"Comme {arg} est déjà entre {bas} et {haut}, les "
                  f"deux tests sont faux et `_retour` garde la valeur "
                  f"{arg}.")
    explication = (
        f"La fonction `{fn}` borne son argument entre {bas} et {haut} "
        f"grâce à deux tests imbriqués : en dessous de {bas} elle "
        f"renvoie {bas}, au-dessus de {haut} elle renvoie {haut}, et "
        f"entre les deux elle renvoie x inchangé. On l'appelle avec "
        f"{arg}. {detail} La dernière ligne affiche ce résultat, "
        f"{resultat}.")
    return _explain_candidate(rng, "function_guard_clamp", code,
                              [f"borné : {resultat}"], explication)


def _explain_split_join(rng):
    mots = rng.sample(_WORDS, 3)
    sep = rng.choice(["-", "_", "/"])
    phrase = sep.join(mots)
    code = _prog(
        f'phrase = "{phrase}"\n'
        f'STR.SPLIT phrase -> "{sep}" -> parties\n'
        "TAB.LEN parties -> n\n"
        "TAB.GET parties -> 1 -> milieu\n"
        f'STR.JOIN parties -> " + " -> recomposee\n'
        '! "n={n} milieu={milieu}"\n'
        '! "{recomposee}"')
    explication = (
        f"`STR.SPLIT` découpe la chaîne « {phrase} » à chaque "
        f"« {sep} » et range les morceaux dans le tableau `parties` : "
        f"il y en a {len(mots)}, ce que `TAB.LEN` confirme dans `n`. "
        f"`TAB.GET parties -> 1` lit le deuxième morceau (indices à "
        f"partir de 0), « {mots[1]} ». Enfin `STR.JOIN` recolle les "
        f"morceaux avec « + » comme séparateur, ce qui donne la "
        f"seconde ligne affichée.")
    return _explain_candidate(
        rng, "string_split_join", code,
        [f"n={len(mots)} milieu={mots[1]}", " + ".join(mots)],
        explication)


def _explain_recursion(rng):
    fn = rng.choice(_FUNCS)
    mot = rng.choice(_WORDS)
    n = rng.randint(4, 14)
    code = _prog(
        f"DEF {fn}(n) ->\n"
        "    ~ n <= 1 ->\n"
        "        _retour = n\n"
        "    || ->\n"
        f"        CALL {fn}(n - 1) -> precedent\n"
        "        _retour = n + precedent\n"
        f"CALL {fn}({n}) -> r\n"
        f'! "{mot} : somme jusqu\'à {n} : {{r}}"')
    explication = (
        f"La fonction `{fn}` est récursive : pour n > 1, elle "
        f"s'appelle elle-même avec n - 1, puis ajoute n au résultat. "
        f"Le cas de base n <= 1 renvoie n directement, ce qui arrête "
        f"la descente. Pour n = {n}, l'appel se déplie en "
        f"{' + '.join(str(i) for i in range(n, 0, -1))}, soit "
        f"{n * (n + 1) // 2}, la valeur affichée.")
    return _explain_candidate(
        rng, "recursion", code,
        [f"{mot} : somme jusqu'à {n} : {n * (n + 1) // 2}"],
        explication)


def _explain_compound(rng):
    var = rng.choice(_VARS)
    bas, haut = sorted(rng.sample([20, 35, 50, 65, 80, 100], 2))
    valeur = rng.choice([bas - rng.randint(1, 15),
                         rng.randint(bas, haut),
                         haut + rng.randint(1, 25)])
    mot = rng.choice(_WORDS)
    dedans = bas <= valeur <= haut
    code = _prog(
        f"{var} = {valeur}\n"
        f"~ {var} >= {bas} and {var} <= {haut} ->\n"
        f'    ! "{mot} : dans la zone"\n'
        "|| ->\n"
        f'    ! "{mot} : hors zone"')
    explication = (
        f"`{var}` vaut {valeur}. Le test combine deux conditions avec "
        f"`and` : il faut à la fois {var} >= {bas} et {var} <= {haut} "
        f"pour entrer dans le premier bloc. Ici, "
        f"{valeur} {'respecte' if dedans else 'ne respecte pas'} les "
        f"deux bornes, donc c'est le bloc "
        f"{'du test' if dedans else 'de l’alternative `|| ->`'} qui "
        f"s'exécute et affiche « {mot} : "
        f"{'dans la zone' if dedans else 'hors zone'} ».")
    return _explain_candidate(
        rng, "compound_condition", code,
        [f"{mot} : {'dans la zone' if dedans else 'hors zone'}"],
        explication)


# edit_proposal v2 : insertions, gardes, compteurs, changements composés.

def _edit_add_guard(rng):
    total = rng.randint(3, 60) * rng.choice([5, 10, 15, 20, 25, 30])
    mot = rng.choice(_WORDS)
    corps = ["parts = 0",
             f"part = {total} / parts",
             f'! "{mot} : part={{part}}"']
    original = _prog("\n".join(
        ["parts = 4", f"part = {total} / parts",
         f'! "{mot} : part={{part}}"']))
    # L'original divise par 4 (valide) ; la modification demandée
    # remplace le diviseur par une variable gardée : on insère la
    # garde avant la division et on change l'initialisation.
    edited = _prog("\n".join(
        corps[:1] + ["~ parts == 0 ->", "    parts = 1"] + corps[1:]))
    return _edit_candidate(
        rng, "add_zero_guard",
        f"le nombre de parts doit pouvoir valoir 0 sans planter : "
        f"initialise `parts` à 0, puis, juste avant la division, "
        f"ajoute une garde qui remet `parts` à 1 s'il vaut 0.",
        original, edited, [f"{mot} : part={float(total)}"],
        corps[1:])


def _edit_change_step(rng):
    var = rng.choice(_VARS)
    depart = rng.randint(0, 40)
    ancien, nouveau = rng.sample(range(2, 16), 2)
    n = rng.randint(3, 8)
    corps = [f"{var} = {depart}", f"% {n} ->"]
    bloc = [f'    ! "{{{var}}}"']
    original = _prog("\n".join(
        corps + [f"    {var} = {var} + {ancien}"] + bloc))
    edited = _prog("\n".join(
        corps + [f"    {var} = {var} + {nouveau}"] + bloc))
    expected = [str(depart + nouveau * i) for i in range(1, n + 1)]
    return _edit_candidate(
        rng, "change_step_size",
        f"dans la boucle, ajoute {nouveau} à `{var}` à chaque tour "
        f"au lieu de {ancien}.",
        original, edited, expected, corps + bloc)


def _edit_add_set(rng):
    vals = [rng.randint(2, 80) for _ in range(rng.randint(3, 6))]
    nom = rng.choice(_ARRAYS)
    index = rng.randrange(len(vals))
    nouvelle = rng.randint(81, 140)
    premiere = f"TAB {nom} = {', '.join(map(str, vals))}"
    suite = [f"TAB.GET {nom} -> {index} -> choisi",
             '! "choisi={choisi}"']
    original = _prog("\n".join([premiere] + suite))
    edited = _prog("\n".join(
        [premiere, f"TAB.SET {nom} -> {index} -> {nouvelle}"] + suite))
    return _edit_candidate(
        rng, "add_array_set",
        f"juste après la création du tableau, remplace l'élément "
        f"d'indice {index} de `{nom}` par {nouvelle} avec `TAB.SET`, "
        f"avant la lecture.",
        original, edited, [f"choisi={nouvelle}"], [premiere] + suite)


def _edit_change_call_arg(rng):
    fn = rng.choice(_FUNCS)
    k, c = rng.randint(2, 11), rng.randint(1, 30)
    ancien, nouveau = rng.sample(range(2, 45), 2)
    tete = [f"DEF {fn}(n) ->", f"    _retour = n * {k} + {c}"]
    queue = ['! "résultat={r}"']
    original = _prog("\n".join(
        tete + [f"CALL {fn}({ancien}) -> r"] + queue))
    edited = _prog("\n".join(
        tete + [f"CALL {fn}({nouveau}) -> r"] + queue))
    return _edit_candidate(
        rng, "change_call_argument",
        f"appelle `{fn}` avec {nouveau} au lieu de {ancien} (la "
        f"définition de la fonction ne change pas).",
        original, edited, [f"résultat={nouveau * k + c}"], tete + queue)


def _edit_add_counter(rng):
    var = rng.choice(_VARS)
    depart, pas, n = rng.randint(0, 50), rng.randint(2, 15), rng.randint(3, 9)
    corps = [f"{var} = {depart}", f"% {n} ->",
             f"    {var} = {var} + {pas}", f'! "{var}={{{var}}}"']
    original = _prog("\n".join(corps))
    edited = _prog("\n".join(
        corps[:1] + ["tours = 0"] + corps[1:3]
        + ["    tours = tours + 1"] + corps[3:]
        + ['! "tours={tours}"']))
    expected = [f"{var}={depart + pas * n}", f"tours={n}"]
    return _edit_candidate(
        rng, "add_counter_tracking",
        f"ajoute un compteur de tours : initialise `tours` à 0 avant "
        f"la boucle, incrémente-le dans la boucle, et affiche "
        f"« tours=<tours> » à la toute fin.",
        original, edited, expected, corps)


def _edit_change_last_element(rng):
    vals = [rng.randint(2, 80) for _ in range(rng.randint(2, 5))]
    ajout = rng.randint(2, 80)
    nom = rng.choice(_ARRAYS)
    suite = [f"TAB.LEN {nom} -> n",
             f"TAB.GET {nom} -> {len(vals)} -> dernier",
             '! "taille={n} dernier={dernier}"']
    # L'original lit l'indice len(vals) : il doit rester valide, donc
    # l'original contient déjà un élément de plus (une autre valeur).
    autre = ajout + rng.choice([-7, 5, 11])
    original = _prog("\n".join(
        [f"TAB {nom} = {', '.join(map(str, vals + [autre]))}"] + suite))
    edited = _prog("\n".join(
        [f"TAB {nom} = {', '.join(map(str, vals + [ajout]))}"] + suite))
    return _edit_candidate(
        rng, "change_last_array_element",
        f"dans la création du tableau `{nom}`, remplace le dernier "
        f"élément ({autre}) par {ajout}.",
        original, edited,
        [f"taille={len(vals) + 1} dernier={ajout}"], suite)


def _edit_add_else(rng):
    var = rng.choice(_VARS)
    seuil = rng.choice([30, 50, 70, 90, 110])
    valeur = seuil - rng.randint(1, 25)
    mot = rng.choice(_WORDS)
    corps = [f"{var} = {valeur}", f"~ {var} >= {seuil} ->",
             f'    ! "{mot} : seuil atteint"']
    original = _prog("\n".join(corps + [f'! "{var}={{{var}}}"']))
    edited = _prog("\n".join(
        corps + ["|| ->", f'    ! "{mot} : seuil manqué"',
                 f'! "{var}={{{var}}}"']))
    return _edit_candidate(
        rng, "add_else_branch",
        f"ajoute l'alternative manquante au test : si `{var}` "
        f"n'atteint pas {seuil}, affiche « {mot} : seuil manqué » "
        f"(bloc `|| ->` juste après le bloc du test, avant "
        f"l'affichage final).",
        original, edited,
        [f"{mot} : seuil manqué", f"{var}={valeur}"],
        corps + [f'! "{var}={{{var}}}"'])


def _edit_composed_two_changes(rng):
    var = rng.choice(_VARS)
    ancien_seuil = rng.choice([40, 60, 80, 100])
    nouveau_seuil = ancien_seuil + rng.choice([-25, 25, 40])
    bas, haut = min(ancien_seuil, nouveau_seuil), \
        max(ancien_seuil, nouveau_seuil)
    valeur = rng.randint(bas + 1, haut - 1)
    ancien_mot, nouveau_mot = rng.sample(_WORDS, 2)
    original = _prog(
        f"{var} = {valeur}\n~ {var} >= {ancien_seuil} ->\n"
        f'    ! "{ancien_mot} : ok"\n|| ->\n'
        f'    ! "{ancien_mot} : pas encore"')
    edited = _prog(
        f"{var} = {valeur}\n~ {var} >= {nouveau_seuil} ->\n"
        f'    ! "{nouveau_mot} : ok"\n|| ->\n'
        f'    ! "{nouveau_mot} : pas encore"')
    verdict = "ok" if valeur >= nouveau_seuil else "pas encore"
    return _edit_candidate(
        rng, "composed_two_changes",
        f"deux changements : remplace le seuil {ancien_seuil} par "
        f"{nouveau_seuil} dans le test, et remplace le libellé "
        f"« {ancien_mot} » par « {nouveau_mot} » dans les deux "
        f"affichages.",
        original, edited, [f"{nouveau_mot} : {verdict}"],
        [f"{var} = {valeur}", "|| ->"])



_GENERATORS: Dict[str, List[Callable]] = {
    "write_program": [
        _write_arithmetic, _write_tiers, _write_repeat, _write_while_drain,
        _write_function_two_args, _write_array_stats, _write_string_ops,
        _write_string_contains, _write_modulo, _write_grid,
        _write_nested_accumulator, _write_loop_filter,
        _write_clamp_function, _write_function_three_args,
        _write_array_filter, _write_array_min_max, _write_array_build,
        _write_string_build, _write_string_checks, _write_while_guard,
        _write_crossing, _write_composed_report, _write_array_join,
        _write_string_scan, _write_recursive_sum],
    "fix_bug": [
        _fix_wrong_operator, _fix_off_by_one, _fix_inverted_condition,
        _fix_wrong_initial, _fix_missing_indent, _fix_wrong_index,
        _fix_function_return, _fix_while_direction,
        _fix_accumulator_update, _fix_counter_step, _fix_swapped_args,
        _fix_string_case_op, _fix_zero_guard, _fix_len_before_push,
        _fix_nesting_level, _fix_and_or_swap],
    "complete_function": [
        _complete_affine, _complete_square, _complete_tiered,
        _complete_sum_loop, _complete_max_two, _complete_string_length,
        _complete_while_steps, _complete_clamp,
        _complete_count_multiples, _complete_array_sum,
        _complete_min_three, _complete_recursive, _complete_sum_squares,
        _complete_starts_bonus],
    "explain_code": [
        _explain_loop, _explain_condition, _explain_function,
        _explain_array, _explain_string, _explain_while,
        _explain_nested, _explain_array_filter, _explain_clamp,
        _explain_split_join, _explain_recursion, _explain_compound],
    "edit_proposal": [
        _edit_change_threshold, _edit_add_output, _edit_change_label,
        _edit_extend_loop, _edit_add_push, _edit_change_multiplier,
        _edit_add_branch, _edit_add_guard, _edit_change_step,
        _edit_add_set, _edit_change_call_arg, _edit_add_counter,
        _edit_change_last_element, _edit_add_else,
        _edit_composed_two_changes],
}


# ---------------------------------------------------------------------------
# Génération du jeu, déduplication et disjonction vis-à-vis de l'évaluation.
# ---------------------------------------------------------------------------

def load_eval_digests(path: str) -> Tuple[Set[str], Set[str], int]:
    """Empreintes publiques du jeu d'évaluation PR #3 (consignes + traces).

    Accepte soit ``tasks_public.jsonl`` (une tâche par ligne), soit le
    fichier d'empreintes commité ``eval_digests.json`` (listes
    ``prompt_sha256`` / ``expected_output_sha256`` + ``eval_task_count``),
    qui permet la régénération en CI sans le checkout de la PR #3.
    """
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return (set(data.get("prompt_sha256", [])),
                set(data.get("expected_output_sha256", [])),
                int(data.get("eval_task_count", 0)))
    digests = load_record_digests(path)
    return (digests["prompt_sha256"],  # type: ignore[return-value]
            digests["expected_output_sha256"],  # type: ignore[return-value]
            digests["count"])  # type: ignore[return-value]


def assert_pinned_eval_source(path: str) -> None:
    """Refuse toute source d'empreintes autre que le jeu figé PR #3.

    ``tasks_public.jsonl`` : SHA-256 du fichier épinglé. ``eval_digests
    .json`` commité : octets canoniques épinglés (PINNED_EVAL_DIGESTS
    _SHA256) ET déclarations source/commit/200 tâches/empreintes
    consignes+traces vérifiées. Fail-closed (ValueError), jamais de
    génération non filtrée ou filtrée contre un autre jeu en silence."""
    if path.endswith(".json"):
        with open(path, "rb") as handle:
            raw = handle.read()
        data = json.loads(raw.decode("utf-8"))
        problems = []
        file_sha = hashlib.sha256(raw).hexdigest()
        if file_sha != PINNED_EVAL_DIGESTS_SHA256:
            problems.append("sha256 du sidecar=%s (attendu %s)"
                            % (file_sha, PINNED_EVAL_DIGESTS_SHA256))
        if data.get("source_file_sha256") != PINNED_EVAL_TASKS_SHA256:
            problems.append("source_file_sha256=%r" % (
                data.get("source_file_sha256"),))
        if not str(data.get("source_commit", "")).startswith("b6be874"):
            problems.append("source_commit=%r" % (data.get("source_commit"),))
        if data.get("eval_task_count") != PINNED_EVAL_TASK_COUNT:
            problems.append("eval_task_count=%r" % (
                data.get("eval_task_count"),))
        if len(set(data.get("prompt_sha256", []))) != \
                PINNED_EVAL_TASK_COUNT:
            problems.append("prompt_sha256: %d empreintes distinctes"
                            % len(set(data.get("prompt_sha256", []))))
        if len(set(data.get("expected_output_sha256", []))) != \
                PINNED_EVAL_OUTPUT_DIGEST_COUNT:
            problems.append(
                "expected_output_sha256: %d empreintes distinctes "
                "(attendu %d)"
                % (len(set(data.get("expected_output_sha256", []))),
                   PINNED_EVAL_OUTPUT_DIGEST_COUNT))
        if problems:
            raise ValueError(
                "Empreintes d'évaluation refusées (%s) : %s ; attendu le "
                "jeu figé PR #3 tasks_public.jsonl sha256=%s commit=%s."
                % (path, " ; ".join(problems), PINNED_EVAL_TASKS_SHA256,
                   PINNED_EVAL_SOURCE_COMMIT))
        return
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != PINNED_EVAL_TASKS_SHA256:
        raise ValueError(
            "Jeu d'évaluation refusé (%s) : sha256=%s, attendu le jeu "
            "figé PR #3 sha256=%s (commit %s). Régénérer contre un "
            "autre jeu produirait un autre corpus en silence."
            % (path, digest.hexdigest(), PINNED_EVAL_TASKS_SHA256,
               PINNED_EVAL_SOURCE_COMMIT))


def scaled_quotas(total: int) -> Dict[str, int]:
    """Quotas proportionnels aux quotas par défaut, somme exacte ``total``.

    Répartition déterministe au plus fort reste ; chaque catégorie
    reçoit au moins 1 si ``total`` le permet."""
    if total <= 0:
        raise ValueError("count doit être strictement positif")
    base_total = sum(QUOTAS.values())
    quotas = {}
    remainders = []
    for category, quota in QUOTAS.items():
        exact = total * quota / base_total
        quotas[category] = int(exact)
        remainders.append((exact - int(exact), category))
    leftover = total - sum(quotas.values())
    for _frac, category in sorted(remainders, reverse=True)[:leftover]:
        quotas[category] += 1
    return quotas


def overlap_counts(records: List[dict], prompt_hashes: Set[str],
                   output_hashes: Set[str]) -> Dict[str, int]:
    """Recouvrements d'empreintes (consignes et traces) avec un jeu donné.

    Sert à la fois à la disjonction vis-à-vis de l'évaluation PR #3
    (doit valoir 0/0) et au rapport de recouvrement avec le jeu v1."""
    return {
        "prompt_overlap": sum(
            1 for r in records if r["prompt_sha256"] in prompt_hashes),
        "expected_output_overlap": sum(
            1 for r in records
            if r["expected_output_sha256"] in output_hashes),
    }


def load_record_digests(path: str) -> Dict[str, object]:
    """Empreintes consignes/traces/code d'un JSONL (éval ou entraînement)."""
    digests: Dict[str, Set[str]] = {
        "prompt_sha256": set(), "expected_output_sha256": set(),
        "code_sha256": set()}
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            count += 1
            for key in digests:
                if record.get(key):
                    digests[key].add(record[key])
    return {"count": count, **digests}


def _candidate_ok(cand: Candidate) -> bool:
    verified = verify_code(cand.code, cand.expected_output)
    if not (verified["parse"] and verified["run"]
            and verified["vm_agree"] and verified["output_match"]):
        return False
    if cand.broken_code:
        # Le code cassé doit réellement être fautif : diagnostic du
        # moteur ou sortie différente de la trace attendue.
        if cand.broken_code == cand.code:
            return False
        sortie, diagnostics = run_tree_walker(cand.broken_code)
        if not diagnostics and sortie == [str(x)
                                           for x in cand.expected_output]:
            return False
    if cand.original_code:
        sortie, diagnostics = run_tree_walker(cand.original_code)
        if diagnostics or sortie == [str(x)
                                      for x in cand.expected_output]:
            return False
    if cand.preserve_lines:
        edited_lines = cand.code.splitlines()
        if not all(line in edited_lines for line in cand.preserve_lines):
            return False
    return True


def generate_dataset(seed: int = DEFAULT_SEED,
                     quotas: Optional[Dict[str, int]] = None,
                     eval_prompt_hashes: Optional[Set[str]] = None,
                     eval_output_hashes: Optional[Set[str]] = None,
                     ) -> Tuple[List[dict], dict]:
    """Génère le jeu d'entraînement vérifié. Déterministe à graine donnée.

    Retourne (enregistrements JSONL, statistiques). Tout candidat dont
    l'empreinte de consigne ou de trace attendue appartient au jeu
    d'évaluation est rejeté (disjonction par empreintes)."""
    quotas = dict(quotas or QUOTAS)
    eval_prompt_hashes = eval_prompt_hashes or set()
    eval_output_hashes = eval_output_hashes or set()
    rng = random.Random(seed)
    records: List[dict] = []
    seen_prompts: Set[str] = set()
    seen_codes: Set[str] = set()
    stats = {
        "attempts": 0, "accepted": 0,
        "rejected_verification": 0, "duplicates_removed": 0,
        "rejected_eval_overlap_prompt": 0,
        "rejected_eval_overlap_output": 0,
        "by_category": {}, "by_subcategory": {},
        "verification_rejects_by_subcategory": {},
    }
    for category, quota in quotas.items():
        generators = list(_GENERATORS[category])
        rng.shuffle(generators)
        accepted = 0
        attempts = 0
        while accepted < quota and attempts < quota * 80 + 200:
            attempts += 1
            stats["attempts"] += 1
            cand = generators[(attempts - 1) % len(generators)](rng)
            p_hash = prompt_digest(cand.instruction)
            c_hash = code_digest(cand.code)
            o_hash = output_digest(cand.expected_output)
            if p_hash in eval_prompt_hashes:
                stats["rejected_eval_overlap_prompt"] += 1
                continue
            if o_hash in eval_output_hashes:
                stats["rejected_eval_overlap_output"] += 1
                continue
            if p_hash in seen_prompts or c_hash in seen_codes:
                stats["duplicates_removed"] += 1
                continue
            if not _candidate_ok(cand):
                stats["rejected_verification"] += 1
                key = "%s/%s" % (category, cand.subcategory)
                rej = stats["verification_rejects_by_subcategory"]
                rej[key] = rej.get(key, 0) + 1
                continue
            seen_prompts.add(p_hash)
            seen_codes.add(c_hash)
            records.append({
                "id": "",  # attribué après mélange déterministe
                "category": cand.category,
                "subcategory": cand.subcategory,
                "grammar": "uvi-v7-indent",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": cand.instruction},
                    {"role": "assistant", "content": cand.assistant},
                ],
                "expected_output": [str(x) for x in cand.expected_output],
                "prompt_sha256": p_hash,
                "code_sha256": c_hash,
                "expected_output_sha256": o_hash,
                "generator_version": GENERATOR_VERSION,
                "source": "synthetic:shion_data/synthetic.py templates "
                          "(generator %s), execution-verified "
                          "(tree-walker + VM)" % GENERATOR_VERSION,
                "license": "GPL-3.0 (repo license); synthetic template "
                           "output",
            })
            accepted += 1
            stats["accepted"] += 1
            stats["by_category"][category] = \
                stats["by_category"].get(category, 0) + 1
            key = "%s/%s" % (category, cand.subcategory)
            stats["by_subcategory"][key] = \
                stats["by_subcategory"].get(key, 0) + 1
    rng.shuffle(records)
    for index, record in enumerate(records, start=1):
        record["id"] = "uvi-train-v7-%04d" % index
    return records, stats


def write_jsonl(records: List[dict], path: Path) -> str:
    """Écrit le JSONL et retourne l'empreinte SHA-256 du fichier."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(path, "wb") as handle:
        for record in records:
            line = (json.dumps(record, ensure_ascii=False) + "\n") \
                .encode("utf-8")
            handle.write(line)
            digest.update(line)
    return digest.hexdigest()


def build_manifest(stats: dict, seed: int, file_sha256: str,
                   eval_info: Optional[dict],
                   extra: Optional[dict] = None) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
        "generator": "shion_data/synthetic.py",
        "generator_version": GENERATOR_VERSION,
        "subcategory_count": len(stats["by_subcategory"]),
        "reference_commit": REFERENCE_COMMIT,
        "seed": seed,
        "example_count": stats["accepted"],
        "by_category": stats["by_category"],
        "by_subcategory": stats["by_subcategory"],
        "generation": {
            "attempts": stats["attempts"],
            "accepted": stats["accepted"],
            "rejected_verification": stats["rejected_verification"],
            "duplicates_removed": stats["duplicates_removed"],
            "rejected_eval_overlap_prompt":
                stats["rejected_eval_overlap_prompt"],
            "rejected_eval_overlap_output":
                stats["rejected_eval_overlap_output"],
            "verification_rejects_by_subcategory":
                stats["verification_rejects_by_subcategory"],
        },
        "verification": (
            "every accepted example: parse without UnknownNode, "
            "tree-walker output == VM output == independently computed "
            "expected trace; fix_bug broken code fails or differs; "
            "edit_proposal preserves untouched lines verbatim and "
            "changes the output"),
        "deduplication": "by prompt_sha256 and code_sha256",
        "file_sha256": file_sha256,
    }
    if extra:
        manifest.update(extra)
    if eval_info is not None:
        manifest["eval_disjointness"] = eval_info
    return manifest


def dataset_size_stats(records: List[dict], file_bytes: int) -> dict:
    """Tailles du jeu : octets du JSONL et caractères user+assistant."""
    chars = sum(len(m["content"]) for r in records
                for m in r["messages"] if m["role"] in ("user",
                                                        "assistant"))
    return {
        "file_bytes": file_bytes,
        "user_assistant_chars": chars,
        "approx_tokens_chars_div_4": chars // 4,
    }


def render_readme(manifest: dict) -> str:
    by_category = manifest["by_category"]
    lines = [
        "# shion_data — données synthétiques d'entraînement UVI v7",
        "",
        "**TRAINING-ONLY.** Ce jeu sert à entraîner Shion (Track B). Il ne",
        "doit jamais servir d'évaluation : le jeu d'évaluation v7 (PR #3,",
        "`eval_v7/`) est eval-only et strictement disjoint de celui-ci",
        "(voir « Disjonction » ci-dessous). Ne pas mélanger les deux.",
        "",
        "## Provenance et licence",
        "",
        "- 100 % synthétique : gabarits paramétrés de `synthetic.py`,",
        "  aucune donnée externe, aucune sortie de modèle propriétaire.",
        "- Licence : GPL-3.0, celle du dépôt.",
        "- Grammaire : UVI v7 indentée (`@UVI` / `@SYNTAX INDENT`, blocs",
        "  de quatre espaces), moteur de référence commit",
        f"  `{manifest['reference_commit']}`.",
        f"- Graine de génération : {manifest['seed']} (déterministe ;",
        "  la v1 du générateur utilisait 20261219 pour 4 000 exemples).",
        f"- Générateur : `synthetic.py` "
        f"{manifest.get('generator_version', 'v1')}, "
        f"{manifest.get('subcategory_count', '?')} sous-catégories "
        f"(formes composées : boucles imbriquées, accumulateurs et",
        "  compteurs filtrés, fonctions à garde / plusieurs paramètres /",
        "  récursives, tableaux construits et filtrés, chaînes scannées",
        "  et jointes, conditions composées).",
        "",
        "## Contenu",
        "",
        f"`data/train_v7.jsonl` : {manifest['example_count']} exemples, un",
        "enregistrement JSON par ligne : `id`, `category`, `subcategory`,",
        "`grammar`, `messages` (system/user/assistant ; la réponse contient",
        "un bloc ```uvi, sauf `explain_code` qui ajoute l'explication et la",
        "sortie exacte), `expected_output`, `prompt_sha256`,",
        "`code_sha256`, `expected_output_sha256`, `generator_version`,",
        "`source`, `license`.",
        "",
        "| Catégorie | Exemples |",
        "| --- | ---: |",
    ]
    for category in QUOTAS:
        lines.append(f"| {category} | {by_category.get(category, 0)} |")
    lines += [
        "",
        "- `write_program` : écrire un programme complet depuis une consigne.",
        "- `fix_bug` : corriger un programme fautif (le code cassé échoue",
        "  ou produit une autre sortie, contrôlé à la génération).",
        "- `complete_function` : compléter une fonction marquée TODO.",
        "- `explain_code` : expliquer un programme et donner sa sortie exacte.",
        "- `edit_proposal` : appliquer une modification demandée en",
        "  conservant les autres lignes telles quelles.",
        "",
        "## Vérification",
        "",
        "Chaque exemple accepté est vérifié par exécution avec le moteur",
        "v7 courant : parse sans nœud inconnu, sortie du tree-walker =",
        "sortie de la VM bytecode = trace attendue calculée",
        "indépendamment en Python. Les candidats qui échouent sont",
        "rejetés et comptés dans `data/train_v7_manifest.json`, jamais",
        "corrigés en silence. Déduplication par empreinte de consigne et",
        "par empreinte de code.",
        "",
        "## Disjonction vis-à-vis de l'évaluation (PR #3)",
        "",
    ]
    eval_info = manifest.get("eval_disjointness")
    if eval_info:
        lines += [
            "À la génération, les empreintes publiques du jeu",
            f"d'évaluation (`{eval_info['eval_tasks_file']}`,",
            f"{eval_info['eval_task_count']} tâches) ont été chargées et",
            "tout candidat dont le `prompt_sha256` OU le",
            "`expected_output_sha256` figurait dans le jeu d'évaluation a",
            "été rejeté. L'empreinte de trace sert de proxy pour le code",
            "de référence de l'évaluation, dont les réponses sont privées.",
            f"Résultat vérifié : recouvrement consignes = "
            f"{eval_info['prompt_overlap']}, recouvrement traces = "
            f"{eval_info['expected_output_overlap']}.",
        ]
    else:
        lines += [
            "Généré sans le fichier d'évaluation : disjonction NON",
            "vérifiée pour cette génération (voir manifeste).",
        ]
    v1_info = manifest.get("v1_overlap")
    if v1_info:
        lines += [
            "",
            f"Recouvrement avec le jeu v1 ({v1_info['v1_example_count']} "
            f"exemples, rapporté à titre d'information, non bloquant) : "
            f"consignes = {v1_info['prompt_overlap']}, traces = "
            f"{v1_info['expected_output_overlap']}, codes = "
            f"{v1_info['code_overlap']}.",
        ]
    historical = manifest.get("superseded_historical_dataset")
    if historical:
        lines += [
            "",
            "Corpus historique remplacé : le run Micro « scale » "
            "(checkpoint hors dépôt, 15/40 parse, 0/40 `vm_faithful` "
            "rapportés, non rejoués) a été entraîné sur un corpus v2 "
            f"antérieur (sha256 `{historical['file_sha256']}`), généré "
            "contre le jeu d'évaluation PR #3 archivé "
            "`tasks_public_standalone_v1.jsonl` (sha256 `7e188af0…`, "
            "avant le contrat bench_provided ; 37 collisions de "
            "sortie rejetées, contre 29 contre le "
            "jeu figé `b6be874`). Le corpus ci-dessus, régénéré contre "
            "le jeu figé, est un nouveau corpus : les chiffres "
            "historiques ne s'y appliquent pas.",
        ]
    size_mb = manifest.get("file_bytes", 0) / 1_000_000
    lines += [
        "",
        "Limite honnête : ce filtrage par empreintes exactes rejette les",
        "recouvrements identiques (consigne/trace), mais ne prouve pas une",
        "séparation sémantique — un scénario quasi identique avec d'autres",
        "valeurs passerait. Des familles de générateurs/scénarios entières",
        "doivent être réservées (jamais entraînées) pour confirmer la",
        "généralisation sur un jeu inédit.",
        "",
        "## Régénérer",
        "",
        "Depuis la racine du dépôt (les empreintes publiques d'évaluation",
        "commitées dans `data/eval_digests.json` sont utilisées par défaut ;",
        "`--eval-tasks <tasks_public.jsonl>` relit la PR #3 directement) :",
        "",
        "```bash",
        "python3 -m shion_data.synthetic",
        "```",
        "",
        "`--seed N` change la graine, `--count N` met les quotas des",
        "cinq catégories à l'échelle proportionnellement (défaut :",
        f"{sum(QUOTAS.values())} exemples), `--v1-jsonl CHEMIN` mesure",
        "le recouvrement avec un JSONL v1 existant.",
        "",
        "Cela réécrit `data/train_v7.jsonl`,",
        "`data/train_v7_manifest.json` et ce README. À graine égale, le",
        "fichier JSONL régénéré est identique (empreinte SHA-256 dans le",
        f"manifeste). Le JSONL généré ({size_mb:.1f} Mo) n'est pas "
        "commité dans le",
        "dépôt : le générateur déterministe + l'empreinte du manifeste",
        "suffisent à le reproduire et à le vérifier byte pour byte.",
        "",
        "Régénération obligatoire avant `pytest` : "
        "`python3 -m shion_data.check_regeneration` régénère, vérifie "
        "l'empreinte contre le manifeste et installe le JSONL ; le test "
        "manifeste de la suite exige sa présence (pas d'ignoré sur copie "
        "fraîche).",
        "",
        "## Runs d'entraînement Micro (mesures honnêtes)",
        "",
        "- `MICRO_BPE_RUN.md` : premier run PR #6 (v1, 4 000 exemples,",
        "  128 000 jetons, éval PR #3 0/20, 0 parse valide).",
        "- `MICRO_SCALE_RUN.md` : run « scale » historique (corpus v2 "
        "antérieur",
        "  `8a7e9c2d…`, entraînement batché batch 4, 768 000 jetons, "
        "éval PR #3",
        "  0/40 fidèles, 15/40 parse valide, non rejoués sur le corpus "
        "régénéré",
        "  ci-dessus). Commande de reproduction dans le rapport ; "
        "checkpoint",
        "  hors dépôt, jamais commité.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère les données d'entraînement synthétiques "
                    "UVI v7 (TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="graine déterministe (défaut v2 : %d)"
                             % DEFAULT_SEED)
    parser.add_argument(
        "--count", type=int, default=sum(QUOTAS.values()),
        help="nombre total d'exemples ; quotas mis à l'échelle "
             "proportionnellement (défaut : %d)" % sum(QUOTAS.values()))
    parser.add_argument(
        "--eval-tasks", default="",
        help="chemin vers eval_v7/tasks_public.jsonl (PR #3) pour la "
             "disjonction par empreintes")
    parser.add_argument(
        "--eval-digests",
        default=str(Path(__file__).resolve().parent / "data" / "eval_digests.json"),
        help="empreintes publiques d'évaluation commitées (défaut: "
             "%(default)s ; ignoré si --eval-tasks est fourni)")
    parser.add_argument(
        "--v1-jsonl", default="",
        help="chemin vers un JSONL v1 existant ; le recouvrement "
             "d'empreintes est rapporté au manifeste (non bloquant)")
    parser.add_argument(
        "--out-dir", default=str(Path(__file__).resolve().parent),
        help="dossier shion_data de sortie")
    args = parser.parse_args(argv)

    eval_prompt_hashes: Set[str] = set()
    eval_output_hashes: Set[str] = set()
    eval_info = None
    eval_source = args.eval_tasks or args.eval_digests
    if not Path(eval_source).is_file():
        parser.error(
            "source d'empreintes d'évaluation introuvable : %s "
            "(jeu figé PR #3 requis, génération non filtrée refusée)"
            % eval_source)
    try:
        assert_pinned_eval_source(eval_source)
    except ValueError as exc:
        parser.error(str(exc))
    if True:
        eval_prompt_hashes, eval_output_hashes, eval_count = \
            load_eval_digests(eval_source)
        eval_info = {
            "eval_tasks_file": Path(eval_source).name,
            "eval_tasks_sha256": PINNED_EVAL_TASKS_SHA256,
            "eval_source_commit": PINNED_EVAL_SOURCE_COMMIT,
            "eval_task_count": eval_count,
            "method": ("reject candidate if prompt_sha256 in eval prompt "
                       "hashes or expected_output_sha256 in eval "
                       "expected-output hashes (proxy for private "
                       "reference code/trace overlap)"),
            "prompt_overlap": 0,          # vérifié après génération
            "expected_output_overlap": 0,  # vérifié après génération
        }

    start = time.time()
    records, stats = generate_dataset(
        seed=args.seed, quotas=scaled_quotas(args.count),
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes)
    elapsed = time.time() - start
    if stats["accepted"] != args.count:
        print("ATTENTION : %d exemples acceptés pour %d demandés"
              % (stats["accepted"], args.count), file=sys.stderr)

    if eval_info is not None:
        eval_info.update(overlap_counts(records, eval_prompt_hashes,
                                        eval_output_hashes))
        eval_info["statement"] = (
            "hash-disjoint from PR #3 eval set: 0 prompt overlaps and "
            "0 expected-output overlaps among accepted examples")
        eval_info["hash_filtering_limits"] = (
            "exact-hash filtering only: it does not prove generator-"
            "family separation; structurally identical programs after "
            "name/literal neutralisation can exist on both sides. "
            "Reserve whole generator families for any generalisation "
            "confirmation (Ylan PR #5 review).")

    extra = {}
    if args.v1_jsonl:
        v1 = load_record_digests(args.v1_jsonl)
        v1_overlap = overlap_counts(records, v1["prompt_sha256"],
                                    v1["expected_output_sha256"])
        v1_overlap["code_overlap"] = sum(
            1 for r in records if r["code_sha256"] in v1["code_sha256"])
        v1_overlap["v1_example_count"] = v1["count"]
        extra["v1_overlap"] = v1_overlap

    out_dir = Path(args.out_dir)
    jsonl_path = out_dir / "data" / "train_v7.jsonl"
    file_sha256 = write_jsonl(records, jsonl_path)
    extra.update(dataset_size_stats(records, jsonl_path.stat().st_size))
    if file_sha256 != SUPERSEDED_HISTORICAL_DATASET_SHA256:
        extra["superseded_historical_dataset"] = {
            "file_sha256": SUPERSEDED_HISTORICAL_DATASET_SHA256,
            "note": (
                "corpus du run Micro scale historique (checkpoint hors "
                "dépôt, 15/40 parse, 0/40 vm_faithful rapportés, non "
                "rejoués), généré contre le jeu d'évaluation PR #3 "
                "archivé "
                "tasks_public_standalone_v1.jsonl (sha256 7e188af0…, "
                "avant le contrat bench_provided ; 37 collisions de "
                "sortie rejetées contre 29 contre le jeu figé "
                "b6be874). Le présent "
                "corpus, régénéré contre le jeu figé, est un nouveau "
                "corpus : les chiffres historiques ne s'y appliquent "
                "pas."),
        }
    manifest = build_manifest(stats, args.seed, file_sha256, eval_info,
                              extra=extra)
    manifest_path = out_dir / "data" / "train_v7_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(out_dir / "README.md", "w", encoding="utf-8") as handle:
        handle.write(render_readme(manifest))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("generation_seconds=%.2f" % elapsed, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
