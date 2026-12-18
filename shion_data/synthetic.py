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

Génération déterministe : graine par défaut 20261219 (documentée dans
le manifeste). Régénération depuis la racine du dépôt :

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
DEFAULT_SEED = 20261219
REFERENCE_COMMIT = "0eaa05354ddd0c9e5468069829239da1c79537aa"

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
    "write_program": 1200,
    "fix_bug": 800,
    "complete_function": 700,
    "explain_code": 600,
    "edit_proposal": 700,
}

# Vocabulaire propre à ce lot (distinct de celui du générateur d'évaluation).
_VARS = ["solde", "quota", "réserve", "marge", "charge", "cumul",
         "écart", "butin", "palier", "débit", "reste", "jauge"]
_WORDS = ["cascade", "velours", "phare", "grenier", "boussole", "atelier",
          "marée", "orchestre", "sentier", "cristal", "murmure", "horizon",
          "prairie", "tonnerre", "librairie", "cabane", "lanterne",
          "ruisseau"]
_PEOPLE = ["Inès", "Ruben", "Sofia", "Elias", "Anna", "Milo", "Célia",
           "Yanis", "Nora", "Tomas"]
_FUNCS = ["Ajuster", "Jauger", "Calibrer", "Majorer", "Sommer", "Baliser",
          "Reduire", "Etalonner", "Ponderer", "Amplifier"]
_INTROS = ["Voici le programme :", "Voilà ce que je propose :",
           "Voici une version qui fait exactement cela :",
           "D'accord, voici le code complet :"]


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
    depart = rng.randint(0, 12)
    n = rng.randint(6, 16)
    d = rng.choice([3, 4, 5])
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
    lignes, colonnes = rng.randint(2, 6), rng.randint(2, 6)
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
    instruction = (
        "Explique ce programme UVI v7 à un débutant : dis ce que fait "
        "chaque partie importante, puis donne sa sortie exacte, ligne "
        f"par ligne.\n{_block(code)}")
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
    vals = [rng.randint(2, 70) for _ in range(3)]
    ajout = rng.randint(2, 70)
    nom = rng.choice(["jauges", "charges", "paliers", "mesures2"])
    premiere = f"TAB {nom} = {', '.join(map(str, vals))}"
    suite = [f"TAB.LEN {nom} -> n", '! "taille={n}"']
    original = _prog("\n".join([premiere] + suite))
    edited = _prog("\n".join(
        [premiere, f"TAB.PUSH {nom} -> {ajout}"] + suite))
    return _edit_candidate(
        rng, "add_array_push",
        f"juste après la création du tableau, ajoute {ajout} à la fin "
        f"de `{nom}` avec `TAB.PUSH`, avant le calcul de la taille.",
        original, edited, ["taille=4"], [premiere] + suite)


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


_GENERATORS: Dict[str, List[Callable]] = {
    "write_program": [
        _write_arithmetic, _write_tiers, _write_repeat, _write_while_drain,
        _write_function_two_args, _write_array_stats, _write_string_ops,
        _write_string_contains, _write_modulo, _write_grid],
    "fix_bug": [
        _fix_wrong_operator, _fix_off_by_one, _fix_inverted_condition,
        _fix_wrong_initial, _fix_missing_indent, _fix_wrong_index,
        _fix_function_return, _fix_while_direction],
    "complete_function": [
        _complete_affine, _complete_square, _complete_tiered,
        _complete_sum_loop, _complete_max_two, _complete_string_length,
        _complete_while_steps],
    "explain_code": [
        _explain_loop, _explain_condition, _explain_function,
        _explain_array, _explain_string, _explain_while],
    "edit_proposal": [
        _edit_change_threshold, _edit_add_output, _edit_change_label,
        _edit_extend_loop, _edit_add_push, _edit_change_multiplier,
        _edit_add_branch],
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
    prompt_hashes: Set[str] = set()
    output_hashes: Set[str] = set()
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            count += 1
            if record.get("prompt_sha256"):
                prompt_hashes.add(record["prompt_sha256"])
            if record.get("expected_output_sha256"):
                output_hashes.add(record["expected_output_sha256"])
    return prompt_hashes, output_hashes, count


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
                "source": "synthetic:shion_data/synthetic.py templates, "
                          "execution-verified (tree-walker + VM)",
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
                   eval_info: Optional[dict]) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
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
    if eval_info is not None:
        manifest["eval_disjointness"] = eval_info
    return manifest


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
        f"- Graine de génération : {manifest['seed']} (déterministe).",
        "",
        "## Contenu",
        "",
        f"`data/train_v7.jsonl` : {manifest['example_count']} exemples, un",
        "enregistrement JSON par ligne : `id`, `category`, `subcategory`,",
        "`grammar`, `messages` (system/user/assistant ; la réponse contient",
        "un bloc ```uvi, sauf `explain_code` qui ajoute l'explication et la",
        "sortie exacte), `expected_output`, `prompt_sha256`,",
        "`code_sha256`, `expected_output_sha256`, `source`, `license`.",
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
        "Cela réécrit `data/train_v7.jsonl`,",
        "`data/train_v7_manifest.json` et ce README. À graine égale, le",
        "fichier JSONL régénéré est identique (empreinte dans le",
        "manifeste). Le JSONL généré (8,3 Mo) n'est pas commité dans le",
        "dépôt : le générateur déterministe + l'empreinte du manifeste",
        "suffisent à le reproduire et à le vérifier byte pour byte.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère les données d'entraînement synthétiques "
                    "UVI v7 (TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
        "--out-dir", default=str(Path(__file__).resolve().parent),
        help="dossier shion_data de sortie")
    args = parser.parse_args(argv)

    eval_prompt_hashes: Set[str] = set()
    eval_output_hashes: Set[str] = set()
    eval_info = None
    eval_source = args.eval_tasks or args.eval_digests
    if eval_source and Path(eval_source).is_file():
        eval_prompt_hashes, eval_output_hashes, eval_count = \
            load_eval_digests(eval_source)
        eval_info = {
            "eval_tasks_file": Path(eval_source).name,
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
        seed=args.seed,
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes)
    elapsed = time.time() - start

    if eval_info is not None:
        eval_info["prompt_overlap"] = sum(
            1 for r in records if r["prompt_sha256"] in eval_prompt_hashes)
        eval_info["expected_output_overlap"] = sum(
            1 for r in records
            if r["expected_output_sha256"] in eval_output_hashes)
        eval_info["statement"] = (
            "hash-disjoint from PR #3 eval set: 0 prompt overlaps and "
            "0 expected-output overlaps among accepted examples")
        eval_info["hash_filtering_limits"] = (
            "exact-hash filtering only: it does not prove generator-"
            "family separation; structurally identical programs after "
            "name/literal neutralisation can exist on both sides. "
            "Reserve whole generator families for any generalisation "
            "confirmation (Ylan PR #5 review).")

    out_dir = Path(args.out_dir)
    file_sha256 = write_jsonl(records, out_dir / "data" / "train_v7.jsonl")
    manifest = build_manifest(stats, args.seed, file_sha256, eval_info)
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
