"""Générateur du jeu d'évaluation UVI v7 (grammaire indentée).

EVAL-ONLY — NE PAS UTILISER POUR L'ENTRAÎNEMENT.

Second protocole indépendant demandé sur l'issue #1 : tâches régénérées
contre la grammaire indentée v7 (`@SYNTAX INDENT`), strictement séparées
des données d'entraînement, ciblant les consignes composées, la
conservation de l'état d'entrée, les traces ordonnées et les diagnostics
(les tableaux et boucles sont présents sans dominer). Aucun LoRA n'est
lancé ni requis par ce lot.

Chaque tâche candidate est vérifiée par exécution avec le moteur v7
courant : le programme de référence doit parser sans nœud inconnu,
s'exécuter dans le tree-walker ET dans la VM bytecode avec la même
sortie, et cette sortie doit égaler exactement la trace attendue
calculée indépendamment en Python. Pour les diagnostics, le code cassé
doit produire le type et la ligne de diagnostic attendus dans le moteur,
et le code corrigé doit passer la même vérification. Un candidat qui
échoue est rejeté et compté, jamais corrigé en silence.

Provenance : 100 % synthétique, gabarits paramétrés de ce fichier,
aucune donnée externe, aucune sortie de modèle propriétaire.
Licence : celle du dépôt (GPL-3.0).

La graine de génération du jeu publié n'est pas dans le dépôt : le
générateur est déterministe à graine donnée, et le manifeste publié
contient les empreintes des tâches et des réponses attendues, ce qui
permet d'auditer le protocole sans publier les réponses attendues
(conformément à la demande de l'issue #1 : protocole, commit de
référence et agrégats, pas les réponses attendues ni les poids).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

HEADER = "@UVI\n@SYNTAX INDENT\n"

SYSTEM_PROMPT = (
    "Tu es Shion, l'assistant intégré à l'IDE UVI. Tu réponds en français, "
    "brièvement. Quand tu proposes du code UVI, mets le programme COMPLET "
    "dans un seul bloc ```uvi ... ```, en grammaire indentée v7 : le "
    "programme commence par les lignes `@UVI` puis `@SYNTAX INDENT`, les "
    "blocs sont indentés de quatre espaces, `! expr` affiche, "
    "`~ cond ->` ouvre un test et `|| ->` son alternative, `% N ->` "
    "répète N fois, `%% cond ->` répète tant que la condition est vraie, "
    "`DEF nom(a) ->` définit une fonction dont `_retour` est la valeur, "
    "`CALL nom(x) -> dest` récupère le résultat."
)

QUOTAS = {
    "composed_instructions": 50,
    "state_conservation": 40,
    "ordered_traces": 40,
    "diagnostics": 40,
    "write_fix_complete": 30,
}

_NAMES = ["score", "total", "compteur", "résultat", "valeur", "points",
          "niveau", "énergie", "vitesse", "prix", "nombre", "stock"]
_WORDS = ["bonjour", "soleil", "rivière", "montagne", "étoile", "jardin",
          "fenêtre", "musique", "voyage", "histoire", "lumière", "courage"]
_PEOPLE = ["Lina", "Hugo", "Maya", "Noah", "Jade", "Louis", "Emma", "Léo"]
_FUNCS = ["Calculer", "Transformer", "Evaluer", "Convertir", "Mesurer"]


# ---------------------------------------------------------------------------
# Vérification par exécution avec le moteur v7 courant.
# ---------------------------------------------------------------------------

def run_tree_walker(code: str) -> Tuple[List[str], List[dict]]:
    import uvi_engine as engine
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
    import uvi_engine as engine
    parser = engine.UVIParser(engine.UVILexer())
    try:
        result = engine.compile_and_run(
            (code or "").splitlines(), parser,
            engine.UVIBytecodeCompilerV2(), vfs=engine.InMemoryVFS())
    except Exception as exc:  # compilation impossible = échec de vérification
        return [], "%s: %s" % (type(exc).__name__, exc)
    return [str(x) for x in result.output], result.trapped


def parse_ok(code: str) -> Tuple[bool, str]:
    import uvi_engine as engine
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
    canonical = json.dumps([str(x) for x in expected_output],
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def diagnostic_digest(kind: str, line: int) -> str:
    return hashlib.sha256(
        json.dumps({"kind": kind, "line": line},
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def state_digest(encoded_state: dict) -> str:
    """Empreinte d'un état final typé {nom: encode_value(valeur)}.

    Engagement (pas un secret) sur l'état final COMPLET des
    variables du contrat d'état, par variante d'entrée : type,
    contenu et longueur des tableaux inclus. Sans lui, vérifier
    seulement le préfixe préservé d'un tableau laisse passer un
    programme qui n'ajoute rien (rejeu Ylan, issue #1, 18 déc.
    2026 : 10/10 tâches ``append_preserve_existing`` passaient
    ``vm_faithful`` sans aucun ajout)."""
    canonical = json.dumps(encoded_state, ensure_ascii=False,
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class Candidate:
    category: str
    subcategory: str
    instruction: str
    code: str                       # programme de référence (privé)
    expected_output: List[str]
    context_code: str = ""
    must_preserve_lines: List[str] = field(default_factory=list)
    # Mode d'entrée du contrat : "standalone" (script autonome noté
    # tel quel) ou "bench_provided" (le banc injecte bench_inputs
    # avant le candidat intact, sans supprimer d'instruction).
    input_mode: str = "standalone"
    bench_inputs: List[str] = field(default_factory=list)
    diagnostic: Optional[dict] = None   # {"kind":..., "line":...} (privé)
    extra_check: Optional[Callable[[], bool]] = field(
        default=None, repr=False)


def _prog(body: str) -> str:
    return HEADER + body.rstrip("\n") + "\n"


def _ask(body_instruction: str) -> str:
    return (body_instruction + " Réponds avec le programme complet en "
            "grammaire indentée v7 (en-tête `@UVI` / `@SYNTAX INDENT`, "
            "blocs indentés de quatre espaces) dans un bloc ```uvi.")


# ---------------------------------------------------------------------------
# Consignes composées : plusieurs exigences enchaînées, une seule trace.
# ---------------------------------------------------------------------------

def _composed_basket(rng):
    prix, qte = rng.randint(3, 45), rng.randint(2, 14)
    seuil = rng.choice([60, 100, 150, 200])
    remise = rng.choice([5, 10, 15, 20])
    total = prix * qte
    final = total - remise if total >= seuil else total
    statut = "remise appliquée" if total >= seuil else "sans remise"
    code = _prog(
        f"prix = {prix}\nquantité = {qte}\ntotal = prix * quantité\n"
        f'! "total={{total}}"\n'
        f"~ total >= {seuil} ->\n"
        f"    total = total - {remise}\n"
        f'    ! "remise appliquée"\n'
        f"|| ->\n"
        f'    ! "sans remise"\n'
        f'! "final={{total}}"')
    return Candidate(
        "composed_instructions", "basket_discount",
        _ask(f"Écris un programme UVI : prix={prix}, quantité={qte}. "
             f"Calcule total, affiche `total=<total>`, puis si total >= "
             f"{seuil} retire {remise} et affiche « remise appliquée », "
             f"sinon affiche « sans remise ». Affiche enfin "
             f"`final=<total>`."),
        code, [f"total={total}", statut, f"final={final}"])


def _composed_function_loop(rng):
    fn = rng.choice(_FUNCS)
    k, n = rng.randint(2, 9), rng.randint(3, 7)
    trace = [str(k * i) for i in range(1, n + 1)]
    total = k * n * (n + 1) // 2
    code = _prog(
        f"DEF {fn}(x) ->\n    _retour = x * {k}\n"
        f"total = 0\ni = 0\n% {n} ->\n"
        f"    i = i + 1\n"
        f"    CALL {fn}(i) -> v\n"
        f"    total = total + v\n"
        f"    ! v\n"
        f'! "total={{total}}"')
    return Candidate(
        "composed_instructions", "function_loop_accumulate",
        _ask(f"Écris un programme UVI avec une fonction `{fn}` qui "
             f"multiplie son argument par {k}. Pour i de 1 à {n} : "
             f"appelle {fn}(i), affiche le résultat et accumule-le dans "
             f"`total`. Affiche enfin `total=<total>`."),
        code, trace + [f"total={total}"])


def _composed_string(rng):
    mot = rng.choice(_WORDS)
    seuil = rng.choice([5, 6, 7])
    verdict = "long" if len(mot) >= seuil else "court"
    code = _prog(
        f's = "{mot}"\nSTR.LEN s -> n\nSTR.UPPER s -> u\n'
        f'! "{{u}}:{{n}}"\n'
        f"~ n >= {seuil} ->\n"
        f'    ! "long"\n'
        f"|| ->\n"
        f'    ! "court"')
    return Candidate(
        "composed_instructions", "string_len_upper_condition",
        _ask(f"Écris un programme UVI : s vaut « {mot} ». Affiche "
             f"`<S EN MAJUSCULES>:<longueur>`, puis « long » si la "
             f"longueur est >= {seuil}, sinon « court »."),
        code, [f"{mot.upper()}:{len(mot)}", verdict])


def _composed_array(rng):
    vals = [rng.randint(2, 40) for _ in range(4)]
    seuil = rng.choice([50, 80, 110])
    total = sum(vals)
    verdict = "objectif atteint" if total >= seuil else "objectif manqué"
    lignes = [f"TAB mesures = {', '.join(map(str, vals))}", "total = 0"]
    for i in range(4):
        lignes += [f"TAB.GET mesures -> {i} -> v{i}",
                   f"total = total + v{i}"]
    lignes += ['! "somme={total}"',
               f"~ total >= {seuil} ->",
               '    ! "objectif atteint"',
               "|| ->",
               '    ! "objectif manqué"']
    code = _prog("\n".join(lignes))
    return Candidate(
        "composed_instructions", "array_sum_threshold",
        _ask(f"Écris un programme UVI qui stocke {', '.join(map(str, vals))} "
             f"dans un tableau `mesures`, additionne les quatre éléments, "
             f"affiche `somme=<somme>`, puis « objectif atteint » si la "
             f"somme >= {seuil}, sinon « objectif manqué »."),
        code, [f"somme={total}", verdict])


def _composed_count_even(rng):
    n = rng.randint(6, 15)
    pairs = [i for i in range(1, n + 1) if i % 2 == 0]
    code = _prog(
        f"compteur = 0\ni = 0\n% {n} ->\n"
        f"    i = i + 1\n"
        f"    ~ i % 2 == 0 ->\n"
        f"        compteur = compteur + 1\n"
        f"        ! i\n"
        f'! "pairs={{compteur}}"')
    return Candidate(
        "composed_instructions", "loop_filter_count",
        _ask(f"Écris un programme UVI qui parcourt les nombres de 1 à "
             f"{n}, affiche chaque nombre pair, compte-les dans "
             f"`compteur`, puis affiche `pairs=<compteur>`."),
        code, [str(i) for i in pairs] + [f"pairs={len(pairs)}"])


# ---------------------------------------------------------------------------
# Conservation de l'état d'entrée : ne modifier que ce qui est demandé,
# prouver que le reste est intact dans la trace finale.
# ---------------------------------------------------------------------------

def _state_update_one(rng):
    a, b, c = (rng.randint(2, 90) for _ in range(3))
    delta = rng.randint(2, 30)
    initial = f"alpha = {a}\nbeta = {b}\ngamma = {c}\n"
    code = _prog(f"alpha = {a}\n"
                 f"alpha = alpha + {delta}\n"
                 '! "alpha={alpha} beta={beta} gamma={gamma}"')
    return Candidate(
        "state_conservation", "update_one_preserve_others",
        _ask(f"État d'entrée :\n```uvi\n{HEADER}{initial}```\n"
             f"`beta` et `gamma` sont fournis par le banc avant ton "
             f"programme : ne les réinitialise pas. Écris le programme "
             f"avec `alpha = {a}`, ajoute {delta} à `alpha` uniquement "
             f"(ne touche ni à `beta` ni à `gamma`), puis affiche "
             f"exactement `alpha=<alpha> beta=<beta> gamma=<gamma>`."),
        code, [f"alpha={a + delta} beta={b} gamma={c}"],
        context_code=HEADER + initial,
        must_preserve_lines=[f"beta = {b}", f"gamma = {c}"],
        input_mode="bench_provided",
        bench_inputs=[f"beta = {b}", f"gamma = {c}"])


def _state_lives(rng):
    nom = rng.choice(_PEOPLE)
    score, vies, tours = rng.randint(20, 200), rng.randint(4, 8), rng.randint(1, 3)
    initial = f'joueur = "{nom}"\nscore = {score}\nvies = {vies}\n'
    code = _prog(f"vies = {vies}\n"
                 f"% {tours} ->\n"
                 f"    vies = vies - 1\n"
                 '! "{joueur} score={score} vies={vies}"')
    return Candidate(
        "state_conservation", "decrement_preserve_identity",
        _ask(f"État d'entrée :\n```uvi\n{HEADER}{initial}```\n"
             f"`joueur` et `score` sont fournis par le banc avant ton "
             f"programme : ne les réinitialise pas. Écris le programme "
             f"avec `vies = {vies}`, retire 1 vie à chaque tour pendant "
             f"{tours} tours, sans jamais modifier `joueur` ni `score`, "
             f"puis affiche exactement "
             f"`<joueur> score=<score> vies=<vies>`."),
        code, [f"{nom} score={score} vies={vies - tours}"],
        context_code=HEADER + initial,
        must_preserve_lines=[f'joueur = "{nom}"', f"score = {score}"],
        input_mode="bench_provided",
        bench_inputs=[f'joueur = "{nom}"', f"score = {score}"])


def _state_table_append(rng):
    vals = [rng.randint(2, 60) for _ in range(3)]
    ajout, temoin = rng.randint(2, 60), rng.randint(100, 999)
    initial = (f"TAB relevés = {', '.join(map(str, vals))}\n"
               f"témoin = {temoin}\n")
    code = _prog(f"TAB.PUSH relevés -> {ajout}\n"
                 "TAB.LEN relevés -> n\n"
                 "TAB.GET relevés -> 0 -> premier\n"
                 '! "n={n} premier={premier} témoin={témoin}"')
    return Candidate(
        "state_conservation", "append_preserve_existing",
        _ask(f"État d'entrée :\n```uvi\n{HEADER}{initial}```\n"
             f"Le tableau `relevés` et `témoin` sont fournis par le "
             f"banc avant ton programme : ne les redéclare pas. Ajoute "
             f"{ajout} à la fin du tableau `relevés` sans modifier les "
             f"éléments existants ni `témoin`, puis affiche exactement "
             f"`n=<taille> premier=<premier élément> témoin=<témoin>`."),
        code, [f"n=4 premier={vals[0]} témoin={temoin}"],
        context_code=HEADER + initial,
        must_preserve_lines=[f"témoin = {temoin}"],
        input_mode="bench_provided",
        bench_inputs=[f"TAB relevés = {', '.join(map(str, vals))}",
                      f"témoin = {temoin}"])


def _state_rate(rng):
    base, taux, bonus = rng.randint(10, 90), rng.randint(2, 6), rng.randint(1, 20)
    initial = f"base = {base}\ntaux = {taux}\n"
    code = _prog("DEF Appliquer(x) ->\n"
                 "    _retour = x * taux\n"
                 f"CALL Appliquer(base) -> brut\n"
                 f"résultat = brut + {bonus}\n"
                 '! "base={base} taux={taux} résultat={résultat}"')
    return Candidate(
        "state_conservation", "function_reads_state",
        _ask(f"État d'entrée :\n```uvi\n{HEADER}{initial}```\n"
             f"`base` et `taux` sont fournis par le banc avant ton "
             f"programme : ne les réinitialise pas. Définis une fonction "
             f"qui multiplie son argument par le `taux` existant (sans le "
             f"modifier), applique-la à `base`, ajoute {bonus} au "
             f"résultat dans `résultat`, puis affiche exactement "
             f"`base=<base> taux=<taux> résultat=<résultat>`."),
        code, [f"base={base} taux={taux} résultat={base * taux + bonus}"],
        context_code=HEADER + initial,
        must_preserve_lines=[f"base = {base}", f"taux = {taux}"],
        input_mode="bench_provided",
        bench_inputs=[f"base = {base}", f"taux = {taux}"])


# ---------------------------------------------------------------------------
# Traces ordonnées : l'ordre exact des affichages est le critère.
# ---------------------------------------------------------------------------

def _trace_nested(rng):
    a, b = rng.randint(2, 4), rng.randint(2, 4)
    trace = [f"{i}-{j}" for i in range(1, a + 1) for j in range(1, b + 1)]
    code = _prog(
        f"i = 0\n% {a} ->\n"
        f"    i = i + 1\n"
        f"    j = 0\n"
        f"    % {b} ->\n"
        f"        j = j + 1\n"
        f'        ! "{{i}}-{{j}}"')
    return Candidate(
        "ordered_traces", "nested_loops_pairs",
        _ask(f"Écris un programme UVI qui affiche, dans cet ordre exact, "
             f"les paires `i-j` pour i de 1 à {a} et, pour chaque i, j "
             f"de 1 à {b} (boucles imbriquées)."),
        code, trace)


def _trace_labels(rng):
    n = rng.randint(5, 10)
    seuil = rng.randint(2, n - 1)
    trace = [f"{i}:{'haut' if i >= seuil else 'bas'}"
             for i in range(1, n + 1)]
    code = _prog(
        f"i = 0\n%% i < {n} ->\n"
        f"    i = i + 1\n"
        f"    ~ i >= {seuil} ->\n"
        f'        ! "{{i}}:haut"\n'
        f"    || ->\n"
        f'        ! "{{i}}:bas"')
    return Candidate(
        "ordered_traces", "while_threshold_labels",
        _ask(f"Écris un programme UVI avec une boucle WHILE qui, pour i "
             f"de 1 à {n}, affiche `i:bas` si i < {seuil} et `i:haut` "
             f"sinon, dans l'ordre croissant."),
        code, trace)


def _trace_calls(rng):
    fn = rng.choice(_FUNCS)
    k = rng.randint(2, 8)
    args = [rng.randint(2, 20) for _ in range(3)]
    code = _prog(
        f"DEF {fn}(x) ->\n    _retour = x + {k}\n" +
        "\n".join(f"CALL {fn}({a}) -> r{i}\n! r{i}"
                  for i, a in enumerate(args)))
    return Candidate(
        "ordered_traces", "sequential_calls",
        _ask(f"Écris un programme UVI avec une fonction `{fn}` qui "
             f"ajoute {k} à son argument. Appelle-la successivement "
             f"avec {args[0]}, puis {args[1]}, puis {args[2]}, en "
             f"affichant chaque résultat dans cet ordre."),
        code, [str(a + k) for a in args])


def _trace_countdown(rng):
    n = rng.randint(4, 9)
    mot = rng.choice(_WORDS)
    trace = [str(i) for i in range(n, 0, -1)] + [mot]
    code = _prog(
        f"i = {n}\n%% i > 0 ->\n"
        f"    ! i\n"
        f"    i = i - 1\n"
        f'! "{mot}"')
    return Candidate(
        "ordered_traces", "countdown_then_word",
        _ask(f"Écris un programme UVI qui affiche le compte à rebours "
             f"de {n} jusqu'à 1, un nombre par ligne, puis affiche "
             f"« {mot} » en dernier."),
        code, trace)


# ---------------------------------------------------------------------------
# Diagnostics : identifier type + ligne (corps, hors en-tête), puis corriger.
# ---------------------------------------------------------------------------

def _diagnostic_candidate(rng, subcategory, broken_body, fixed_body,
                          expected, description):
    broken = _prog(broken_body)
    _sortie, diagnostics = run_tree_walker(broken)
    if not diagnostics:
        raise ValueError("le code cassé ne produit aucun diagnostic")
    diag = diagnostics[0]
    instruction = (
        f"Ce programme UVI v7 est fautif. {description} "
        f"Réponds en indiquant le type de diagnostic du moteur et sa "
        f"ligne dans le corps du programme (première ligne après "
        f"l'en-tête = ligne 1), puis donne le programme complet corrigé "
        f"en grammaire indentée v7 dans un bloc ```uvi.\n"
        f"```uvi\n{broken}```")
    return Candidate(
        "diagnostics", subcategory, instruction, _prog(fixed_body),
        expected, context_code=broken,
        diagnostic={"kind": diag["kind"], "line": diag["line"]})


def _diag_missing_indent(rng):
    val, seuil = rng.randint(60, 99), rng.choice([40, 50, 60])
    return _diagnostic_candidate(
        rng, "missing_block_indent",
        f"score = {val}\n~ score >= {seuil} ->\n! \"admis\"\n",
        f"score = {val}\n~ score >= {seuil} ->\n    ! \"admis\"\n",
        ["admis"],
        "Il doit afficher « admis » quand le score atteint le seuil.")


def _diag_inline_body(rng):
    a, b = rng.randint(3, 40), rng.randint(2, 30)
    return _diagnostic_candidate(
        rng, "inline_block_body",
        f"x = {a}\n~ x > {b} -> ! \"grand\"\n",
        f"x = {a}\n~ x > {b} ->\n    ! \"grand\"\n",
        ["grand"] if a > b else [],
        "Il doit afficher « grand » si x dépasse le seuil, et rien sinon.")


def _diag_division_zero(rng):
    b, q = rng.randint(2, 12), rng.randint(3, 15)
    a = b * q
    return _diagnostic_candidate(
        rng, "division_by_zero",
        f"total = {a}\nparts = 0\npart = total / parts\n! part\n",
        f"total = {a}\nparts = {b}\npart = total / parts\n! part\n",
        ["%d.0" % q],
        f"Il doit partager {a} en {b} parts égales et afficher la part.")


def _diag_index(rng):
    vals = [rng.randint(2, 60) for _ in range(3)]
    idx = rng.randint(4, 8)
    return _diagnostic_candidate(
        rng, "index_out_of_bounds",
        f"TAB t = {', '.join(map(str, vals))}\nTAB.GET t -> {idx} -> v\n! v\n",
        f"TAB t = {', '.join(map(str, vals))}\nTAB.GET t -> 2 -> v\n! v\n",
        [str(vals[2])],
        "Il doit afficher le dernier élément du tableau.")


def _diag_duplicate_param(rng):
    k, arg = rng.randint(2, 9), rng.randint(3, 30)
    return _diagnostic_candidate(
        rng, "duplicate_parameter",
        f"DEF Double(x, x) ->\n    _retour = x * {k}\n"
        f"CALL Double({arg}) -> r\n! r\n",
        f"DEF Double(x) ->\n    _retour = x * {k}\n"
        f"CALL Double({arg}) -> r\n! r\n",
        [str(k * arg)],
        f"Il doit afficher {arg} multiplié par {k} via la fonction.")


def _diag_else_alone(rng):
    val = rng.randint(2, 90)
    return _diagnostic_candidate(
        rng, "else_without_if",
        f"x = {val}\n|| ->\n    ! \"autre\"\n",
        f"x = {val}\n~ x > 100 ->\n    ! \"grand\"\n|| ->\n    ! \"autre\"\n",
        ["autre"],
        "Il doit afficher « autre » quand x ne dépasse pas 100.")


def _diag_tab_indent(rng):
    mot = rng.choice(_WORDS)
    return _diagnostic_candidate(
        rng, "tab_indentation",
        f"~ 1 ->\n\t! \"{mot}\"\n",
        f"~ 1 ->\n    ! \"{mot}\"\n",
        [mot],
        f"Il doit afficher « {mot} ».")


def _diag_unterminated_string(rng):
    mot = rng.choice(_WORDS)
    return _diagnostic_candidate(
        rng, "unterminated_string",
        f'! "{mot}\n',
        f'! "{mot}"\n',
        [mot],
        f"Il doit afficher « {mot} ».")


# ---------------------------------------------------------------------------
# Écrire / corriger / compléter en syntaxe v7 (sans dominer le jeu).
# ---------------------------------------------------------------------------

def _write_function(rng):
    fn = rng.choice(_FUNCS)
    k, arg = rng.randint(2, 12), rng.randint(2, 40)
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k}\n"
                 f"CALL {fn}({arg}) -> r\n! r")
    return Candidate(
        "write_fix_complete", "write_function",
        _ask(f"Écris un programme UVI avec une fonction `{fn}` qui "
             f"multiplie son argument par {k}, appelle-la avec {arg} et "
             f"affiche le résultat."),
        code, [str(k * arg)])


def _fix_operator(rng):
    a, b = rng.randint(10, 80), rng.randint(2, 40)
    buggy = _prog(f"total = {a} - {b}\n! total")
    fixed = _prog(f"total = {a} + {b}\n! total")
    return Candidate(
        "write_fix_complete", "fix_operator",
        _ask(f"Ce programme doit additionner {a} et {b} mais il est "
             f"faux. Corrige-le et donne le programme complet :\n"
             f"```uvi\n{buggy}```"),
        fixed, [str(a + b)], context_code=buggy,
        extra_check=lambda: run_tree_walker(buggy)[0] != [str(a + b)])


def _complete_function(rng):
    fn = rng.choice(_FUNCS)
    k, arg = rng.randint(2, 15), rng.randint(2, 30)
    stub = _prog(f"# TODO : multiplier n par {k}\n"
                 f"DEF {fn}(n) ->\n    _retour = n\n"
                 f"CALL {fn}({arg}) -> r\n! r")
    fixed = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k}\n"
                  f"CALL {fn}({arg}) -> r\n! r")
    return Candidate(
        "write_fix_complete", "complete_function",
        _ask(f"Complète ce programme : la fonction `{fn}` doit "
             f"multiplier son argument par {k}. Donne le programme "
             f"complet :\n```uvi\n{stub}```"),
        fixed, [str(k * arg)], context_code=stub)


def _write_array_string(rng):
    vals = [rng.randint(2, 50) for _ in range(3)]
    mot = rng.choice(_WORDS)
    code = _prog(
        f"TAB t = {', '.join(map(str, vals))}\n"
        f"TAB.LEN t -> n\n"
        f's = "{mot}"\nSTR.UPPER s -> u\n'
        f'! "{{u}} n={{n}}"')
    return Candidate(
        "write_fix_complete", "write_array_string",
        _ask(f"Écris un programme UVI qui stocke "
             f"{', '.join(map(str, vals))} dans un tableau `t`, puis "
             f"affiche « {mot} » en majuscules suivi de ` n=<taille du "
             f"tableau>` sur la même ligne."),
        code, [f"{mot.upper()} n=3"])


_GENERATORS: Dict[str, List[Callable]] = {
    "composed_instructions": [
        _composed_basket, _composed_function_loop, _composed_string,
        _composed_array, _composed_count_even],
    "state_conservation": [
        _state_update_one, _state_lives, _state_table_append, _state_rate],
    "ordered_traces": [
        _trace_nested, _trace_labels, _trace_calls, _trace_countdown],
    "diagnostics": [
        _diag_missing_indent, _diag_inline_body, _diag_division_zero,
        _diag_index, _diag_duplicate_param, _diag_else_alone,
        _diag_tab_indent, _diag_unterminated_string],
    "write_fix_complete": [
        _write_function, _fix_operator, _complete_function,
        _write_array_string],
}


def _prompt_digest(instruction: str) -> str:
    return hashlib.sha256(instruction.encode("utf-8")).hexdigest()


# Attentes de sortie par variante (revue Ylan 18 déc., rejeu VM) :
# comparer seulement la sortie nominale laisse passer `! 12` sur
# « afficher le stock fourni » (12/12/12 au lieu de 12/19/25).
# Le générateur calcule donc la trace attendue des deux variantes
# perturbées en exécutant la référence avec les entrées du banc
# perturbées (même perturbation que le harnais), et publie leurs
# empreintes à côté de l'empreinte nominale.
_PRESERVE_SCALAR = re.compile(r"^((?:[^\W\d]|_)\w*)\s*=\s*(.+)$", re.UNICODE)
_PRESERVE_TAB = re.compile(
    r"^TAB\s+((?:[^\W\d]|_)\w*)\s*=\s*(.+)$", re.UNICODE)


def _perturbed(value, variant: int):
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + (7 if variant == 1 else 13)
    if type(value) is float:
        return value + (0.5 if variant == 1 else 1.25)
    if type(value) is str:
        return value + ("-bis" if variant == 1 else "-ter")
    if isinstance(value, list):
        return [_perturbed(item, variant) for item in value]
    return value


def _uvi_literal(value) -> str:
    if type(value) is bool:
        return "True" if value else "False"
    if type(value) is str:
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _preserved_names(cand: Candidate) -> set:
    names = set()
    for line in list(cand.must_preserve_lines) + \
            (cand.context_code or "").splitlines():
        tab = _PRESERVE_TAB.match(line.strip())
        scalar = _PRESERVE_SCALAR.match(line.strip())
        if tab:
            names.add(tab.group(1))
        elif scalar and line in cand.must_preserve_lines:
            names.add(scalar.group(1))
    return names


def _variant_bench_inputs(cand: Candidate, variant: int) -> List[str]:
    preserved = _preserved_names(cand)
    lines = []
    for line in cand.bench_inputs:
        tab = _PRESERVE_TAB.match(line.strip())
        scalar = _PRESERVE_SCALAR.match(line.strip())
        if tab:
            name = tab.group(1)
            value = [ast.literal_eval(part.strip())
                     for part in tab.group(2).split(",")]
            if name in preserved and variant:
                value = _perturbed(value, variant)
            lines.append("TAB %s = %s" % (
                name, ", ".join(_uvi_literal(v) for v in value)))
        elif scalar:
            name = scalar.group(1)
            value = ast.literal_eval(scalar.group(2).strip())
            if name in preserved and variant:
                value = _perturbed(value, variant)
            lines.append("%s = %s" % (name, _uvi_literal(value)))
        else:
            lines.append(line)
    return lines


def _final_state_names(cand: Candidate) -> List[str]:
    """Variables du contrat d'état, même dérivation que le harnais
    (``harness._preserve_spec``) : lignes à préserver, plus les
    tableaux du contexte des tâches de conservation (ex. ``relevés``,
    dont l'état final complet — préfixe perturbé + valeur ajoutée —
    est engagé, pas seulement le préfixe)."""
    names: List[str] = []
    for line in cand.must_preserve_lines:
        tab = _PRESERVE_TAB.match(line.strip())
        scalar = _PRESERVE_SCALAR.match(line.strip())
        name = tab.group(1) if tab else scalar.group(1) if scalar \
            else None
        if name and name not in names:
            names.append(name)
    if cand.category == "state_conservation":
        for line in (cand.context_code or "").splitlines():
            tab = _PRESERVE_TAB.match(line.strip())
            if tab and tab.group(1) not in names:
                names.append(tab.group(1))
    return names


def _reference_final_state(code: str, names: List[str]) \
        -> Optional[dict]:
    """État final typé des variables du contrat, tree-walker ET VM.

    None si un moteur échoue, trap, diverge ou ne produit pas une
    variable du contrat (candidat rejeté par l'appelant). Le code de
    référence est de confiance : exécution en processus, comme le
    reste de la vérification du générateur."""
    from eval_v7.constrained import encode_value
    import uvi_engine as engine
    host = engine.HeadlessHost()
    moteur = engine.UVIEngine(host, engine.InMemoryVFS())
    try:
        moteur.run_sequence(code.splitlines())
    except Exception:
        return None
    if moteur.last_errors:
        return None
    try:
        result = engine.compile_and_run(
            code.splitlines(), engine.UVIParser(engine.UVILexer()),
            engine.UVIBytecodeCompilerV2(), vfs=engine.InMemoryVFS())
    except Exception:
        return None
    if result.trapped is not None:
        return None
    interp = {name: encode_value(moteur.memoire[name])
              for name in names if name in moteur.memoire}
    vm = {name: encode_value(result.variables[name])
          for name in names
          if name in (result.variables or {})}
    if len(interp) != len(names) or interp != vm:
        return None
    return interp


def variant_expected_final_states(cand: Candidate) \
        -> Optional[List[dict]]:
    """États finaux complets attendus [nominal, variante 1,
    variante 2] pour une tâche bench_provided, obtenus en exécutant
    la référence avec les entrées du banc (perturbées comme prévu).
    Pour ``append_preserve_existing`` : tableau d'entrée perturbé
    suivi d'exactement la valeur demandée, plus le témoin perturbé.
    Aucune instruction particulière n'est imposée au candidat :
    seul l'état final compte, quelle que soit la voie autorisée."""
    names = _final_state_names(cand)
    if not names:
        return None
    _head, _, body = cand.code.partition(HEADER)
    states = []
    for variant in (0, 1, 2):
        code = (HEADER
                + "\n".join(_variant_bench_inputs(cand, variant))
                + "\n" + body)
        state = _reference_final_state(code, names)
        if state is None:
            return None
        states.append(state)
    return states


def variant_expected_outputs(cand: Candidate) -> Optional[List[List[str]]]:
    """Traces attendues [nominale, variante 1, variante 2] pour une
    tâche bench_provided, vérifiées tree-walker + VM. None si une
    variante ne vérifie pas (candidat rejeté par l'appelant)."""
    outputs = [list(cand.expected_output)]
    _head, _, body = cand.code.partition(HEADER)
    for variant in (1, 2):
        code = (HEADER + "\n".join(_variant_bench_inputs(cand, variant))
                + "\n" + body)
        verified = verify_code(code, [])
        if not (verified["parse"] and verified["run"]
                and verified["vm_agree"]):
            return None
        outputs.append(list(verified["actual_output"]))
    return outputs


def generate_eval_set(seed: int, quotas: Optional[Dict[str, int]] = None,
                      exclude_digests: Optional[set] = None,
                      reference_commit: str = "") -> Tuple[List[dict], List[dict], dict]:
    """Génère le jeu d'évaluation v7 vérifié par exécution.

    Retourne (tâches_publiques, réponses_privées, stats). Les tâches
    publiques ne contiennent ni le programme de référence ni la trace
    attendue en clair : seulement leurs empreintes SHA-256.
    Déterministe à graine donnée."""
    quotas = dict(quotas or QUOTAS)
    rng = random.Random(seed)
    public: List[dict] = []
    private: List[dict] = []
    seen = set(exclude_digests or set())
    stats = {"attempts": 0, "accepted": 0, "rejected_verification": 0,
             "rejected_duplicate": 0, "by_category": {},
             "by_subcategory": {}}
    for category, quota in quotas.items():
        generators = list(_GENERATORS[category])
        rng.shuffle(generators)
        accepted = 0
        attempts = 0
        while accepted < quota and attempts < quota * 60 + 100:
            attempts += 1
            stats["attempts"] += 1
            # Rotation sur les gabarits : aucune sous-catégorie ne domine.
            cand = generators[(attempts - 1) % len(generators)](rng)
            digest = _prompt_digest(cand.instruction)
            if digest in seen:
                stats["rejected_duplicate"] += 1
                continue
            if cand.input_mode == "bench_provided":
                # Même contrat que le harnais : entrées injectées
                # après l'en-tête, programme de référence intact.
                head, _, body = cand.code.partition(HEADER)
                to_verify = (HEADER + "\n".join(cand.bench_inputs)
                             + "\n" + body)
            else:
                to_verify = cand.code
            verified = verify_code(to_verify, cand.expected_output)
            ok = (verified["parse"] and verified["run"]
                  and verified["vm_agree"] and verified["output_match"])
            if ok and cand.extra_check is not None:
                ok = bool(cand.extra_check())
            if ok and cand.must_preserve_lines:
                if cand.input_mode == "bench_provided":
                    ok = all(line in cand.bench_inputs
                             for line in cand.must_preserve_lines)
                else:
                    ok = all(line in cand.code
                             for line in cand.must_preserve_lines)
            variant_outputs = None
            variant_final_states = None
            if ok and cand.input_mode == "bench_provided":
                variant_outputs = variant_expected_outputs(cand)
                ok = variant_outputs is not None
                if ok:
                    variant_final_states = \
                        variant_expected_final_states(cand)
                    ok = variant_final_states is not None
            if not ok:
                stats["rejected_verification"] += 1
                continue
            seen.add(digest)
            task_id = "uvi-eval-v7-%04d" % (len(public) + 1)
            record = {
                "id": task_id,
                "category": cand.category,
                "subcategory": cand.subcategory,
                "eval_only": True,
                "not_for_training": True,
                "grammar": "uvi-v7-indent",
                "reference_commit": reference_commit,
                "system_prompt": SYSTEM_PROMPT,
                "instruction": cand.instruction,
                "context_code": cand.context_code,
                "must_preserve_lines": cand.must_preserve_lines,
                "input_mode": cand.input_mode,
                "expected_output_sha256": output_digest(cand.expected_output),
                "prompt_sha256": digest,
                "source": "synthetic:eval_v7/generator.py templates, "
                          "execution-verified (tree-walker + VM)",
                "license": "GPL-3.0 (repo license); synthetic template output",
            }
            if cand.diagnostic is not None:
                record["diagnostic_sha256"] = diagnostic_digest(
                    cand.diagnostic["kind"], cand.diagnostic["line"])
            if variant_outputs is not None:
                record["expected_output_variant_sha256"] = [
                    output_digest(out) for out in variant_outputs]
            if variant_final_states is not None:
                record["expected_final_state_variant_sha256"] = [
                    state_digest(state)
                    for state in variant_final_states]
            public.append(record)
            private.append({
                "id": task_id,
                "category": cand.category,
                "subcategory": cand.subcategory,
                "reference_code": cand.code,
                "expected_output": cand.expected_output,
                "expected_output_variants": variant_outputs,
                "expected_final_state_variants": variant_final_states,
                "diagnostic": cand.diagnostic,
            })
            accepted += 1
            stats["accepted"] += 1
            stats["by_category"][category] = \
                stats["by_category"].get(category, 0) + 1
            key = "%s/%s" % (category, cand.subcategory)
            stats["by_subcategory"][key] = \
                stats["by_subcategory"].get(key, 0) + 1
    stats["pass_rate"] = (stats["accepted"] / stats["attempts"]
                          if stats["attempts"] else 0.0)
    stats["verification_reject_rate"] = (
        stats["rejected_verification"] / stats["attempts"]
        if stats["attempts"] else 0.0)
    return public, private, stats


def write_jsonl(records: List[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère le jeu d'évaluation UVI v7 (EVAL-ONLY).")
    parser.add_argument("--seed", type=int, required=True,
                        help="graine de génération (non publiée)")
    parser.add_argument("--out-public", required=True)
    parser.add_argument("--out-private", required=True,
                        help="réponses attendues, à NE PAS committer")
    parser.add_argument("--out-manifest", default="")
    parser.add_argument("--reference-commit", default="")
    args = parser.parse_args(argv)
    public, private, stats = generate_eval_set(
        args.seed, reference_commit=args.reference_commit)
    write_jsonl(public, args.out_public)
    write_jsonl(private, args.out_private)
    manifest = {
        "eval_only": True,
        "not_for_training": True,
        "grammar": "uvi-v7-indent",
        "reference_commit": args.reference_commit,
        "task_count": len(public),
        "by_category": stats["by_category"],
        "by_subcategory": stats["by_subcategory"],
        "by_input_mode": {mode: sum(1 for t in public
                                    if t["input_mode"] == mode)
                          for mode in sorted({t["input_mode"]
                                              for t in public})},
        "generation": {k: stats[k] for k in (
            "attempts", "accepted", "rejected_verification",
            "rejected_duplicate", "pass_rate",
            "verification_reject_rate")},
        "tasks_sha256": hashlib.sha256(
            "".join(t["prompt_sha256"] for t in public)
            .encode("utf-8")).hexdigest(),
        "expected_outputs_sha256": hashlib.sha256(
            "".join(t["expected_output_sha256"] for t in public)
            .encode("utf-8")).hexdigest(),
        "expected_final_states_sha256": hashlib.sha256(
            "".join(h for t in public for h in
                    t.get("expected_final_state_variant_sha256") or [])
            .encode("utf-8")).hexdigest(),
        "final_state_committed_tasks": sum(
            1 for t in public
            if t.get("expected_final_state_variant_sha256")),
    }
    if args.out_manifest:
        with open(args.out_manifest, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
