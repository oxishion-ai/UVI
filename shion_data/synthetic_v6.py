"""Générateur de données synthétiques UVI v7, version 6 (Track B).

TRAINING-ONLY. Contexte : le run Micro v5 (PR #10, banc gelé
``6df1784``) parse 36/40, exécute 32/40 (25/40 en v4), validation
synthétique 14/24 fidèles, mais ``vm_faithful`` reste 0/40 sur
l'éval. La copie exacte courte est acquise sur la distribution
d'entraînement ; elle ne transfère pas aux consignes d'éval plus
longues et composées (fonction inventée, nom muté, variables jamais
définies). La v6 est un curriculum de **transfert longueur /
composition** : les mêmes exercices de copie exacte, mais noyés
dans des consignes longues multi-étapes proches du format d'éval
(état d'entrée en bloc de code, plusieurs exigences numérotées,
format de sortie imposé, rappel de grammaire indentée v7) — sans
jamais entraîner sur l'éval : gabarits, formulations et vocabulaires
nouveaux, familles ``train-v6/…`` disjointes des familles d'éval,
le fichier public ne sert qu'aux empreintes de rejet.

- ``long_state_composed`` (25 %) : état d'entrée (3-4 variables,
  dont une chaîne) à conserver tel quel, modification nommée,
  puis boucle/seuil/ajout, affichage au format imposé.
- ``long_def_call_composed`` (25 %) : fonction au nom imposé
  (``n * k + c``), deux appels ou appels en boucle, étiquettes et
  format exacts, parfois verdict sur seuil.
- ``long_loop_composed`` (20 %) : bornes exactes, accumulation /
  comptage / trace filtrée par pas, ligne finale imposée.
- ``long_list_composed`` (15 %) : tableau donné, ajouts exacts,
  longueur/premier/dernier/somme, format imposé.
- ``long_minimal_pair`` (15 %) : paires minimales en consigne
  longue — même texte, exactement un nombre, un nom ou un seuil
  diffère ; groupes contrastifs atomiques de 2.

12 000 exemples par défaut (graine 20261224), consignes longues
(cible médiane ~300-450 caractères, plusieurs phrases ou bloc
d'état + exigences), chaque exemple vérifié par exécution (parse
sans UnknownNode, tree-walker == VM == trace indépendante),
corpus historique jamais lu/entraîné (deprecated/do-not-train),
éval jamais entraînée, recouvrement consignes/traces = 0 par
empreintes. Provenance : 100 % synthétique, licence du dépôt
(GPL-3.0), bibliothèque standard uniquement ; infrastructure
v3/v5 réutilisée par import sans modifier v3/v4/v5.

Régénération depuis la racine du dépôt :

    python3 -m shion_data.synthetic_v6 \\
        --eval-tasks ../UVI-eval-frozen-6df1784/eval_v7/tasks_public.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from shion_data.synthetic import (
    SYSTEM_PROMPT,
    code_digest,
    dataset_size_stats,
    load_eval_digests,
    output_digest,
    overlap_counts,
    prompt_digest,
    write_jsonl,
)
from shion_data.synthetic_v3 import (
    EVAL_GENERATOR_FAMILIES_EXCLUDED,
    _candidate_ok,
    call_names,
    def_names,
)
from shion_data.synthetic_v4 import prompt_length_stats
from shion_data.synthetic_v4 import group_aware_split as _v4_split
from shion_data.synthetic_v5 import (
    CandidateV5,
    _block,
    _cand,
    _fn_name,
    _print_vars,
    _prog,
)

__all__ = [
    "GENERATOR_VERSION", "DEFAULT_SEED", "DEFAULT_COUNT", "QUOTAS",
    "CATEGORIES", "PAIR_CATEGORIES", "scaled_quotas",
    "generate_dataset", "group_aware_split", "build_manifest",
    "prompt_length_stats", "write_jsonl", "TRAIN_GENERATOR_FAMILIES",
    "EVAL_GENERATOR_FAMILIES_EXCLUDED", "load_eval_digests",
    "overlap_counts", "def_names", "call_names", "main",
]

GENERATOR_VERSION = "v6"
DEFAULT_SEED = 20261224

QUOTAS = {
    "long_state_composed": 3000,
    "long_def_call_composed": 3000,
    "long_loop_composed": 2400,
    "long_list_composed": 1800,
    "long_minimal_pair": 1800,
}
DEFAULT_COUNT = sum(QUOTAS.values())  # 12 000
CATEGORIES = tuple(QUOTAS)
PAIR_CATEGORIES = ("long_minimal_pair",)

CATEGORY_RATIONALE = {
    "long_state_composed": "given entry state preserved verbatim "
                           "inside a long multi-step instruction; "
                           "only the named variable changes, then "
                           "loop/threshold/append and exact format",
    "long_def_call_composed": "imposed function name and constants "
                              "copied exactly through a long "
                              "instruction with two calls, loop "
                              "calls or a threshold verdict",
    "long_loop_composed": "exact bounds stated among several "
                          "requirements; accumulation/count/trace "
                          "with an imposed final line",
    "long_list_composed": "given list, exact appends, then "
                          "length/first/last/sum in an imposed "
                          "format, all inside a long instruction",
    "long_minimal_pair": "minimal pairs in long instructions: "
                         "identical text except one number, name "
                         "or threshold; copying the sibling fails",
}

TRAIN_GENERATOR_FAMILIES = tuple(
    "train-v6/%s" % category for category in QUOTAS)
assert not set(QUOTAS) & set(EVAL_GENERATOR_FAMILIES_EXCLUDED)

# Vocabulaire propre au lot v6 (nouveau par rapport à v2-v5).
_VARS = ["ardoise", "balise", "compas", "davier", "equerre",
         "fanal", "gibet", "herse", "isolant", "jalon", "kiosque",
         "levier", "manivelle", "niveau", "oriflamme", "poulie",
         "quenouille", "rambarde", "sonde", "treuil", "urnes",
         "verrou", "wagonnet", "yard", "zinc", "ancre", "berceau",
         "cric", "doloire", "etau", "flotteur", "gouvernail"]
_PEOPLE = ["Agathe", "Basile", "Camille", "Damien", "Estelle",
           "Fabien", "Garance", "Henri", "Iris", "Jules", "Katia",
           "Lucien", "Manon", "Nestor", "Odile", "Pascal", "Quitterie",
           "Romain", "Solene", "Tanguy", "Ursule", "Victor", "Wendy",
           "Xavier", "Yannick", "Zoe", "Anselme", "Brigitte",
           "Celestin", "Dorothee"]
_WORDS = ["brume", "cendre", "dune", "ecume", "falaise", "galet",
          "houle", "isthme", "jetee", "lagune", "maree", "nacre",
          "onde", "phare", "quai", "recif", "sillage", "tangage",
          "vague", "alize", "berge", "chenal", "derive", "embarcadere",
          "flot", "goulet", "havre", "ilot", "jet", "kayak"]
_ARRAYS = ["balises", "jalons", "poulies", "sondes", "treuils",
           "verrous", "ancres", "crics", "fanaux", "gouvernails",
           "leviers", "niveaux", "oriflammes", "rambardes", "wagonnets"]
_LABEL_PAIRS = [
    ("cap tenu", "cap perdu"), ("voile haute", "voile basse"),
    ("maree montante", "maree descendante"),
    ("phare visible", "phare masque"), ("quai libre", "quai occupe"),
    ("vent favorable", "vent contraire"),
    ("chargement complet", "chargement partiel"),
    ("route degagee", "route barree"),
    ("signal clair", "signal brouille"),
    ("cale pleine", "cale vide"),
]
_GRAMMAR = ("Réponds avec le programme complet en grammaire indentée "
            "v7 (en-tête `@UVI` / `@SYNTAX INDENT`, blocs indentés "
            "de quatre espaces) dans un bloc ```uvi.")
_GRAMMAR_SHORT = "Programme complet v7 indenté, bloc ```uvi."


def _grammar(rng):
    return rng.choice([_GRAMMAR, _GRAMMAR_SHORT,
                       "Donne le programme complet en bloc ```uvi, "
                       "grammaire indentée v7."])


def _state_block(initial: List[str]) -> str:
    return ("Voici l'état d'entrée, à conserver tel quel au début "
            "du programme :\n" + _block(_prog("\n".join(initial))))


def _candidate_ok_v6(cand: CandidateV5) -> bool:
    if cand.category == "long_def_call_composed":
        defs, calls = def_names(cand.code), call_names(cand.code)
        if not (defs and calls and set(calls) <= set(defs)):
            return False
    # Consignes longues : c'est la définition du lot.
    if not 170 <= len(cand.instruction) <= 1100:
        return False
    return _candidate_ok(cand)


def _pick_vars(rng, count):
    return rng.sample(_VARS, count)


# ---------------------------------------------------------------------------
# long_state_composed
# ---------------------------------------------------------------------------

def _state_modify_format(rng):
    names = _pick_vars(rng, 3)
    values = [rng.randint(3, 240) for _ in names]
    person = rng.choice(_PEOPLE)
    target_idx = rng.randrange(3)
    target, delta = names[target_idx], rng.randint(2, 90)
    signe, mot = rng.choice([("+", "Ajoute"), ("-", "Retire")])
    initial = [f"{n} = {v}" for n, v in zip(names, values)]
    initial.append(f'nom = "{person}"')
    order = ["nom"] + names
    fmt = " ".join("%s=<%s>" % (n, n) for n in order)
    final = list(values)
    final[target_idx] += delta if signe == "+" else -delta
    prompt = rng.choice([
        _state_block(initial) + f"\n{mot} {delta} à `{target}` "
        f"uniquement, sans toucher aux autres variables, puis "
        f"affiche exactement `{fmt}`. " + _grammar(rng),
        f"Écris un programme UVI. État de départ imposé : "
        + ", ".join(f"{n}={v}" for n, v in zip(names, values))
        + f', nom="{person}". {mot} {delta} à `{target}` seulement, '
        f"conserve tout le reste tel quel, puis affiche exactement "
        f"`{fmt}`. " + _grammar(rng),
    ])
    code = _prog("\n".join(
        initial + [f"{target} = {target} {signe} {delta}",
                   _print_vars(order)]))
    original = _prog("\n".join(initial + [_print_vars(order)]))
    expected = ["nom=%s %s" % (person, " ".join(
        "%s=%d" % p for p in zip(names, final)))]
    return [_cand(
        "long_state_composed", "state_modify_format", prompt, code,
        expected, formulation="long_composed", register="neutral",
        copy_focus="state_modify_named_long", rng=rng,
        skeleton="long_state_modify",
        variant_params={"names": names, "values": values,
                        "target": target, "delta": delta},
        copied_values=names + [person] + [str(v) for v in values]
        + [str(delta)],
        untouched_names=[n for n in names if n != target] + ["nom"],
        preserve_lines=initial, original_code=original)]


def _state_modify_loop(rng):
    names = _pick_vars(rng, 2)
    values = [rng.randint(2, 60), rng.randint(2, 40)]
    person = rng.choice(_PEOPLE)
    tours = rng.randint(3, 7)
    pas = rng.randint(2, 15)
    initial = [f"{names[0]} = {values[0]}",
               f"{names[1]} = {values[1]}",
               f'nom = "{person}"']
    prompt = (_state_block(initial)
              + f"\nEnsuite, répète {tours} fois : ajoute {pas} à "
              f"`{names[0]}` et affiche « {names[0]}=<valeur> » "
              f"après chaque ajout. À la fin, affiche exactement "
              f"« nom=<nom> {names[1]}=<{names[1]}> », sans avoir "
              f"jamais modifié `{names[1]}` ni `nom`. "
              + _grammar(rng))
    code = _prog("\n".join(initial + [
        f"% {tours} ->",
        f"    {names[0]} = {names[0]} + {pas}",
        f'    ! "{names[0]}={{{names[0]}}}"',
        f'! "nom={{nom}} {names[1]}={{{names[1]}}}"']))
    trace = [f"{names[0]}={values[0] + pas * i}"
             for i in range(1, tours + 1)]
    trace.append(f"nom={person} {names[1]}={values[1]}")
    return [_cand(
        "long_state_composed", "state_modify_loop", prompt, code,
        trace, formulation="long_composed", register="neutral",
        copy_focus="state_loop_long", rng=rng,
        skeleton="long_state_loop",
        variant_params={"names": names, "values": values,
                        "tours": tours, "pas": pas},
        copied_values=names + [person, str(values[0]),
                               str(values[1]), str(tours), str(pas)],
        untouched_names=[names[1], "nom"],
        preserve_lines=initial)]


def _state_threshold(rng):
    names = _pick_vars(rng, 2)
    value, seuil = rng.randint(5, 300), rng.randint(40, 280)
    autre = rng.randint(2, 99)
    oui, non = rng.choice(_LABEL_PAIRS)
    delta = rng.randint(2, 60)
    initial = [f"{names[0]} = {value}", f"{names[1]} = {autre}"]
    final = value + delta
    verdict = oui if final >= seuil else non
    prompt = (_state_block(initial)
              + f"\nAjoute d'abord {delta} à `{names[0]}`. Si "
              f"`{names[0]}` atteint alors au moins {seuil}, "
              f"affiche « {oui} : <{names[0]}> », sinon affiche "
              f"« {non} : <{names[0]}> ». Dans les deux cas, "
              f"affiche ensuite « {names[1]}=<{names[1]}> » sans "
              f"avoir modifié `{names[1]}`. " + _grammar(rng))
    code = _prog("\n".join(initial + [
        f"{names[0]} = {names[0]} + {delta}",
        f"~ {names[0]} >= {seuil} ->",
        f'    ! "{oui} : {{{names[0]}}}"',
        "|| ->",
        f'    ! "{non} : {{{names[0]}}}"',
        f'! "{names[1]}={{{names[1]}}}"']))
    return [_cand(
        "long_state_composed", "state_threshold_display", prompt,
        code, [f"{verdict} : {final}", f"{names[1]}={autre}"],
        formulation="long_composed", register="neutral",
        copy_focus="state_threshold_long", rng=rng,
        skeleton="long_state_threshold",
        variant_params={"names": names, "value": value,
                        "seuil": seuil, "delta": delta},
        copied_values=names + [str(value), str(autre), str(delta),
                               str(seuil), oui, non],
        untouched_names=[names[1]], preserve_lines=initial)]


def _state_two_modifies(rng):
    names = _pick_vars(rng, 3)
    values = [rng.randint(5, 200) for _ in names]
    d1, d2 = rng.randint(2, 50), rng.randint(2, 50)
    initial = [f"{n} = {v}" for n, v in zip(names, values)]
    fmt = " ".join("%s=<%s>" % (n, n) for n in names)
    final = [values[0] + d1, values[1] - d2, values[2]]
    prompt = rng.choice([
        _state_block(initial)
        + f"\nAjoute {d1} à `{names[0]}`, retire {d2} à "
        f"`{names[1]}`, ne touche pas à `{names[2]}`, puis affiche "
        f"exactement `{fmt}`. " + _grammar(rng),
        f"Programme UVI complet. Départ : "
        + ", ".join(f"{n}={v}" for n, v in zip(names, values))
        + f". D'abord +{d1} sur `{names[0]}`, ensuite -{d2} sur "
        f"`{names[1]}`, `{names[2]}` inchangé. Affichage final "
        f"exact : `{fmt}`. " + _grammar(rng),
    ])
    code = _prog("\n".join(initial + [
        f"{names[0]} = {names[0]} + {d1}",
        f"{names[1]} = {names[1]} - {d2}",
        _print_vars(names)]))
    return [_cand(
        "long_state_composed", "state_two_modifies", prompt, code,
        [" ".join("%s=%d" % p for p in zip(names, final))],
        formulation="long_composed", register="neutral",
        copy_focus="state_two_modify_long", rng=rng,
        skeleton="long_state_two",
        variant_params={"names": names, "values": values,
                        "d1": d1, "d2": d2},
        copied_values=names + [str(v) for v in values]
        + [str(d1), str(d2)],
        untouched_names=[names[2]], preserve_lines=initial)]


# ---------------------------------------------------------------------------
# long_def_call_composed
# ---------------------------------------------------------------------------

def _def_two_calls_format(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 9), rng.randint(1, 40)
    a, b = rng.sample(range(2, 60), 2)
    label = rng.choice(_WORDS)
    prompt = rng.choice([
        f"Écris un programme UVI avec une fonction `{fn}` qui "
        f"multiplie son argument par {k} puis ajoute {c}. "
        f"Appelle-la d'abord avec {a}, puis avec {b}, en affichant "
        f"chaque résultat sous la forme exacte « {label} "
        f"{fn}(<argument>)=<résultat> ». Ne définis aucune autre "
        f"fonction. " + _grammar(rng),
        f"Programme complet : définis `{fn}(n)` qui renvoie "
        f"n * {k} + {c}. Deux appels imposés, dans cet ordre : "
        f"{a} puis {b}. Chaque ligne affichée : « {label} "
        f"{fn}(<argument>)=<résultat> », rien d'autre. "
        + _grammar(rng),
    ])
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({a}) -> r\n"
        f'! "{label} {fn}({a})={{r}}"\n'
        f"CALL {fn}({b}) -> r\n"
        f'! "{label} {fn}({b})={{r}}"')
    trace = [f"{label} {fn}({a})={a * k + c}",
             f"{label} {fn}({b})={b * k + c}"]
    return [_cand(
        "long_def_call_composed", "def_two_calls_format", prompt,
        code, trace, formulation="long_composed",
        register="neutral", copy_focus="def_name_args_long", rng=rng,
        skeleton="long_def_two_calls",
        variant_params={"fn": fn, "k": k, "c": c, "a": a, "b": b},
        copied_values=[fn, label, str(k), str(c), str(a), str(b)])]


def _def_call_loop(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 8), rng.randint(0, 30)
    start, pas, tours = rng.randint(1, 30), rng.randint(2, 12), \
        rng.randint(3, 6)
    prompt = (f"Écris un programme UVI complet. Définis une fonction "
              f"`{fn}` qui renvoie n * {k} + {c}. Ensuite, pour "
              f"chaque valeur en partant de {start} et en avançant "
              f"de {pas} à chaque tour, {tours} tours en tout, "
              f"appelle `{fn}` avec la valeur courante et affiche "
              f"« {fn}(<valeur>)=<résultat> ». " + _grammar(rng))
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"valeur = {start}\n% {tours} ->\n"
        f"    CALL {fn}(valeur) -> r\n"
        f'    ! "{fn}({{valeur}})={{r}}"\n'
        f"    valeur = valeur + {pas}")
    trace = []
    v = start
    for _ in range(tours):
        trace.append(f"{fn}({v})={v * k + c}")
        v += pas
    return [_cand(
        "long_def_call_composed", "def_call_loop", prompt, code,
        trace, formulation="long_composed", register="neutral",
        copy_focus="def_loop_long", rng=rng,
        skeleton="long_def_loop",
        variant_params={"fn": fn, "k": k, "c": c, "start": start,
                        "pas": pas, "tours": tours},
        copied_values=[fn, str(k), str(start), str(pas),
                       str(tours)] + ([str(c)] if c else []))]


def _def_threshold_result(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 9), rng.randint(1, 50)
    arg = rng.randint(3, 60)
    seuil = rng.randint(30, 400)
    oui, non = rng.choice(_LABEL_PAIRS)
    result = arg * k + c
    verdict = oui if result >= seuil else non
    prompt = (f"Programme UVI : définis `{fn}(n)` qui calcule "
              f"n * {k} + {c}, appelle-la une seule fois avec {arg}, "
              f"affiche d'abord « {fn}({arg})=<résultat> », puis, "
              f"si le résultat atteint au moins {seuil}, affiche "
              f"« {oui} », sinon affiche « {non} ». Aucun autre "
              f"affichage. " + _grammar(rng))
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({arg}) -> r\n"
        f'! "{fn}({arg})={{r}}"\n'
        f"~ r >= {seuil} ->\n"
        f'    ! "{oui}"\n'
        f"|| ->\n"
        f'    ! "{non}"')
    return [_cand(
        "long_def_call_composed", "def_threshold_result", prompt,
        code, [f"{fn}({arg})={result}", verdict],
        formulation="long_composed", register="neutral",
        copy_focus="def_threshold_long", rng=rng,
        skeleton="long_def_threshold",
        variant_params={"fn": fn, "k": k, "c": c, "arg": arg,
                        "seuil": seuil},
        copied_values=[fn, str(k), str(c), str(arg), str(seuil),
                       oui, non])]


def _def_two_args_format(rng):
    fn = _fn_name(rng)
    k = rng.randint(2, 9)
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    a2, b2 = rng.randint(2, 50), rng.randint(2, 50)
    label = rng.choice(_WORDS)
    prompt = (f"Écris un programme UVI avec une fonction `{fn}` à "
              f"deux arguments qui renvoie le premier multiplié par "
              f"{k}, plus le second. Appelle-la avec {a} et {b}, "
              f"puis avec {a2} et {b2}, en affichant chaque fois "
              f"« {label}=<résultat> ». Respecte l'ordre des appels "
              f"et n'affiche rien d'autre. " + _grammar(rng))
    code = _prog(
        f"DEF {fn}(x, y) ->\n    _retour = x * {k} + y\n"
        f"CALL {fn}({a}, {b}) -> r\n"
        f'! "{label}={{r}}"\n'
        f"CALL {fn}({a2}, {b2}) -> r\n"
        f'! "{label}={{r}}"')
    trace = [f"{label}={a * k + b}", f"{label}={a2 * k + b2}"]
    return [_cand(
        "long_def_call_composed", "def_two_args_format", prompt,
        code, trace, formulation="long_composed",
        register="neutral", copy_focus="def_two_args_long", rng=rng,
        skeleton="long_def_two_args",
        variant_params={"fn": fn, "k": k, "a": a, "b": b,
                        "a2": a2, "b2": b2},
        copied_values=[fn, label, str(k), str(a), str(b),
                       str(a2), str(b2)])]


# ---------------------------------------------------------------------------
# long_loop_composed
# ---------------------------------------------------------------------------

def _loop_sum_final(rng):
    start, pas, tours = rng.randint(1, 40), rng.randint(2, 12), \
        rng.randint(4, 10)
    label = rng.choice(_WORDS)
    end = start + pas * (tours - 1)
    total = sum(start + pas * i for i in range(tours))
    prompt = rng.choice([
        f"Écris un programme UVI qui parcourt les nombres de "
        f"{start} à {end} inclus en avançant de {pas} à chaque "
        f"tour, affiche chaque nombre sur sa propre ligne, "
        f"accumule leur somme au passage, puis affiche exactement "
        f"« {label}=<somme> » en dernière ligne. "
        + _grammar(rng),
        f"Programme complet : boucle de {start} jusqu'à {end} "
        f"inclus, pas de {pas}. À chaque tour, affiche le nombre "
        f"courant ; à la fin, affiche « {label}=<somme de tous "
        f"les nombres affichés> ». Aucune autre ligne. "
        + _grammar(rng),
    ])
    code = _prog(
        f"somme = 0\ni = {start}\n%% i <= {end} ->\n"
        f'    ! "{{i}}"\n'
        f"    somme = somme + i\n"
        f"    i = i + {pas}\n"
        f'! "{label}={{somme}}"')
    trace = [str(start + pas * i) for i in range(tours)]
    trace.append(f"{label}={total}")
    return [_cand(
        "long_loop_composed", "loop_trace_sum_final", prompt, code,
        trace, formulation="long_composed", register="neutral",
        copy_focus="loop_bounds_sum_long", rng=rng,
        skeleton="long_loop_sum",
        variant_params={"start": start, "end": end, "pas": pas},
        copied_values=[label, str(start), str(end), str(pas)])]


def _loop_count_threshold(rng):
    start, pas, tours = rng.randint(1, 60), rng.randint(3, 15), \
        rng.randint(5, 12)
    seuil = start + pas * rng.randint(1, tours - 2)
    end = start + pas * (tours - 1)
    count = sum(1 for i in range(tours)
                if start + pas * i >= seuil)
    prompt = (f"Programme UVI complet : parcours les valeurs de "
              f"{start} à {end} inclus par pas de {pas}, affiche "
              f"chaque valeur, compte au passage combien de valeurs "
              f"atteignent au moins {seuil}, puis affiche exactement "
              f"« compte=<nombre> » en dernière ligne. "
              + _grammar(rng))
    code = _prog(
        f"compte = 0\ni = {start}\n%% i <= {end} ->\n"
        f'    ! "{{i}}"\n'
        f"    ~ i >= {seuil} ->\n"
        f"        compte = compte + 1\n"
        f"    i = i + {pas}\n"
        f'! "compte={{compte}}"')
    trace = [str(start + pas * i) for i in range(tours)]
    trace.append(f"compte={count}")
    return [_cand(
        "long_loop_composed", "loop_count_threshold", prompt, code,
        trace, formulation="long_composed", register="neutral",
        copy_focus="loop_count_long", rng=rng,
        skeleton="long_loop_count",
        variant_params={"start": start, "end": end, "pas": pas,
                        "seuil": seuil},
        copied_values=[str(start), str(end), str(pas), str(seuil)])]


def _loop_desc_label(rng):
    pas, tours = rng.randint(2, 11), rng.randint(4, 9)
    end = rng.randint(0, 50)
    start = end + pas * (tours - 1)
    label = rng.choice(_WORDS)
    mot = rng.choice(["termine", "fini", "halte", "rideau", "stop"])
    prompt = (f"Écris un programme UVI qui compte à rebours de "
              f"{start} jusqu'à {end} inclus en retirant {pas} à "
              f"chaque tour. Chaque ligne affichée doit avoir la "
              f"forme exacte « {label} <nombre> », et après la "
              f"boucle, affiche « {mot} » sur sa propre ligne, "
              f"rien d'autre. " + _grammar(rng))
    code = _prog(
        f"i = {start}\n%% i >= {end} ->\n"
        f'    ! "{label} {{i}}"\n'
        f"    i = i - {pas}\n"
        f'! "{mot}"')
    trace = [f"{label} {start - pas * i}" for i in range(tours)]
    trace.append(mot)
    return [_cand(
        "long_loop_composed", "loop_desc_label_final", prompt, code,
        trace, formulation="long_composed", register="neutral",
        copy_focus="loop_desc_long", rng=rng,
        skeleton="long_loop_desc",
        variant_params={"start": start, "end": end, "pas": pas},
        copied_values=[label, mot, str(start), str(end), str(pas)])]


def _loop_accumulate_var(rng):
    var = rng.choice(_VARS)
    depart, pas, tours = rng.randint(2, 120), rng.randint(2, 25), \
        rng.randint(3, 8)
    signe, mot = rng.choice([("+", "ajoute"), ("-", "retire")])
    delta = pas if signe == "+" else -pas
    prompt = (f"Programme UVI : la variable `{var}` part de "
              f"{depart}. Répète {tours} fois l'opération suivante : "
              f"{mot} {pas} à `{var}`, puis affiche exactement "
              f"« {var}=<valeur> ». Après la boucle, affiche "
              f"« fin {var}=<valeur finale> ». " + _grammar(rng))
    code = _prog(
        f"{var} = {depart}\n% {tours} ->\n"
        f"    {var} = {var} {signe} {pas}\n"
        f'    ! "{var}={{{var}}}"\n'
        f'! "fin {var}={{{var}}}"')
    trace = [f"{var}={depart + delta * i}"
             for i in range(1, tours + 1)]
    trace.append(f"fin {var}={depart + delta * tours}")
    return [_cand(
        "long_loop_composed", "loop_accumulate_var_final", prompt,
        code, trace, formulation="long_composed",
        register="neutral", copy_focus="loop_accum_long", rng=rng,
        skeleton="long_loop_accum",
        variant_params={"var": var, "depart": depart, "pas": pas,
                        "tours": tours},
        copied_values=[var, str(depart), str(pas), str(tours)])]


# ---------------------------------------------------------------------------
# long_list_composed
# ---------------------------------------------------------------------------

def _list_append_stats(rng):
    nom = rng.choice(_ARRAYS)
    vals = [rng.randint(2, 90) for _ in range(rng.randint(3, 5))]
    ajout = rng.randint(2, 90)
    label = rng.choice(_WORDS)
    final = vals + [ajout]
    prompt = (f"Écris un programme UVI. Le tableau `{nom}` contient "
              f"au départ, dans cet ordre : "
              + ", ".join(map(str, vals))
              + f". Ajoute {ajout} à la fin du tableau, puis "
              f"affiche exactement « {label} taille=<taille> "
              f"premier=<premier élément> dernier=<dernier "
              f"élément> », en lisant ces valeurs dans le tableau "
              f"après l'ajout. " + _grammar(rng))
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.PUSH {nom} -> {ajout}\n"
        f"TAB.LEN {nom} -> taille\n"
        f"TAB.GET {nom} -> 0 -> premier\n"
        f"TAB.GET {nom} -> {len(final) - 1} -> dernier\n"
        f'! "{label} taille={{taille}} premier={{premier}} '
        f'dernier={{dernier}}"')
    expected = [f"{label} taille={len(final)} premier={final[0]} "
                f"dernier={final[-1]}"]
    return [_cand(
        "long_list_composed", "list_append_stats", prompt, code,
        expected, formulation="long_composed", register="neutral",
        copy_focus="list_append_long", rng=rng,
        skeleton="long_list_stats",
        variant_params={"nom": nom, "vals": vals, "ajout": ajout},
        copied_values=[nom, label] + [str(v) for v in vals]
        + [str(ajout)])]


def _list_two_appends_sum(rng):
    nom = rng.choice(_ARRAYS)
    vals = [rng.randint(2, 60) for _ in range(3)]
    a1, a2 = rng.randint(2, 60), rng.randint(2, 60)
    final = vals + [a1, a2]
    prompt = (f"Programme UVI complet : crée le tableau `{nom}` "
              f"avec les valeurs " + ", ".join(map(str, vals))
              + f" dans cet ordre, ajoute ensuite {a1} puis {a2} "
              f"à la fin, affiche chaque élément sur sa propre "
              f"ligne dans l'ordre du tableau, puis affiche "
              f"« somme=<somme de tous les éléments> ». "
              + _grammar(rng))
    lines = [f"TAB {nom} = {', '.join(map(str, vals))}",
             f"TAB.PUSH {nom} -> {a1}",
             f"TAB.PUSH {nom} -> {a2}"]
    for i in range(len(final)):
        lines.append(f"TAB.GET {nom} -> {i} -> e")
        lines.append('! "{e}"')
    lines.append("somme = " + " + ".join(map(str, final)))
    lines.append('! "somme={somme}"')
    code = _prog("\n".join(lines))
    trace = [str(v) for v in final] + [f"somme={sum(final)}"]
    return [_cand(
        "long_list_composed", "list_two_appends_trace_sum", prompt,
        code, trace, formulation="long_composed",
        register="neutral", copy_focus="list_two_append_long",
        rng=rng, skeleton="long_list_two",
        variant_params={"nom": nom, "vals": vals, "a1": a1,
                        "a2": a2},
        copied_values=[nom] + [str(v) for v in vals]
        + [str(a1), str(a2)])]


def _list_state_append(rng):
    nom = rng.choice(_ARRAYS)
    vals = [rng.randint(2, 80) for _ in range(rng.randint(3, 4))]
    ajout = rng.randint(2, 80)
    var = rng.choice(_VARS)
    valeur = rng.randint(2, 99)
    initial = [f"TAB {nom} = {', '.join(map(str, vals))}",
               f"{var} = {valeur}"]
    final = vals + [ajout]
    prompt = (_state_block(initial)
              + f"\nAjoute {ajout} à la fin de `{nom}`, sans "
              f"modifier `{var}`, puis affiche exactement "
              f"« {var}=<{var}> taille=<taille de {nom}> "
              f"dernier=<dernier élément de {nom}> ». "
              + _grammar(rng))
    code = _prog("\n".join(initial + [
        f"TAB.PUSH {nom} -> {ajout}",
        f"TAB.LEN {nom} -> taille",
        f"TAB.GET {nom} -> {len(final) - 1} -> dernier",
        f'! "{var}={{{var}}} taille={{taille}} '
        f'dernier={{dernier}}"']))
    expected = [f"{var}={valeur} taille={len(final)} "
                f"dernier={final[-1]}"]
    return [_cand(
        "long_list_composed", "list_state_append", prompt, code,
        expected, formulation="long_composed", register="neutral",
        copy_focus="list_state_long", rng=rng,
        skeleton="long_list_state",
        variant_params={"nom": nom, "vals": vals, "ajout": ajout,
                        "var": var, "valeur": valeur},
        copied_values=[nom, var] + [str(v) for v in vals]
        + [str(ajout), str(valeur)],
        untouched_names=[var], preserve_lines=initial)]


# ---------------------------------------------------------------------------
# long_minimal_pair : même consigne longue, UN élément diffère.
# ---------------------------------------------------------------------------

def _pair_long_number(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 9), rng.randint(1, 40)
    a = rng.randint(3, 50)
    b1, b2 = rng.sample(range(3, 60), 2)
    label = rng.choice(_WORDS)
    group = []
    for b in (b1, b2):
        prompt = (f"Écris un programme UVI avec une fonction `{fn}` "
                  f"qui multiplie son argument par {k} puis ajoute "
                  f"{c}. Appelle-la d'abord avec {a}, puis avec {b}, "
                  f"en affichant chaque résultat sous la forme "
                  f"exacte « {label} {fn}(<argument>)=<résultat> ». "
                  f"Ne définis aucune autre fonction. "
                  + _GRAMMAR)
        code = _prog(
            f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
            f"CALL {fn}({a}) -> r\n"
            f'! "{label} {fn}({a})={{r}}"\n'
            f"CALL {fn}({b}) -> r\n"
            f'! "{label} {fn}({b})={{r}}"')
        group.append(_cand(
            "long_minimal_pair", "pair_long_call_arg", prompt, code,
            [f"{label} {fn}({a})={a * k + c}",
             f"{label} {fn}({b})={b * k + c}"],
            formulation="long_composed", register="neutral",
            copy_focus="pair_long_number", rng=rng,
            skeleton="long_pair_arg",
            variant_params={"fn": fn, "k": k, "c": c, "a": a,
                            "b": b},
            copied_values=[fn, label, str(k), str(c), str(a),
                           str(b)]))
    return group


def _pair_long_name(rng):
    k, c = rng.randint(2, 9), rng.randint(1, 40)
    a, b = rng.sample(range(3, 60), 2)
    label = rng.choice(_WORDS)
    fns = []
    while len(fns) < 2:
        name = _fn_name(rng)
        if name not in fns:
            fns.append(name)
    group = []
    for fn in fns:
        prompt = (f"Écris un programme UVI avec une fonction `{fn}` "
                  f"qui multiplie son argument par {k} puis ajoute "
                  f"{c}. Appelle-la d'abord avec {a}, puis avec {b}, "
                  f"en affichant chaque résultat sous la forme "
                  f"exacte « {label} {fn}(<argument>)=<résultat> ». "
                  f"Ne définis aucune autre fonction. "
                  + _GRAMMAR)
        code = _prog(
            f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
            f"CALL {fn}({a}) -> r\n"
            f'! "{label} {fn}({a})={{r}}"\n'
            f"CALL {fn}({b}) -> r\n"
            f'! "{label} {fn}({b})={{r}}"')
        group.append(_cand(
            "long_minimal_pair", "pair_long_function_name", prompt,
            code,
            [f"{label} {fn}({a})={a * k + c}",
             f"{label} {fn}({b})={b * k + c}"],
            formulation="long_composed", register="neutral",
            copy_focus="pair_long_name", rng=rng,
            skeleton="long_pair_name",
            variant_params={"fn": fn, "k": k, "c": c, "a": a,
                            "b": b},
            copied_values=[fn, label, str(k), str(c), str(a),
                           str(b)]))
    return group


def _pair_long_threshold(rng):
    names = _pick_vars(rng, 2)
    autre = rng.randint(2, 99)
    seuil = rng.randint(60, 260)
    delta = rng.randint(2, 50)
    oui, non = rng.choice(_LABEL_PAIRS)
    dessous = seuil - delta - rng.randint(1, 40)
    dessus = seuil - delta + rng.randint(0, 40)
    values = [dessous, dessus]
    if rng.random() < 0.5:
        values.reverse()
    group = []
    for value in values:
        initial = [f"{names[0]} = {value}",
                   f"{names[1]} = {autre}"]
        final = value + delta
        verdict = oui if final >= seuil else non
        prompt = (_state_block(initial)
                  + f"\nAjoute d'abord {delta} à `{names[0]}`. Si "
                  f"`{names[0]}` atteint alors au moins {seuil}, "
                  f"affiche « {oui} : <{names[0]}> », sinon affiche "
                  f"« {non} : <{names[0]}> ». Dans les deux cas, "
                  f"affiche ensuite « {names[1]}=<{names[1]}> » "
                  f"sans avoir modifié `{names[1]}`. " + _GRAMMAR)
        code = _prog("\n".join(initial + [
            f"{names[0]} = {names[0]} + {delta}",
            f"~ {names[0]} >= {seuil} ->",
            f'    ! "{oui} : {{{names[0]}}}"',
            "|| ->",
            f'    ! "{non} : {{{names[0]}}}"',
            f'! "{names[1]}={{{names[1]}}}"']))
        group.append(_cand(
            "long_minimal_pair", "pair_long_threshold_flip", prompt,
            code, [f"{verdict} : {final}", f"{names[1]}={autre}"],
            formulation="long_composed", register="neutral",
            copy_focus="pair_long_threshold", rng=rng,
            skeleton="long_pair_threshold",
            variant_params={"names": names, "value": value,
                            "seuil": seuil, "delta": delta},
            copied_values=names + [str(value), str(autre),
                                   str(delta), str(seuil), oui, non],
            untouched_names=[names[1]], preserve_lines=initial))
    return group


_BUILDERS: Dict[str, List[Callable]] = {
    "long_state_composed": [
        _state_modify_format, _state_modify_loop, _state_threshold,
        _state_two_modifies],
    "long_def_call_composed": [
        _def_two_calls_format, _def_call_loop,
        _def_threshold_result, _def_two_args_format],
    "long_loop_composed": [
        _loop_sum_final, _loop_count_threshold, _loop_desc_label,
        _loop_accumulate_var],
    "long_list_composed": [
        _list_append_stats, _list_two_appends_sum,
        _list_state_append],
    "long_minimal_pair": [
        _pair_long_number, _pair_long_name, _pair_long_threshold],
}
assert set(_BUILDERS) == set(QUOTAS)


def scaled_quotas(total: int) -> Dict[str, int]:
    """Quotas proportionnels, somme exacte, paires toujours paires."""
    if total <= 0:
        raise ValueError("count doit être strictement positif")
    base_total = sum(QUOTAS.values())
    quotas: Dict[str, int] = {}
    remainders = []
    for category, quota in QUOTAS.items():
        exact = total * quota / base_total
        quotas[category] = int(exact)
        remainders.append((exact - int(exact), category))
    leftover = total - sum(quotas.values())
    for _frac, category in sorted(remainders, reverse=True)[:leftover]:
        quotas[category] += 1
    for category in PAIR_CATEGORIES:
        if quotas[category] % 2 == 1:
            donor = max((c for c in quotas
                         if c not in PAIR_CATEGORIES),
                        key=lambda c: quotas[c])
            if quotas[donor] > 0:
                quotas[category] += 1
                quotas[donor] -= 1
            else:
                quotas[category] -= 1
                quotas[donor] += 1
    assert sum(quotas.values()) == total
    return quotas


def _record(cand: CandidateV5, p_hash: str, c_hash: str,
            o_hash: str) -> dict:
    prompt = cand.instruction
    return {
        "id": "",
        "category": cand.category,
        "subcategory": cand.subcategory,
        "grammar": "uvi-v7-indent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": cand.assistant},
        ],
        "expected_output": [str(x) for x in cand.expected_output],
        "prompt_sha256": p_hash,
        "code_sha256": c_hash,
        "expected_output_sha256": o_hash,
        "generator_version": GENERATOR_VERSION,
        "generator_family": "train-v6/%s/%s" % (
            cand.category, cand.subcategory),
        "source": "synthetic:shion_data/synthetic_v6.py templates "
                  "(generator v6), execution-verified "
                  "(tree-walker + VM)",
        "license": "GPL-3.0 (repo license); synthetic template output",
        "formulation": cand.formulation,
        "register": cand.register,
        "copy_focus": cand.copy_focus,
        "prompt_chars": len(prompt),
        "prompt_words": len(prompt.split()),
        "prompt_lines": prompt.count("\n") + 1,
        "contrast_group": cand.contrast_group or None,
        "variant": cand.variant if cand.contrast_group else None,
        "group_size": cand.group_size,
        "skeleton": cand.skeleton,
        "variant_params": cand.variant_params,
        "copied_values": list(cand.copied_values),
        "forbidden_values": list(cand.forbidden_values),
        "untouched_names": list(cand.untouched_names),
        "preserve_lines": list(cand.preserve_lines),
    }


def generate_dataset(seed: int = DEFAULT_SEED,
                     quotas: Optional[Dict[str, int]] = None,
                     eval_prompt_hashes: Optional[Set[str]] = None,
                     eval_output_hashes: Optional[Set[str]] = None,
                     exclude_prompt_hashes: Optional[Set[str]] = None,
                     exclude_code_hashes: Optional[Set[str]] = None,
                     ) -> Tuple[List[dict], dict]:
    """Génère le jeu v6 vérifié. Déterministe à graine donnée.

    Même contrat que v5 : disjonction par empreintes vis-à-vis de
    l'évaluation et d'un pool existant optionnel, groupes
    contrastifs atomiques jamais tronqués ni séparés."""
    quotas = dict(QUOTAS if quotas is None else quotas)
    unknown = set(quotas) - set(_BUILDERS)
    if unknown:
        raise ValueError("catégories inconnues : %s" % sorted(unknown))
    if any(q < 0 for q in quotas.values()):
        raise ValueError("quotas négatifs interdits")
    eval_prompt_hashes = eval_prompt_hashes or set()
    eval_output_hashes = eval_output_hashes or set()
    exclude_prompt_hashes = exclude_prompt_hashes or set()
    exclude_code_hashes = exclude_code_hashes or set()
    rng = random.Random(seed)
    units: List[List[dict]] = []
    seen_prompts: Set[str] = set()
    seen_codes: Set[str] = set()
    group_counter = 0
    stats = {
        "attempts": 0, "group_attempts": 0, "accepted": 0,
        "rejected_verification": 0, "duplicates_removed": 0,
        "rejected_eval_overlap_prompt": 0,
        "rejected_eval_overlap_output": 0,
        "rejected_excluded_overlap": 0,
        "rejected_groups": 0, "contrast_groups": 0,
        "skipped_group_too_big_for_quota": 0,
        "group_sizes": {},
        "by_category": {}, "by_subcategory": {},
        "by_formulation": {}, "by_register": {}, "by_copy_focus": {},
        "verification_rejects_by_subcategory": {},
    }
    for category, quota in quotas.items():
        if quota == 0:
            continue
        builders = list(_BUILDERS[category])
        rng.shuffle(builders)
        accepted = 0
        attempts = 0
        while accepted < quota and attempts < quota * 80 + 200:
            builder = builders[attempts % len(builders)]
            attempts += 1
            stats["group_attempts"] += 1
            group = builder(rng)
            if len(group) > quota - accepted:
                stats["skipped_group_too_big_for_quota"] += len(group)
                continue
            stats["attempts"] += len(group)
            hashes = [(prompt_digest(c.instruction),
                       code_digest(c.code),
                       output_digest(c.expected_output))
                      for c in group]
            reason = None
            if any(p in eval_prompt_hashes for p, _c, _o in hashes):
                reason = "rejected_eval_overlap_prompt"
            elif any(o in eval_output_hashes for _p, _c, o in hashes):
                reason = "rejected_eval_overlap_output"
            elif any(p in exclude_prompt_hashes
                     or c in exclude_code_hashes
                     for p, c, _o in hashes):
                reason = "rejected_excluded_overlap"
            elif (len({p for p, _c, _o in hashes}) != len(group)
                    or len({c for _p, c, _o in hashes}) != len(group)
                    or any(p in seen_prompts or c in seen_codes
                           for p, c, _o in hashes)):
                reason = "duplicates_removed"
            if reason is not None:
                stats[reason] += len(group)
                stats["rejected_groups"] += 1
                continue
            failed = [c for c in group if not _candidate_ok_v6(c)]
            if failed:
                stats["rejected_verification"] += len(group)
                stats["rejected_groups"] += 1
                for cand in failed:
                    key = "%s/%s" % (category, cand.subcategory)
                    rej = stats["verification_rejects_by_subcategory"]
                    rej[key] = rej.get(key, 0) + 1
                continue
            if len(group) > 1:
                group_counter += 1
                group_id = "cg6-%06d" % group_counter
                stats["contrast_groups"] += 1
            else:
                group_id = ""
            unit = []
            for variant, (cand, (p_hash, c_hash, o_hash)) in enumerate(
                    zip(group, hashes)):
                cand.contrast_group = group_id
                cand.variant = variant
                cand.group_size = len(group)
                seen_prompts.add(p_hash)
                seen_codes.add(c_hash)
                unit.append(_record(cand, p_hash, c_hash, o_hash))
                stats["by_category"][category] = \
                    stats["by_category"].get(category, 0) + 1
                key = "%s/%s" % (category, cand.subcategory)
                stats["by_subcategory"][key] = \
                    stats["by_subcategory"].get(key, 0) + 1
                stats["by_formulation"][cand.formulation] = \
                    stats["by_formulation"].get(cand.formulation, 0) + 1
                stats["by_register"][cand.register] = \
                    stats["by_register"].get(cand.register, 0) + 1
                stats["by_copy_focus"][cand.copy_focus] = \
                    stats["by_copy_focus"].get(cand.copy_focus, 0) + 1
            size_key = str(len(group))
            stats["group_sizes"][size_key] = \
                stats["group_sizes"].get(size_key, 0) + 1
            units.append(unit)
            accepted += len(group)
            stats["accepted"] += len(group)
    rng.shuffle(units)
    records = [record for unit in units for record in unit]
    for index, record in enumerate(records, start=1):
        record["id"] = "uvi-train-v7-v6-%05d" % index
    stats["prompt_length"] = prompt_length_stats(records)
    return records, stats


def group_aware_split(records: List[dict], val_fraction: float = 0.1,
                      seed: int = DEFAULT_SEED
                      ) -> Tuple[List[dict], List[dict]]:
    return _v4_split(records, val_fraction=val_fraction, seed=seed)


def build_manifest(stats: dict, seed: int, file_sha256: str,
                   eval_info: Optional[dict],
                   extra: Optional[dict] = None) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7_v6.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
        "generator": "shion_data/synthetic_v6.py",
        "generator_version": GENERATOR_VERSION,
        "subcategory_count": len(stats["by_subcategory"]),
        "seed": seed,
        "example_count": stats["accepted"],
        "default_quotas": QUOTAS,
        "category_rationale": CATEGORY_RATIONALE,
        "by_category": stats["by_category"],
        "by_subcategory": stats["by_subcategory"],
        "by_formulation": stats["by_formulation"],
        "by_register": stats["by_register"],
        "by_copy_focus": stats.get("by_copy_focus", {}),
        "prompt_length": stats.get("prompt_length", {}),
        "contrast_groups": stats["contrast_groups"],
        "group_sizes": stats["group_sizes"],
        "generator_family_separation": {
            "train_families": list(TRAIN_GENERATOR_FAMILIES),
            "eval_families_excluded": list(
                EVAL_GENERATOR_FAMILIES_EXCLUDED),
            "statement": (
                "train generator families (train-v6/* templates and "
                "phrasings) are disjoint from eval generator families "
                "(PR #3): no shared category/subcategory names, "
                "skeletons or phrasings; skills overlap by design, "
                "templates do not. Eval public file used only for "
                "prompt/output digest rejection, in addition to this "
                "family separation."),
        },
        "combined_pool_guidance": (
            "v6 is sized (12,000) for a curated pool of about 6,000 "
            "(v6 4,500 + v5 replay 1,500) seen in full epochs; "
            "generate with --exclude-jsonl pointing at the v5 JSONL "
            "so no prompt/code digest is shared, and keep "
            "contrast_group together in train/val splits "
            "(group_aware_split; cg5- v5 and cg6- v6 group ids do "
            "not collide)"),
        "split_guidance": (
            "keep contrast_group together in train/val splits "
            "(group_aware_split); minimal-pair variants must not "
            "straddle the split"),
        "generation": {
            "attempts": stats["attempts"],
            "group_attempts": stats["group_attempts"],
            "accepted": stats["accepted"],
            "rejected_verification": stats["rejected_verification"],
            "duplicates_removed": stats["duplicates_removed"],
            "rejected_eval_overlap_prompt":
                stats["rejected_eval_overlap_prompt"],
            "rejected_eval_overlap_output":
                stats["rejected_eval_overlap_output"],
            "rejected_excluded_overlap":
                stats["rejected_excluded_overlap"],
            "rejected_groups": stats["rejected_groups"],
            "skipped_group_too_big_for_quota":
                stats.get("skipped_group_too_big_for_quota", 0),
            "verification_rejects_by_subcategory":
                stats["verification_rejects_by_subcategory"],
        },
        "verification": (
            "every accepted example: parse without UnknownNode, "
            "tree-walker output == VM output == independently computed "
            "expected trace; every CALL targets a DEF in the same "
            "program; copied_values present in instruction and code/"
            "output; preserve_lines verbatim; untouched_names "
            "assigned once; prompts 170..1100 chars (long composed "
            "instructions); minimal pairs are groups of exactly 2 "
            "differing in one number, name or threshold value"),
        "deduplication": "by prompt_sha256 and code_sha256, plus "
                         "optional exclusion digests from an existing "
                         "pool (--exclude-jsonl); contrast groups "
                         "accepted/rejected atomically, never "
                         "truncated",
        "provenance": (
            "100% synthetic templates in synthetic_v6.py; no external "
            "data, no historical corpus read or trained on "
            "(deprecated/do-not-train), eval set used only for "
            "prompt/output digest rejection"),
        "file_sha256": file_sha256,
    }
    if extra:
        manifest.update(extra)
    if eval_info is not None:
        manifest["eval_disjointness"] = eval_info
    return manifest


def _load_exclusion_digests(paths: Sequence[str]
                            ) -> Tuple[Set[str], Set[str], dict]:
    prompt_hashes: Set[str] = set()
    code_hashes: Set[str] = set()
    info = {}
    for path in paths:
        count = 0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("prompt_sha256"):
                    prompt_hashes.add(record["prompt_sha256"])
                if record.get("code_sha256"):
                    code_hashes.add(record["code_sha256"])
                count += 1
        info[Path(path).name] = count
    return prompt_hashes, code_hashes, info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère les données synthétiques UVI v7 v6 "
                    "(transfert longueur/composition ; "
                    "TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--eval-tasks", default="")
    parser.add_argument("--exclude-jsonl", action="append", default=[])
    parser.add_argument(
        "--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args(argv)

    eval_prompt_hashes: Set[str] = set()
    eval_output_hashes: Set[str] = set()
    eval_info = None
    if args.eval_tasks:
        eval_prompt_hashes, eval_output_hashes, eval_count = \
            load_eval_digests(args.eval_tasks)
        eval_info = {
            "eval_tasks_file": Path(args.eval_tasks).name,
            "eval_task_count": eval_count,
            "method": ("reject candidate (and its whole contrast "
                       "group) if prompt_sha256 in eval prompt hashes "
                       "or expected_output_sha256 in eval "
                       "expected-output hashes; public file used only "
                       "for digests"),
            "prompt_overlap": 0,
            "expected_output_overlap": 0,
        }
    exclude_prompt_hashes, exclude_code_hashes, exclude_info = \
        _load_exclusion_digests(args.exclude_jsonl)

    start = time.time()
    records, stats = generate_dataset(
        seed=args.seed, quotas=scaled_quotas(args.count),
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes,
        exclude_prompt_hashes=exclude_prompt_hashes,
        exclude_code_hashes=exclude_code_hashes)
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
    out_dir = Path(args.out_dir)
    jsonl_path = out_dir / "data" / "train_v7_v6.jsonl"
    file_sha256 = write_jsonl(records, jsonl_path)
    extra = dataset_size_stats(records, jsonl_path.stat().st_size)
    if exclude_info:
        extra["excluded_pools"] = {
            "files": exclude_info,
            "prompt_digests": len(exclude_prompt_hashes),
            "code_digests": len(exclude_code_hashes),
            "rejected_excluded_overlap":
                stats["rejected_excluded_overlap"],
            "statement": ("no accepted example shares a prompt or "
                          "code digest with the excluded pool(s)"),
        }
    manifest = build_manifest(stats, args.seed, file_sha256, eval_info,
                              extra=extra)
    manifest_path = out_dir / "data" / "train_v7_v6_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("generation_seconds=%.2f" % elapsed, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
