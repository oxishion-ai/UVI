"""Générateur de données synthétiques UVI v7, version 5 (Track B).

TRAINING-ONLY. Contexte : le run Micro v4 (PR #9, banc gelé
``6df1784``) parse 36/40 tâches d'évaluation, exécute 25/40, mais
``vm_faithful`` reste 0/40 et ``output_match`` 0/40. La forme est
acquise ; le goulot est la copie exacte / le conditionnement sur les
valeurs énoncées : le modèle invente des valeurs (``+ 57``, appels
8/49 au lieu de 14/9, score 39 au lieu de 41) au lieu de recopier
celles de la consigne. La v5 est un curriculum de **copie exacte**,
consignes françaises courtes et variées (priorité Axel), programmes
minimaux à trace exacte :

- ``minimal_pair_number`` (20 %) : paires minimales — même gabarit de
  consigne, **exactement un nombre** diffère entre les deux variantes
  (opérande, valeur vs seuil, borne de boucle, argument d'appel,
  valeur ajoutée, delta). Groupes contrastifs atomiques de 2.
- ``minimal_pair_name`` (15 %) : paires minimales — exactement un
  nom/chaîne/étiquette diffère (fonction, personne, mot, étiquette,
  variable, tableau, cible de modification). Groupes de 2.
- ``state_echo`` (17,5 %) : état donné dans la consigne (variables et
  valeurs), à recopier tel quel puis afficher exactement, ou ne
  modifier que la variable nommée, les autres intouchées.
- ``value_first_arithmetic`` (12,5 %) : opérandes énoncés en premier,
  calcul ensuite ; recopier les opérandes imposés, pas d'autres.
- ``def_call_exact`` (12,5 %) : nom de fonction imposé à recopier
  exactement en DEF et CALL, arguments d'appel donnés exacts.
- ``list_append_exact`` (11,25 %) : tableau donné, ``TAB.PUSH`` de la
  ou des valeurs exactes énoncées, affichage exact du résultat.
- ``loop_bounds_exact`` (11,25 %) : bornes courtes exactes
  début/fin/pas énoncées en premier, trace exacte.

12 000 exemples par défaut (graine 20261223), pensés pour un pool
curé d'environ 6 000 (v5 4 500 + rejeu v4 1 500, voir
``shion_data/v5_run.py``) vu en époques complètes. ``--exclude-jsonl``
rejette tout candidat dont l'empreinte de consigne ou de code figure
déjà dans un fichier donné (par exemple le JSONL v4), en plus de la
déduplication interne.

Provenance : 100 % synthétique, gabarits paramétrés de ce fichier,
aucune donnée externe, aucun corpus historique lu ou entraîné (le
corpus historique est deprecated/do-not-train), aucune sortie de
modèle. Licence : celle du dépôt (GPL-3.0). Bibliothèque standard
uniquement ; l'infrastructure v3/v4 est réutilisée par import
(``CandidateV4``, vérification par exécution tree-walker == VM ==
trace indépendante, ``group_aware_split``) sans modifier v3/v4.

Disjonction vis-à-vis de l'évaluation (PR #3) : familles
d'entraînement ``train-v5/<catégorie>/<sous-catégorie>``, disjointes
des familles d'évaluation ; le fichier public ne sert qu'à fournir
des empreintes de rejet (``load_eval_digests``, consigne ET trace),
jamais de gabarit ni de contenu. Une paire minimale est rejetée en
bloc si une variante est rejetée. Chaque exemple accepté est vérifié
par exécution.

Régénération depuis la racine du dépôt :

    python3 -m shion_data.synthetic_v5 \
        --eval-tasks ../UVI-eval-frozen-6df1784/eval_v7/tasks_public.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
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
from shion_data.synthetic_v4 import CandidateV4, prompt_length_stats
from shion_data.synthetic_v4 import group_aware_split as _v4_split

__all__ = [
    "GENERATOR_VERSION", "DEFAULT_SEED", "DEFAULT_COUNT", "QUOTAS",
    "CATEGORIES", "PAIR_CATEGORIES", "CandidateV5", "scaled_quotas",
    "generate_dataset", "group_aware_split", "build_manifest",
    "prompt_length_stats", "write_jsonl", "TRAIN_GENERATOR_FAMILIES",
    "EVAL_GENERATOR_FAMILIES_EXCLUDED", "load_eval_digests",
    "overlap_counts", "def_names", "call_names", "main",
]

GENERATOR_VERSION = "v5"
DEFAULT_SEED = 20261223
HEADER = "@UVI\n@SYNTAX INDENT\n"

QUOTAS = {
    "minimal_pair_number": 2400,
    "minimal_pair_name": 1800,
    "state_echo": 2100,
    "value_first_arithmetic": 1500,
    "def_call_exact": 1500,
    "list_append_exact": 1350,
    "loop_bounds_exact": 1350,
}
DEFAULT_COUNT = sum(QUOTAS.values())  # 12 000
CATEGORIES = tuple(QUOTAS)
# Catégories en paires minimales : groupes contrastifs de exactement 2,
# quotas toujours pairs (voir scaled_quotas).
PAIR_CATEGORIES = ("minimal_pair_number", "minimal_pair_name")

CATEGORY_RATIONALE = {
    "minimal_pair_number": "minimal pairs: identical prompt template, "
                           "exactly one number differs between the two "
                           "variants; copying the sibling's number "
                           "fails the trace",
    "minimal_pair_name": "minimal pairs: identical prompt template, "
                         "exactly one name/string/label differs; "
                         "regurgitating the sibling's name fails",
    "state_echo": "state given in the prompt must be echoed verbatim, "
                  "displayed exactly, or modified only in the one "
                  "named variable, witnesses untouched",
    "value_first_arithmetic": "operands stated first, operation "
                              "after; copy the imposed operands, "
                              "invent none",
    "def_call_exact": "imposed function name copied exactly in DEF "
                      "and every CALL, with the given call arguments",
    "list_append_exact": "given list, TAB.PUSH of the exact stated "
                         "value(s), exact display of the result",
    "loop_bounds_exact": "short loops with exact start/end/step "
                         "stated first; exact trace, no invented bound",
}

# Séparation par familles de générateurs : les familles v5 sont des
# gabarits/formulations nouveaux ; les familles d'évaluation PR #3 ne
# sont ni importées ni réutilisées (empreintes publiques uniquement).
TRAIN_GENERATOR_FAMILIES = tuple(
    "train-v5/%s" % category for category in QUOTAS)
assert not set(QUOTAS) & set(EVAL_GENERATOR_FAMILIES_EXCLUDED)

# ---------------------------------------------------------------------------
# Vocabulaire propre à ce lot (nouveau par rapport à v2/v3/v4).
# ---------------------------------------------------------------------------

_VARS = ["besace", "gourde", "lanterne", "boussole", "cadenas",
         "trousseau", "grelot", "sifflet", "banniere", "fanion",
         "ecusson", "medaille", "sablier", "cadran", "aiguille",
         "bobine", "pelote", "navette", "rouet", "metier",
         "enclume", "soufflet", "creuset", "lingot", "jeton",
         "pastille", "rondelle", "cheville", "tenon", "mortaise",
         "rabot", "varlope", "gouge", "burin", "maillet", "pince"]
_WORDS = ["aubépine", "bouton-dor", "capucine", "dahlia", "edelweiss",
          "freesia", "géranium", "hortensia", "iris", "jonquille",
          "kalmia", "lilas", "marguerite", "narcisse", "œillet",
          "pivoine", "renoncule", "souci", "tulipe", "verveine",
          "zinnia", "anémone", "begonia", "camélia", "delphinium",
          "érable", "frêne", "genévrier", "hêtre", "if", "jasmin",
          "laurier", "magnolia", "noyer", "olivier", "peuplier",
          "robinier", "sorbier", "tilleul", "orme", "viorne",
          "wisteria", "yucca", "zelkova", "abricotier", "cerisier",
          "figuier", "grenadier"]
_PEOPLE = ["Alban", "Bertille", "Casimir", "Delphine", "Éloi",
           "Faustine", "Gaspard", "Hortense", "Ignace", "Joséphine",
           "Kilian", "Léonie", "Melchior", "Noémie", "Octave",
           "Philomène", "Quentin", "Rosalie", "Siméon", "Théodore",
           "Ursule", "Valentin", "Wanda", "Xavier", "Yvonne",
           "Zacharie", "Adèle", "Balthazar", "Célestine", "Dorian",
           "Élise", "Florian", "Gaëlle", "Hippolyte", "Inès",
           "Jérôme"]
_FUNC_VERBS = ["Aiguiser", "Brosser", "Cimenter", "Degrossir",
               "Ebarber", "Forger", "Galvaniser", "Huiler", "Jeter",
               "Limer", "Marteler", "Nettoyer", "Oxider", "Polir",
               "Quadriller", "Rabotter", "Sertir", "Tourner",
               "Usiner", "Vernir", "Zigzaguer", "Assembler",
               "Boulonner", "Chanfreiner", "Desserrer", "Etamer"]
_FUNC_NOUNS = ["Ardoise", "Bielle", "Came", "Douille", "Etau",
               "Flasque", "Gond", "Herse", "Jante", "Loquet",
               "Manchon", "Noyau", "Onglet", "Palier", "Queue",
               "Ressort", "Semelle", "Tendeur", "Valve", "Bague"]
_ARRAYS = ["rondelles", "chevilles", "pastilles", "lingots",
           "grelots", "fanions", "medailles", "bobines", "pelotes",
           "sifflets", "ecussons", "cadrans", "jetons", "tenons",
           "burins", "gouges"]
_LABEL_PAIRS = [
    ("phare allumé", "phare éteint"),
    ("pont levé", "pont baissé"),
    ("voile tendue", "voile molle"),
    ("ancre levée", "ancre mouillée"),
    ("fournée prête", "fournée crue"),
    ("moulin tourne", "moulin arrêté"),
    ("cloche claire", "cloche sourde"),
    ("grange pleine", "grange vide"),
    ("serre chaude", "serre froide"),
    ("digue haute", "digue basse"),
    ("roue libre", "roue bloquée"),
    ("lampe claire", "lampe voilée"),
    ("porte battante", "porte close"),
    ("sac gonflé", "sac plat"),
    ("barque chargée", "barque légère"),
    ("four ardent", "four tiède"),
]
_INTROS = ["Voici :", "Voilà :", "Tiens :", "Exactement :",
           "Voici le programme :", "Code complet :",
           "Je m'en occupe :", "Voilà le code :",
           "Voici, tel quel :", "C'est parti :"]


def _prog(body: str) -> str:
    return HEADER + body.rstrip("\n") + "\n"


def _block(code: str) -> str:
    return "```uvi\n" + code.rstrip("\n") + "\n```"


def _fn_name(rng: random.Random) -> str:
    return rng.choice(_FUNC_VERBS) + rng.choice(_FUNC_NOUNS)


def _fn_names(rng: random.Random, count: int) -> List[str]:
    names: List[str] = []
    while len(names) < count:
        name = _fn_name(rng)
        if name not in names:
            names.append(name)
    return names


def _print_vars(names: Sequence[str]) -> str:
    inner = " ".join("%s={%s}" % (name, name) for name in names)
    return '! "%s"' % inner


@dataclass
class CandidateV5(CandidateV4):
    """Candidat v5 : ``CandidateV4`` + élément à copier exactement.

    ``copy_focus`` nomme l'élément dont la copie exacte est l'objet de
    l'exemple (le nombre/nom qui diffère dans une paire minimale, la
    cible d'un écho d'état, les bornes d'une boucle…)."""
    copy_focus: str = ""


def _cand(category: str, subcategory: str, prompt: str, code: str,
          expected: List[str], *, formulation: str, register: str,
          copy_focus: str = "",
          intro: Optional[str] = None,
          rng: Optional[random.Random] = None,
          **kwargs) -> CandidateV5:
    if intro is None:
        intro = rng.choice(_INTROS) if rng is not None else _INTROS[0]
    return CandidateV5(
        category=category, subcategory=subcategory,
        instruction=prompt, code=code,
        expected_output=[str(x) for x in expected],
        assistant=intro + "\n\n" + _block(code),
        formulation=formulation, register=register,
        copy_focus=copy_focus, **kwargs)


def _candidate_ok_v5(cand: CandidateV5) -> bool:
    """Contrôles v5 + vérification v3 (structure + exécution).

    La vérification v3 impose : parse sans UnknownNode, sortie
    tree-walker == VM == trace attendue indépendante, tout CALL vise
    un DEF du même programme, ``copied_values`` présents dans la
    consigne et le code/sortie, ``preserve_lines`` verbatim,
    ``untouched_names`` affectés une seule fois."""
    if cand.category == "def_call_exact":
        defs, calls = def_names(cand.code), call_names(cand.code)
        if not (defs and calls and set(calls) <= set(defs)):
            return False
    # Consignes courtes : c'est la définition du lot (les échos d'état
    # en bloc de code sont les plus longues).
    if len(cand.instruction) > 320:
        return False
    return _candidate_ok(cand)


# ---------------------------------------------------------------------------
# minimal_pair_number : même gabarit, exactement UN nombre diffère.
# Le gabarit (formulation, registre, intro) est figé dans la paire :
# seule la lecture de ce nombre distingue les variantes.
# ---------------------------------------------------------------------------

def _pair_number_operand(rng):
    var = rng.choice(_VARS)
    a = rng.randint(11, 480)
    op = rng.choice(["+", "-", "*"])
    b1, b2 = rng.sample(range(3, 240), 2)
    template, register = rng.choice([
        ("`{var}` = {a} {op} {b}. Affiche `{var}=<résultat>`.",
         "terse"),
        ("{var} vaut {a} {op} {b}, affiche « {var}=<valeur> »",
         "fragment"),
        ("Combien font {a} {op} {b} ? Range dans `{var}`, "
         "affiche `{var}=<…>`.", "question"),
        ("Calcule {a} {op} {b} dans `{var}` et affiche-le.",
         "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for b in (b1, b2):
        result = {"+": a + b, "-": a - b, "*": a * b}[op]
        code = _prog(f"{var} = {a} {op} {b}\n! \"{var}={{{var}}}\"")
        group.append(_cand(
            "minimal_pair_number", "pair_operand",
            template.format(var=var, a=a, op=op, b=b), code,
            [f"{var}={result}"], formulation="minimal_pair",
            register=register, copy_focus="operand_b", intro=intro,
            skeleton="pair_binary_operand",
            variant_params={"var": var, "a": a, "op": op, "b": b},
            copied_values=[var, str(a), str(b)]))
    return group


def _pair_number_threshold(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(80, 420)
    oui, non = rng.choice(_LABEL_PAIRS)
    values = [seuil - rng.randint(1, 70), seuil + rng.randint(0, 70)]
    if rng.random() < 0.5:
        values.reverse()
    template, register = rng.choice([
        ("{var}={value}, seuil {seuil} : « {oui} : <{var}> » si ≥, "
         "sinon « {non} : <{var}> ».", "fragment"),
        ("`{var}` vaut {value}. Au moins {seuil} ? « {oui} : "
         "<{var}> », sinon « {non} : <{var}> ».", "question"),
        ("Test : {var}={value} contre {seuil}, affiche la bonne "
         "ligne « {oui} : <{var}> » / « {non} : <{var}> ».",
         "terse"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for value in values:
        code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                     f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                     f"    ! \"{non} : {{{var}}}\"")
        verdict = oui if value >= seuil else non
        group.append(_cand(
            "minimal_pair_number", "pair_threshold_value",
            template.format(var=var, value=value, seuil=seuil,
                            oui=oui, non=non),
            code, [f"{verdict} : {value}"],
            formulation="minimal_pair", register=register,
            copy_focus="threshold_value", intro=intro,
            skeleton="pair_threshold_value",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _pair_number_loop_end(rng):
    start = rng.randint(0, 60)
    step = rng.randint(2, 9)
    counts = rng.sample(range(3, 9), 2)
    template, register = rng.choice([
        ("De {start} à {end} inclus, pas {step} : affiche chaque "
         "nombre, un par ligne.", "terse"),
        ("Boucle : pars de {start}, +{step} à chaque tour, "
         "jusqu'à {end} inclus, affiche chaque valeur.",
         "fragment"),
        ("Tu affiches {start}, puis +{step}, jusqu'à {end} "
         "inclus ?", "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for count in counts:
        end = start + step * (count - 1)
        code = _prog(f"i = {start}\n%% i <= {end} ->\n"
                     f"    ! \"{{i}}\"\n    i = i + {step}")
        trace = [str(start + step * k) for k in range(count)]
        group.append(_cand(
            "minimal_pair_number", "pair_loop_end",
            template.format(start=start, end=end, step=step),
            code, trace, formulation="minimal_pair",
            register=register, copy_focus="loop_end", intro=intro,
            skeleton="pair_loop_end_bound",
            variant_params={"start": start, "step": step,
                            "end": end},
            copied_values=[str(start), str(end), str(step)]))
    return group


def _pair_number_call_arg(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 15), rng.randint(1, 80)
    args = rng.sample(range(2, 90), 2)
    template, register = rng.choice([
        ("DEF {fn}(n) = n*{k}+{c}. Affiche « {fn}({arg})=<r> ».",
         "fragment"),
        ("Fonction {fn} : n*{k}+{c}. {fn}({arg}) = ? Affiche "
         "« {fn}({arg})=<…> ».", "question"),
        ("`{fn}` renvoie n * {k} + {c} ; appelle-la avec {arg}, "
         "affiche « {fn}({arg})=<r> ».", "terse"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for arg in args:
        code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
                     f"CALL {fn}({arg}) -> r\n"
                     f"! \"{fn}({arg})={{r}}\"")
        group.append(_cand(
            "minimal_pair_number", "pair_call_arg",
            template.format(fn=fn, k=k, c=c, arg=arg), code,
            [f"{fn}({arg})={arg * k + c}"],
            formulation="minimal_pair", register=register,
            copy_focus="call_arg", intro=intro,
            skeleton="pair_call_argument",
            variant_params={"function": fn, "k": k, "c": c,
                            "arg": arg},
            copied_values=[fn, str(k), str(c), str(arg)]))
    return group


def _pair_number_append_value(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 300), 3)
    ajouts = rng.sample(range(2, 300), 2)
    template, register = rng.choice([
        ("Tableau {nom} = {vals}. Ajoute {ajout} à la fin "
         "(`TAB.PUSH`), affiche « taille=<n> dernier=<…> ».",
         "terse"),
        ("{nom} contient {vals} ; pousse {ajout} dedans, puis "
         "affiche sa taille et son dernier élément.", "informal"),
        ("`TAB {nom} = {vals}` puis `TAB.PUSH {nom} -> {ajout}` : "
         "affiche « taille=<n> dernier=<…> ».", "fragment"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for ajout in ajouts:
        code = _prog(
            f"TAB {nom} = {', '.join(map(str, vals))}\n"
            f"TAB.PUSH {nom} -> {ajout}\n"
            f"TAB.LEN {nom} -> n\n"
            f"TAB.GET {nom} -> {len(vals)} -> dernier\n"
            f"! \"taille={{n}} dernier={{dernier}}\"")
        group.append(_cand(
            "minimal_pair_number", "pair_append_value",
            template.format(nom=nom,
                            vals=", ".join(map(str, vals)),
                            ajout=ajout),
            code, [f"taille={len(vals) + 1} dernier={ajout}"],
            formulation="minimal_pair", register=register,
            copy_focus="append_value", intro=intro,
            skeleton="pair_append_value",
            variant_params={"array": nom, "values": vals,
                            "append": ajout},
            copied_values=[nom, str(ajout)]
            + [str(v) for v in vals]))
    return group


def _pair_number_delta(rng):
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 340) for _ in names]
    target_idx = rng.randrange(3)
    target = names[target_idx]
    deltas = rng.sample(range(2, 90), 2)
    initial = [f"{name} = {value}"
               for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    fmt = " ".join("%s=<%s>" % (n, n) for n in names)
    template, register = rng.choice([
        ("État : {etat}. Ajoute {delta} à `{target}` seulement, "
         "puis affiche « {fmt} ».", "terse"),
        ("{etat}. +{delta} sur `{target}`, rien d'autre ne "
         "bouge. Affiche « {fmt} ».", "fragment"),
        ("Pars de {etat} ; augmente `{target}` de {delta}, "
         "affiche « {fmt} ».", "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for delta in deltas:
        final = list(values)
        final[target_idx] += delta
        code = _prog("\n".join(
            initial + [f"{target} = {target} + {delta}",
                       _print_vars(names)]))
        original = _prog("\n".join(initial + [_print_vars(names)]))
        group.append(_cand(
            "minimal_pair_number", "pair_state_delta",
            template.format(etat=etat, delta=delta, target=target,
                            fmt=fmt),
            code,
            [" ".join("%s=%d" % pair
                      for pair in zip(names, final))],
            formulation="minimal_pair", register=register,
            copy_focus="state_delta", intro=intro,
            skeleton="pair_state_delta",
            variant_params={"names": names, "initial": values,
                            "target": target, "delta": delta},
            copied_values=names + [str(v) for v in values]
            + [str(delta)],
            untouched_names=[n for n in names if n != target],
            preserve_lines=initial, original_code=original))
    return group


# ---------------------------------------------------------------------------
# minimal_pair_name : même gabarit, exactement UN nom/chaîne/étiquette
# diffère entre les deux variantes.
# ---------------------------------------------------------------------------

def _pair_name_function(rng):
    fns = _fn_names(rng, 2)
    k, c, arg = rng.randint(2, 15), rng.randint(1, 80), \
        rng.randint(2, 90)
    template, register = rng.choice([
        ("DEF {fn}(n) = n*{k}+{c}. Affiche « {fn}({arg})=<r> ».",
         "fragment"),
        ("Fonction imposée `{fn}` : n*{k}+{c}, appelle-la avec "
         "{arg}, affiche « {fn}({arg})=<r> ».", "terse"),
        ("Tu définis {fn}(n)=n*{k}+{c} et tu affiches "
         "{fn}({arg}) ?", "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for fn in fns:
        code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
                     f"CALL {fn}({arg}) -> r\n"
                     f"! \"{fn}({arg})={{r}}\"")
        group.append(_cand(
            "minimal_pair_name", "pair_function_name",
            template.format(fn=fn, k=k, c=c, arg=arg), code,
            [f"{fn}({arg})={arg * k + c}"],
            formulation="minimal_pair", register=register,
            copy_focus="function_name", intro=intro,
            skeleton="pair_function_name",
            variant_params={"function": fn, "k": k, "c": c,
                            "arg": arg},
            copied_values=[fn, str(k), str(c), str(arg)]))
    return group


def _pair_name_person(rng):
    people = rng.sample(_PEOPLE, 2)
    word = rng.choice(_WORDS)
    k = rng.randint(2, 4)
    template, register = rng.choice([
        ("{person} a choisi « {word} ». Affiche « {person} : "
         "<MAJ> (<longueur>) début=<{k} premières lettres> ».",
         "terse"),
        ("Mot « {word} » pour {person} : majuscules, longueur, "
         "{k} premières lettres — « {person} : <MAJ> "
         "(<longueur>) début=<…> ».", "fragment"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for person in people:
        code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                     f"STR.LEN mot -> taille\n"
                     f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                     f"! \"{person} : {{maj}} ({{taille}}) "
                     f"début={{debut}}\"")
        group.append(_cand(
            "minimal_pair_name", "pair_person_name",
            template.format(person=person, word=word, k=k), code,
            [f"{person} : {word.upper()} ({len(word)}) "
             f"début={word[:k]}"],
            formulation="minimal_pair", register=register,
            copy_focus="person_name", intro=intro,
            skeleton="pair_person_word",
            variant_params={"person": person, "word": word,
                            "slice": k},
            copied_values=[person, word, str(k)]))
    return group


def _pair_name_word(rng):
    person = rng.choice(_PEOPLE)
    words = rng.sample(_WORDS, 2)
    k = rng.randint(2, 4)
    template, register = rng.choice([
        ("{person} a choisi « {word} ». Affiche « {person} : "
         "<MAJ> (<longueur>) début=<{k} premières lettres> ».",
         "terse"),
        ("« {word} », c'est le mot de {person} : affiche "
         "« {person} : <MAJ> (<longueur>) début=<{k} lettres> ».",
         "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for word in words:
        code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                     f"STR.LEN mot -> taille\n"
                     f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                     f"! \"{person} : {{maj}} ({{taille}}) "
                     f"début={{debut}}\"")
        group.append(_cand(
            "minimal_pair_name", "pair_word_string",
            template.format(person=person, word=word, k=k), code,
            [f"{person} : {word.upper()} ({len(word)}) "
             f"début={word[:k]}"],
            formulation="minimal_pair", register=register,
            copy_focus="word_string", intro=intro,
            skeleton="pair_word_person",
            variant_params={"person": person, "word": word,
                            "slice": k},
            copied_values=[person, word, str(k)]))
    return group


def _pair_name_label(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(40, 420)
    value = seuil + rng.randint(0, 80)  # branche « oui » toujours
    pair_a, pair_b = rng.sample(_LABEL_PAIRS, 2)
    non = pair_a[1]
    template, register = rng.choice([
        ("{var}={value} ; ≥ {seuil} → « {oui} (<{var}>) », "
         "sinon « {non} (<{var}>) ». Affiche la bonne ligne.",
         "terse"),
        ("`{var}` vaut {value}, seuil {seuil} : « {oui} "
         "(<{var}>) » si atteint, sinon « {non} (<{var}>) ».",
         "fragment"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for oui in (pair_a[0], pair_b[0]):
        code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                     f"    ! \"{oui} ({{{var}}})\"\n|| ->\n"
                     f"    ! \"{non} ({{{var}}})\"")
        group.append(_cand(
            "minimal_pair_name", "pair_label_string",
            template.format(var=var, value=value, seuil=seuil,
                            oui=oui, non=non),
            code, [f"{oui} ({value})"],
            formulation="minimal_pair", register=register,
            copy_focus="label_string", intro=intro,
            skeleton="pair_threshold_label",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _pair_name_var(rng):
    var_a, var_b = rng.sample(_VARS, 2)
    a, b = rng.randint(11, 380), rng.randint(3, 190)
    op = rng.choice(["+", "-", "*"])
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    template, register = rng.choice([
        ("`{var}` = {a} {op} {b}. Affiche `{var}=<résultat>`.",
         "terse"),
        ("Range {a} {op} {b} dans `{var}`, affiche "
         "« {var}=<valeur> ».", "fragment"),
        ("{a} {op} {b} dans `{var}`, puis affiche-le en "
         "« {var}=<…> » ?", "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for var in (var_a, var_b):
        code = _prog(f"{var} = {a} {op} {b}\n"
                     f"! \"{var}={{{var}}}\"")
        group.append(_cand(
            "minimal_pair_name", "pair_var_name",
            template.format(var=var, a=a, op=op, b=b), code,
            [f"{var}={result}"], formulation="minimal_pair",
            register=register, copy_focus="var_name", intro=intro,
            skeleton="pair_var_name",
            variant_params={"var": var, "a": a, "op": op, "b": b},
            copied_values=[var, str(a), str(b)]))
    return group


def _pair_name_array(rng):
    nom_a, nom_b = rng.sample(_ARRAYS, 2)
    vals = rng.sample(range(2, 400), rng.randint(4, 5))
    template, register = rng.choice([
        ("Tableau {nom} = {vals}. Affiche « {nom} : premier=<…> "
         "dernier=<…> ».", "terse"),
        ("{nom} contient {vals} : affiche son premier et son "
         "dernier élément, « {nom} : premier=<…> dernier=<…> ».",
         "informal"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for nom in (nom_a, nom_b):
        code = _prog(
            f"TAB {nom} = {', '.join(map(str, vals))}\n"
            f"TAB.GET {nom} -> 0 -> premier\n"
            f"TAB.GET {nom} -> {len(vals) - 1} -> dernier\n"
            f"! \"{nom} : premier={{premier}} "
            f"dernier={{dernier}}\"")
        group.append(_cand(
            "minimal_pair_name", "pair_array_name",
            template.format(nom=nom,
                            vals=", ".join(map(str, vals))),
            code, [f"{nom} : premier={vals[0]} "
                   f"dernier={vals[-1]}"],
            formulation="minimal_pair", register=register,
            copy_focus="array_name", intro=intro,
            skeleton="pair_array_name",
            variant_params={"array": nom, "values": vals},
            copied_values=[nom] + [str(v) for v in vals]))
    return group


def _pair_name_target(rng):
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 340) for _ in names]
    delta = rng.randint(2, 90)
    targets = rng.sample(names, 2)
    initial = [f"{name} = {value}"
               for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    fmt = " ".join("%s=<%s>" % (n, n) for n in names)
    template, register = rng.choice([
        ("État : {etat}. Ajoute {delta} à `{target}` seulement, "
         "puis affiche « {fmt} ».", "terse"),
        ("{etat}. +{delta} sur `{target}`, les autres ne "
         "bougent pas. Affiche « {fmt} ».", "fragment"),
    ])
    intro = rng.choice(_INTROS)
    group = []
    for target in targets:
        final = list(values)
        final[names.index(target)] += delta
        code = _prog("\n".join(
            initial + [f"{target} = {target} + {delta}",
                       _print_vars(names)]))
        original = _prog("\n".join(initial + [_print_vars(names)]))
        group.append(_cand(
            "minimal_pair_name", "pair_target_name",
            template.format(etat=etat, delta=delta, target=target,
                            fmt=fmt),
            code,
            [" ".join("%s=%d" % pair
                      for pair in zip(names, final))],
            formulation="minimal_pair", register=register,
            copy_focus="target_name", intro=intro,
            skeleton="pair_update_target",
            variant_params={"names": names, "initial": values,
                            "target": target, "delta": delta},
            copied_values=names + [str(v) for v in values]
            + [str(delta)],
            untouched_names=[n for n in names if n != target],
            preserve_lines=initial, original_code=original))
    return group


# ---------------------------------------------------------------------------
# state_echo : état donné, recopié tel quel ; affichage exact, ou une
# seule variable nommée modifiée, témoins intouchés.
# ---------------------------------------------------------------------------

def _state_names_values(rng):
    names = rng.sample(_VARS, 3)
    values = [rng.randint(2, 480) for _ in names]
    return names, values


def _echo_exact(rng):
    names, values = _state_names_values(rng)
    person = rng.choice(_PEOPLE)
    initial = [f"{names[0]} = {values[0]}",
               f"{names[1]} = {values[1]}",
               f"nom = \"{person}\""]
    order = [names[0], names[1], "nom"]
    fmt = " ".join("%s=<%s>" % (n, n) for n in order)
    etat = ", ".join([f"{names[0]}={values[0]}",
                      f"{names[1]}={values[1]}",
                      f"nom=\"{person}\""])
    prompt, register = rng.choice([
        (f"État à recopier tel quel : {etat}. Affiche "
         f"exactement « {fmt} », rien d'autre.", "terse"),
        (f"Voici l'état, sans rien changer :\n"
         + _block(_prog("\n".join(initial)))
         + f"\nAffiche exactement « {fmt} ».", "neutral"),
        (f"{etat}. Tu recopies cet état et tu affiches "
         f"« {fmt} » ?", "informal"),
        (f"Départ imposé : {etat}. Programme complet qui affiche "
         f"« {fmt} ».", "fragment"),
    ])
    code = _prog("\n".join(initial + [_print_vars(order)]))
    expected = ["%s=%d %s=%d nom=%s" % (names[0], values[0],
                                        names[1], values[1], person)]
    return [_cand(
        "state_echo", "echo_exact_display", prompt, code, expected,
        formulation="state_echo", register=register,
        copy_focus="state_verbatim", rng=rng,
        skeleton="echo_state_exact",
        variant_params={"names": names[:2], "values": values[:2],
                        "person": person},
        copied_values=names[:2] + ["nom", person]
        + [str(v) for v in values[:2]],
        untouched_names=order, preserve_lines=initial)]


def _echo_modify_one(rng):
    names, values = _state_names_values(rng)
    target_idx = rng.randrange(3)
    target = names[target_idx]
    delta = rng.randint(2, 120)
    signe, mot = rng.choice([("+", "Ajoute"), ("-", "Retire")])
    initial = [f"{name} = {value}"
               for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    fmt = " ".join("%s=<%s>" % (n, n) for n in names)
    final = list(values)
    final[target_idx] += delta if signe == "+" else -delta
    prompt, register = rng.choice([
        (f"État : {etat}. {mot} {delta} à `{target}` "
         f"uniquement, puis affiche « {fmt} ».", "terse"),
        (f"{etat}. {signe}{delta} sur `{target}` seulement, "
         f"les autres intouchés. Affiche « {fmt} ».", "fragment"),
        (f"Pars de {etat} ; {mot.lower()} {delta} à `{target}`, "
         f"rien d'autre, affiche « {fmt} ».", "informal"),
        (f"Départ, tel quel :\n" + _block(_prog("\n".join(initial)))
         + f"\n{mot} {delta} à `{target}` uniquement, affiche "
           f"« {fmt} ».", "neutral"),
    ])
    code = _prog("\n".join(
        initial + [f"{target} = {target} {signe} {delta}",
                   _print_vars(names)]))
    original = _prog("\n".join(initial + [_print_vars(names)]))
    return [_cand(
        "state_echo", "echo_modify_named_only", prompt, code,
        [" ".join("%s=%d" % pair for pair in zip(names, final))],
        formulation="state_echo", register=register,
        copy_focus="modify_named_only", rng=rng,
        skeleton="echo_modify_one",
        variant_params={"names": names, "initial": values,
                        "target": target, "delta": delta,
                        "sign": signe},
        copied_values=names + [str(v) for v in values]
        + [str(delta)],
        untouched_names=[n for n in names if n != target],
        preserve_lines=initial, original_code=original)]


def _echo_modify_string(rng):
    names, values = _state_names_values(rng)
    word_a, word_b = rng.sample(_WORDS, 2)
    initial = [f"{names[0]} = {values[0]}",
               f"mot = \"{word_a}\"",
               f"{names[1]} = {values[1]}"]
    order = [names[0], "mot", names[1]]
    fmt = " ".join("%s=<%s>" % (n, n) for n in order)
    etat = (f"{names[0]}={values[0]}, mot=\"{word_a}\", "
            f"{names[1]}={values[1]}")
    prompt, register = rng.choice([
        (f"État : {etat}. Remplace `mot` par « {word_b} », "
         f"rien d'autre ne change, affiche « {fmt} ».", "terse"),
        (f"{etat}. Nouveau mot : « {word_b} » (seul `mot` "
         f"change). Affiche « {fmt} ».", "fragment"),
        (f"Pars de {etat} ; mets `mot` à « {word_b} », affiche "
         f"« {fmt} ».", "informal"),
    ])
    code = _prog("\n".join(
        initial + [f"mot = \"{word_b}\"", _print_vars(order)]))
    original = _prog("\n".join(initial + [_print_vars(order)]))
    expected = ["%s=%d mot=%s %s=%d" % (names[0], values[0], word_b,
                                        names[1], values[1])]
    return [_cand(
        "state_echo", "echo_modify_string_only", prompt, code,
        expected, formulation="state_echo", register=register,
        copy_focus="modify_string_only", rng=rng,
        skeleton="echo_modify_string",
        variant_params={"names": names[:2], "values": values[:2],
                        "word_before": word_a, "word_after": word_b},
        copied_values=names[:2] + ["mot", word_a, word_b]
        + [str(v) for v in values[:2]],
        untouched_names=[names[0], names[1]],
        preserve_lines=initial, original_code=original)]


def _echo_reorder(rng):
    names, values = _state_names_values(rng)
    initial = [f"{name} = {value}"
               for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    order = list(reversed(names))
    fmt = " ".join("%s=<%s>" % (n, n) for n in order)
    prompt, register = rng.choice([
        (f"État : {etat}. Affiche dans cet ordre exact : "
         f"« {fmt} ».", "terse"),
        (f"{etat}. Ordre d'affichage imposé : {order[0]}, "
         f"{order[1]}, {order[2]} — « {fmt} ».", "fragment"),
        (f"Recopie {etat} et affiche « {fmt} », dans cet ordre.",
         "informal"),
    ])
    code = _prog("\n".join(initial + [_print_vars(order)]))
    final = dict(zip(names, values))
    expected = [" ".join("%s=%d" % (n, final[n]) for n in order)]
    return [_cand(
        "state_echo", "echo_display_order", prompt, code, expected,
        formulation="state_echo", register=register,
        copy_focus="display_order", rng=rng,
        skeleton="echo_reordered_display",
        variant_params={"names": names, "initial": values,
                        "order": order},
        copied_values=names + [str(v) for v in values],
        untouched_names=names, preserve_lines=initial)]


def _echo_two_lines(rng):
    names, values = _state_names_values(rng)
    target_idx = rng.randrange(3)
    target = names[target_idx]
    delta = rng.randint(2, 120)
    initial = [f"{name} = {value}"
               for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    fmt = " ".join("%s=<%s>" % (n, n) for n in names)
    final = list(values)
    final[target_idx] += delta
    prompt, register = rng.choice([
        (f"État : {etat}. Affiche « {fmt} », puis ajoute "
         f"{delta} à `{target}` et réaffiche « {fmt} ».",
         "terse"),
        (f"{etat}. Deux lignes « {fmt} » : avant, puis après "
         f"+{delta} sur `{target}` seulement.", "fragment"),
    ])
    code = _prog("\n".join(
        initial + [_print_vars(names),
                   f"{target} = {target} + {delta}",
                   _print_vars(names)]))
    original = _prog("\n".join(initial + [_print_vars(names)]))
    expected = [" ".join("%s=%d" % pair
                         for pair in zip(names, values)),
                " ".join("%s=%d" % pair
                         for pair in zip(names, final))]
    return [_cand(
        "state_echo", "echo_before_after", prompt, code, expected,
        formulation="state_echo", register=register,
        copy_focus="before_after_named", rng=rng,
        skeleton="echo_before_after",
        variant_params={"names": names, "initial": values,
                        "target": target, "delta": delta},
        copied_values=names + [str(v) for v in values]
        + [str(delta)],
        untouched_names=[n for n in names if n != target],
        preserve_lines=initial, original_code=original)]


# ---------------------------------------------------------------------------
# value_first_arithmetic : opérandes énoncés en premier, calcul ensuite.
# ---------------------------------------------------------------------------

def _vf_binary(rng):
    var = rng.choice(_VARS)
    a, b = rng.randint(11, 620), rng.randint(3, 320)
    op = rng.choice(["+", "-", "*"])
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    prompt, register = rng.choice([
        (f"{a} {op} {b} → `{var}`, affiche « {var}=<résultat> ».",
         "fragment"),
        (f"Valeurs imposées : {a} et {b}. `{var}` = {a} {op} "
         f"{b}, affiche `{var}=<…>`.", "terse"),
        (f"Tu prends {a} {op} {b}, tu ranges dans `{var}` et "
         f"tu affiches « {var}=<…> » ?", "informal"),
        (f"Opérandes : {a}, {b} ; opération {op} ; variable "
         f"`{var}` ; affiche « {var}=<résultat> ».", "spec_list"),
    ])
    code = _prog(f"{var} = {a} {op} {b}\n! \"{var}={{{var}}}\"")
    return [_cand(
        "value_first_arithmetic", "value_first_binary", prompt,
        code, [f"{var}={result}"], formulation="value_first",
        register=register, copy_focus="operands", rng=rng,
        skeleton="vf_binary_op",
        variant_params={"var": var, "a": a, "op": op, "b": b},
        copied_values=[var, str(a), str(b)])]


def _vf_two_step(rng):
    var = rng.choice(_VARS)
    a, b, c = (rng.randint(11, 420), rng.randint(3, 190),
               rng.randint(2, 160))
    op1, op2 = rng.choice([("+", "*"), ("*", "+"), ("-", "+"),
                           ("+", "-")])
    step1 = {"+": a + b, "-": a - b, "*": a * b}[op1]
    result = {"+": step1 + c, "-": step1 - c, "*": step1 * c}[op2]
    prompt, register = rng.choice([
        (f"Valeurs : {a}, {b}, {c}. `{var}` = {a} {op1} {b}, "
         f"puis `{var}` {op2} {c}. Affiche « {var}=<résultat> ».",
         "terse"),
        (f"{a} {op1} {b} dans `{var}`, ensuite {op2} {c} : "
         f"affiche « {var}=<…> ».", "fragment"),
        (f"Tu pars de {a} {op1} {b} dans `{var}`, tu appliques "
         f"{op2} {c}, tu affiches « {var}=<…> » ?", "informal"),
    ])
    code = _prog(f"{var} = {a} {op1} {b}\n"
                 f"{var} = {var} {op2} {c}\n"
                 f"! \"{var}={{{var}}}\"")
    return [_cand(
        "value_first_arithmetic", "value_first_two_step", prompt,
        code, [f"{var}={result}"], formulation="value_first",
        register=register, copy_focus="operands_two_step", rng=rng,
        skeleton="vf_two_step",
        variant_params={"var": var, "a": a, "b": b, "c": c,
                        "op1": op1, "op2": op2},
        copied_values=[var, str(a), str(b), str(c)])]


def _vf_compare(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(130, 520)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 110)
    oui, non = rng.choice(_LABEL_PAIRS)
    prompt, register = rng.choice([
        (f"Valeurs : {var}={value}, seuil {seuil}. « {oui} : "
         f"<{var}> » si ≥, sinon « {non} : <{var}> ».",
         "fragment"),
        (f"{value} contre {seuil} dans `{var}` : affiche "
         f"« {oui} : <{var}> » ou « {non} : <{var}> ».",
         "terse"),
        (f"`{var}` vaut {value} ; au moins {seuil} ? "
         f"« {oui} : <{var}> », sinon « {non} : <{var}> ».",
         "question"),
    ])
    code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                 f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                 f"    ! \"{non} : {{{var}}}\"")
    verdict = oui if value >= seuil else non
    return [_cand(
        "value_first_arithmetic", "value_first_threshold", prompt,
        code, [f"{verdict} : {value}"], formulation="value_first",
        register=register, copy_focus="value_and_threshold",
        rng=rng, skeleton="vf_threshold",
        variant_params={"var": var, "value": value,
                        "threshold": seuil, "label_oui": oui,
                        "label_non": non},
        copied_values=[var, str(value), str(seuil), oui, non])]


def _vf_square_plus(rng):
    var = rng.choice(_VARS)
    a, k = rng.randint(3, 60), rng.randint(2, 240)
    prompt, register = rng.choice([
        (f"Valeurs : {a} et {k}. `{var}` = {a}*{a}+{k}, "
         f"affiche « {var}=<résultat> ».", "terse"),
        (f"{a} au carré, plus {k}, dans `{var}` : affiche "
         f"« {var}=<…> ».", "fragment"),
        (f"Tu calcules {a}*{a}+{k} dans `{var}` et tu affiches "
         f"« {var}=<…> » ?", "informal"),
    ])
    code = _prog(f"{var} = {a} * {a} + {k}\n! \"{var}={{{var}}}\"")
    return [_cand(
        "value_first_arithmetic", "value_first_square_plus",
        prompt, code, [f"{var}={a * a + k}"],
        formulation="value_first", register=register,
        copy_focus="square_operands", rng=rng,
        skeleton="vf_square_plus",
        variant_params={"var": var, "a": a, "k": k},
        copied_values=[var, str(a), str(k)])]


def _vf_sum_three(rng):
    var = rng.choice(_VARS)
    a, b, c = (rng.randint(11, 520), rng.randint(7, 420),
               rng.randint(3, 320))
    prompt, register = rng.choice([
        (f"Valeurs imposées : {a}, {b}, {c}. `{var}` = somme "
         f"des trois, affiche « {var}=<somme> ».", "terse"),
        (f"{a} + {b} + {c} → `{var}`, affiche « {var}=<…> ».",
         "fragment"),
        (f"Additionne {a}, {b} et {c} dans `{var}`, affiche "
         f"« {var}=<somme> ».", "informal"),
    ])
    code = _prog(f"{var} = {a} + {b} + {c}\n! \"{var}={{{var}}}\"")
    return [_cand(
        "value_first_arithmetic", "value_first_sum_three", prompt,
        code, [f"{var}={a + b + c}"], formulation="value_first",
        register=register, copy_focus="three_operands", rng=rng,
        skeleton="vf_sum_three",
        variant_params={"var": var, "a": a, "b": b, "c": c},
        copied_values=[var, str(a), str(b), str(c)])]


# ---------------------------------------------------------------------------
# def_call_exact : nom imposé recopié exactement, arguments donnés.
# ---------------------------------------------------------------------------

def _def_two_calls(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 15), rng.randint(1, 90)
    args = rng.sample(range(2, 99), 2)
    prompt, register = rng.choice([
        (f"DEF {fn}(n) = n*{k}+{c}. Appels imposés : {args[0]} "
         f"puis {args[1]}, « {fn}(<x>)=<r> » par appel.",
         "fragment"),
        (f"Fonction `{fn}` (n*{k}+{c}) ; appelle-la avec "
         f"{args[0]}, puis {args[1]}, une ligne par appel.",
         "terse"),
        (f"Tu définis {fn}(n)=n*{k}+{c}, tu l'appelles avec "
         f"{args[0]} puis {args[1]} ?", "informal"),
    ])
    lines = [f"DEF {fn}(n) ->", f"    _retour = n * {k} + {c}"]
    expected = []
    for idx, arg in enumerate(args, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f"! \"{fn}({arg})={{r{idx}}}\"")
        expected.append(f"{fn}({arg})={arg * k + c}")
    return [_cand(
        "def_call_exact", "def_two_calls_exact", prompt,
        _prog("\n".join(lines)), expected,
        formulation="def_call_exact", register=register,
        copy_focus="function_name_and_args", rng=rng,
        skeleton="def_two_calls",
        variant_params={"function": fn, "k": k, "c": c,
                        "args": args},
        copied_values=[fn, str(k), str(c)]
        + [str(a) for a in args])]


def _def_label_call(rng):
    fn = _fn_name(rng)
    k, c, arg = rng.randint(2, 15), rng.randint(1, 90), \
        rng.randint(2, 99)
    label = rng.choice(_LABEL_PAIRS)[0]
    prompt, register = rng.choice([
        (f"DEF {fn}(n) = n*{k}+{c}. Appelle avec {arg}, "
         f"affiche « {label} : <r> ».", "fragment"),
        (f"`{fn}` renvoie n*{k}+{c} ; {fn}({arg}), affiché "
         f"« {label} : <résultat> ».", "terse"),
    ])
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
                 f"CALL {fn}({arg}) -> r\n"
                 f"! \"{label} : {{r}}\"")
    return [_cand(
        "def_call_exact", "def_label_call_exact", prompt, code,
        [f"{label} : {arg * k + c}"],
        formulation="def_call_exact", register=register,
        copy_focus="function_name_arg_label", rng=rng,
        skeleton="def_label_call",
        variant_params={"function": fn, "k": k, "c": c,
                        "arg": arg, "label": label},
        copied_values=[fn, str(k), str(c), str(arg), label])]


def _def_two_args(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 13), rng.randint(1, 70)
    x, y = rng.sample(range(3, 90), 2)
    prompt, register = rng.choice([
        (f"DEF {fn}(a, b) = a*{k}-b+{c}. Appels : ({x}, {y}) "
         f"puis ({y}, {x}), « {fn}(<a>, <b>)=<r> » par appel.",
         "fragment"),
        (f"`{fn}` prend a puis b, renvoie a*{k}-b+{c}. "
         f"{fn}({x}, {y}) puis {fn}({y}, {x}), une ligne "
         f"par appel.", "terse"),
    ])
    code = _prog(f"DEF {fn}(a, b) ->\n"
                 f"    _retour = a * {k} - b + {c}\n"
                 f"CALL {fn}({x}, {y}) -> premier\n"
                 f"CALL {fn}({y}, {x}) -> second\n"
                 f"! \"{fn}({x}, {y})={{premier}}\"\n"
                 f"! \"{fn}({y}, {x})={{second}}\"")
    return [_cand(
        "def_call_exact", "def_two_args_order", prompt, code,
        [f"{fn}({x}, {y})={x * k - y + c}",
         f"{fn}({y}, {x})={y * k - x + c}"],
        formulation="def_call_exact", register=register,
        copy_focus="function_name_and_arg_order", rng=rng,
        skeleton="def_two_args",
        variant_params={"function": fn, "k": k, "c": c,
                        "x": x, "y": y},
        copied_values=[fn, str(k), str(c), str(x), str(y)])]


def _def_string_calls(rng):
    fn = _fn_name(rng)
    words = rng.sample(_WORDS, 2)
    mode = rng.choice(["upper", "length"])
    if mode == "upper":
        lines = [f"DEF {fn}(mot) ->", "    STR.UPPER mot -> maj",
                 "    _retour = maj"]
        desc = "mot en majuscules"
        results = [w.upper() for w in words]
        copied = [fn] + words
        params = {"function": fn, "mode": mode, "words": words}
    else:
        bonus = rng.randint(2, 40)
        lines = [f"DEF {fn}(mot) ->", "    STR.LEN mot -> taille",
                 f"    _retour = taille + {bonus}"]
        desc = f"longueur du mot + {bonus}"
        results = [str(len(w) + bonus) for w in words]
        copied = [fn, str(bonus)] + words
        params = {"function": fn, "mode": mode, "words": words,
                  "bonus": bonus}
    prompt, register = rng.choice([
        (f"DEF {fn}(mot) = {desc}. Appels imposés : "
         f"« {words[0]} » puis « {words[1]} », "
         f"« {fn}(<mot>)=<r> » par appel.", "fragment"),
        (f"Fonction `{fn}` : {desc}. {fn}(« {words[0]} ») puis "
         f"{fn}(« {words[1]} »), une ligne par appel.", "terse"),
    ])
    expected = []
    for idx, word in enumerate(words, start=1):
        lines.append(f"CALL {fn}(\"{word}\") -> r{idx}")
        lines.append(f"! \"{fn}({word})={{r{idx}}}\"")
        expected.append(f"{fn}({word})={results[idx - 1]}")
    return [_cand(
        "def_call_exact", "def_string_calls_exact", prompt,
        _prog("\n".join(lines)), expected,
        formulation="def_call_exact", register=register,
        copy_focus="function_name_and_word_args", rng=rng,
        skeleton="def_string_calls",
        variant_params=params, copied_values=copied)]


def _def_in_loop_exact(rng):
    fn = _fn_name(rng)
    var = rng.choice(_VARS)
    step, depart, count = (rng.randint(2, 30), rng.randint(0, 190),
                           rng.randint(3, 7))
    prompt, register = rng.choice([
        (f"DEF {fn}(n) = n+{step}. {var}={depart}, applique "
         f"`{fn}` {count} fois, affiche « {var}=<…> » à "
         f"chaque tour.", "fragment"),
        (f"`{fn}` ajoute {step} ; pars de {var}={depart}, "
         f"{count} appels `CALL {fn}({var}) -> {var}`, trace "
         f"« {var}=<…> ».", "terse"),
    ])
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n + {step}\n"
                 f"{var} = {depart}\n% {count} ->\n"
                 f"    CALL {fn}({var}) -> {var}\n"
                 f"    ! \"{var}={{{var}}}\"")
    trace = [f"{var}={depart + step * i}"
             for i in range(1, count + 1)]
    return [_cand(
        "def_call_exact", "def_loop_apply_exact", prompt, code,
        trace, formulation="def_call_exact", register=register,
        copy_focus="function_name_step_count", rng=rng,
        skeleton="def_loop_apply",
        variant_params={"function": fn, "var": var, "step": step,
                        "start": depart, "count": count},
        copied_values=[fn, var, str(step), str(depart),
                       str(count)])]


# ---------------------------------------------------------------------------
# list_append_exact : tableau donné, TAB.PUSH exact, affichage exact.
# ---------------------------------------------------------------------------

def _list_append_display_all(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 420), 3)
    ajout = rng.randint(2, 420)
    prompt, register = rng.choice([
        (f"Tableau {nom} = {', '.join(map(str, vals))}. Ajoute "
         f"{ajout} à la fin, affiche « {nom} : <v0> <v1> <v2> "
         f"<v3> ».", "terse"),
        (f"{nom} contient {', '.join(map(str, vals))} ; pousse "
         f"{ajout}, puis affiche les quatre valeurs dans "
         f"l'ordre, « {nom} : <…> <…> <…> <…> ».", "informal"),
    ])
    lines = [f"TAB {nom} = {', '.join(map(str, vals))}",
             f"TAB.PUSH {nom} -> {ajout}"]
    for idx in range(4):
        lines.append(f"TAB.GET {nom} -> {idx} -> v{idx}")
    lines.append(f"! \"{nom} : {{v0}} {{v1}} {{v2}} {{v3}}\"")
    expected = [f"{nom} : " + " ".join(map(str, vals + [ajout]))]
    return [_cand(
        "list_append_exact", "append_display_all", prompt,
        _prog("\n".join(lines)), expected,
        formulation="list_append_exact", register=register,
        copy_focus="list_values_and_append", rng=rng,
        skeleton="append_display_all",
        variant_params={"array": nom, "values": vals,
                        "append": ajout},
        copied_values=[nom, str(ajout)]
        + [str(v) for v in vals])]


def _list_append_two(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 420), 3)
    ajouts = rng.sample(range(2, 420), 2)
    prompt, register = rng.choice([
        (f"Tableau {nom} = {', '.join(map(str, vals))}. Ajoute "
         f"{ajouts[0]} puis {ajouts[1]} à la fin, affiche "
         f"« taille=<n> dernier=<…> ».", "terse"),
        (f"{nom} = {', '.join(map(str, vals))} ; deux "
         f"`TAB.PUSH` : {ajouts[0]}, puis {ajouts[1]}. Affiche "
         f"taille et dernier élément.", "fragment"),
    ])
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.PUSH {nom} -> {ajouts[0]}\n"
        f"TAB.PUSH {nom} -> {ajouts[1]}\n"
        f"TAB.LEN {nom} -> n\n"
        f"TAB.GET {nom} -> {len(vals) + 1} -> dernier\n"
        f"! \"taille={{n}} dernier={{dernier}}\"")
    return [_cand(
        "list_append_exact", "append_two_exact", prompt, code,
        [f"taille={len(vals) + 2} dernier={ajouts[1]}"],
        formulation="list_append_exact", register=register,
        copy_focus="two_append_values", rng=rng,
        skeleton="append_two",
        variant_params={"array": nom, "values": vals,
                        "appends": ajouts},
        copied_values=[nom] + [str(v) for v in vals]
        + [str(a) for a in ajouts])]


def _list_append_sum(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 260), 4)
    ajout = rng.randint(2, 260)
    prompt, register = rng.choice([
        (f"Tableau {nom} = {', '.join(map(str, vals))}. Ajoute "
         f"{ajout}, puis affiche « somme=<somme> taille=<n> ».",
         "terse"),
        (f"{nom} contient {', '.join(map(str, vals))} ; pousse "
         f"{ajout} dedans, affiche la somme et la taille.",
         "informal"),
    ])
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.PUSH {nom} -> {ajout}\n"
        f"TAB.LEN {nom} -> n\ni = 0\nsomme = 0\n"
        f"%% i < n ->\n    TAB.GET {nom} -> i -> v\n"
        f"    somme = somme + v\n    i = i + 1\n"
        f"! \"somme={{somme}} taille={{n}}\"")
    return [_cand(
        "list_append_exact", "append_then_sum", prompt, code,
        [f"somme={sum(vals) + ajout} taille={len(vals) + 1}"],
        formulation="list_append_exact", register=register,
        copy_focus="list_values_and_append", rng=rng,
        skeleton="append_sum",
        variant_params={"array": nom, "values": vals,
                        "append": ajout},
        copied_values=[nom, str(ajout)]
        + [str(v) for v in vals])]


def _list_append_first_last(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 520), rng.randint(3, 4))
    ajout = rng.randint(2, 520)
    prompt, register = rng.choice([
        (f"Tableau {nom} = {', '.join(map(str, vals))}. Ajoute "
         f"{ajout} à la fin, affiche « premier=<…> "
         f"dernier=<…> ».", "terse"),
        (f"{nom} = {', '.join(map(str, vals))}, puis "
         f"`TAB.PUSH {nom} -> {ajout}` : premier et dernier "
         f"élément, « premier=<…> dernier=<…> ».", "fragment"),
    ])
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.PUSH {nom} -> {ajout}\n"
        f"TAB.GET {nom} -> 0 -> premier\n"
        f"TAB.GET {nom} -> {len(vals)} -> dernier\n"
        f"! \"premier={{premier}} dernier={{dernier}}\"")
    return [_cand(
        "list_append_exact", "append_first_last", prompt, code,
        [f"premier={vals[0]} dernier={ajout}"],
        formulation="list_append_exact", register=register,
        copy_focus="list_values_and_append", rng=rng,
        skeleton="append_first_last",
        variant_params={"array": nom, "values": vals,
                        "append": ajout},
        copied_values=[nom, str(ajout)]
        + [str(v) for v in vals])]


# ---------------------------------------------------------------------------
# loop_bounds_exact : début/fin/pas exacts énoncés en premier.
# ---------------------------------------------------------------------------

def _loop_asc_bounds(rng):
    start = rng.randint(0, 80)
    step = rng.randint(2, 11)
    count = rng.randint(3, 9)
    end = start + step * (count - 1)
    prompt, register = rng.choice([
        (f"Bornes : début {start}, fin {end} incluse, pas "
         f"{step}. Affiche chaque nombre, un par ligne.",
         "spec_list"),
        (f"De {start} à {end} inclus, pas {step} : trace "
         f"complète, un nombre par ligne.", "terse"),
        (f"Tu comptes de {start} jusqu'à {end} inclus, de "
         f"{step} en {step} ?", "informal"),
    ])
    code = _prog(f"i = {start}\n%% i <= {end} ->\n"
                 f"    ! \"{{i}}\"\n    i = i + {step}")
    trace = [str(start + step * k) for k in range(count)]
    return [_cand(
        "loop_bounds_exact", "loop_asc_bounds", prompt, code,
        trace, formulation="loop_bounds_exact", register=register,
        copy_focus="start_end_step", rng=rng,
        skeleton="loop_asc_bounds",
        variant_params={"start": start, "end": end, "step": step},
        copied_values=[str(start), str(end), str(step)])]


def _loop_desc_bounds(rng):
    step = rng.randint(2, 11)
    count = rng.randint(3, 9)
    end = rng.randint(0, 60)
    start = end + step * (count - 1)
    mot = rng.choice(["fin", "terminé", "stop", "voilà", "rideau",
                      "clap", "halte", "repos"])
    prompt, register = rng.choice([
        (f"Bornes : début {start}, fin {end} incluse, pas "
         f"-{step}. Affiche chaque nombre, puis « {mot} ».",
         "spec_list"),
        (f"De {start} jusqu'à {end} inclus, -{step} à chaque "
         f"tour, un nombre par ligne, « {mot} » à la fin.",
         "terse"),
        (f"Compte à rebours {start} → {end}, pas {step}, "
         f"puis « {mot} ».", "fragment"),
    ])
    code = _prog(f"i = {start}\n%% i >= {end} ->\n"
                 f"    ! \"{{i}}\"\n    i = i - {step}\n"
                 f"! \"{mot}\"")
    trace = [str(start - step * k) for k in range(count)] + [mot]
    return [_cand(
        "loop_bounds_exact", "loop_desc_bounds", prompt, code,
        trace, formulation="loop_bounds_exact", register=register,
        copy_focus="start_end_step", rng=rng,
        skeleton="loop_desc_bounds",
        variant_params={"start": start, "end": end, "step": step,
                        "end_word": mot},
        copied_values=[str(start), str(end), str(step), mot])]


def _loop_step_trace(rng):
    var = rng.choice(_VARS)
    depart = rng.randint(0, 260)
    step = rng.randint(2, 40)
    count = rng.randint(3, 8)
    signe, mot = rng.choice([("+", "monte"), ("-", "descend")])
    prompt, register = rng.choice([
        (f"Bornes : {var}={depart}, {mot} de {step} par tour, "
         f"{count} tours. Affiche « {var}=<…> » à chaque tour.",
         "spec_list"),
        (f"`{var}` part de {depart} et {mot} de {step}, "
         f"{count} fois, trace « {var}=<…> ».", "terse"),
        (f"{count} fois : {var} {signe}= {step} (départ "
         f"{depart}), affiche {var} après chaque pas.",
         "fragment"),
    ])
    code = _prog(f"{var} = {depart}\n% {count} ->\n"
                 f"    {var} = {var} {signe} {step}\n"
                 f"    ! \"{var}={{{var}}}\"")
    delta = step if signe == "+" else -step
    trace = [f"{var}={depart + delta * i}"
             for i in range(1, count + 1)]
    return [_cand(
        "loop_bounds_exact", "loop_step_count_trace", prompt,
        code, trace, formulation="loop_bounds_exact",
        register=register, copy_focus="start_step_count", rng=rng,
        skeleton="loop_step_trace",
        variant_params={"var": var, "start": depart,
                        "step": step, "count": count,
                        "direction": mot},
        copied_values=[var, str(depart), str(step),
                       str(count)])]


def _loop_sum_bounds(rng):
    start = rng.randint(1, 60)
    step = rng.randint(2, 9)
    count = rng.randint(3, 9)
    end = start + step * (count - 1)
    prompt, register = rng.choice([
        (f"Bornes : de {start} à {end} inclus, pas {step}. "
         f"Affiche « somme=<somme de la suite> ».", "spec_list"),
        (f"Somme de {start} à {end} inclus, de {step} en "
         f"{step} : affiche « somme=<…> ».", "terse"),
        (f"Tu additionnes {start}, {start + step}, … jusqu'à "
         f"{end} (pas {step}) et tu affiches « somme=<…> » ?",
         "informal"),
    ])
    code = _prog(f"somme = 0\ni = {start}\n%% i <= {end} ->\n"
                 f"    somme = somme + i\n    i = i + {step}\n"
                 f"! \"somme={{somme}}\"")
    total = sum(start + step * k for k in range(count))
    return [_cand(
        "loop_bounds_exact", "loop_sum_bounds", prompt, code,
        [f"somme={total}"], formulation="loop_bounds_exact",
        register=register, copy_focus="start_end_step", rng=rng,
        skeleton="loop_sum_bounds",
        variant_params={"start": start, "end": end, "step": step},
        copied_values=[str(start), str(end), str(step)])]


def _loop_label_each(rng):
    label = rng.choice(_LABEL_PAIRS)[0]
    start = rng.randint(1, 50)
    step = rng.randint(2, 9)
    count = rng.randint(3, 7)
    end = start + step * (count - 1)
    prompt, register = rng.choice([
        (f"Bornes : {start} à {end} inclus, pas {step}. "
         f"Chaque ligne : « {label} <nombre> ».", "spec_list"),
        (f"De {start} jusqu'à {end} inclus (+{step}), affiche "
         f"« {label} <nombre> » à chaque tour.", "terse"),
    ])
    code = _prog(f"i = {start}\n%% i <= {end} ->\n"
                 f"    ! \"{label} {{i}}\"\n    i = i + {step}")
    trace = [f"{label} {start + step * k}" for k in range(count)]
    return [_cand(
        "loop_bounds_exact", "loop_label_bounds", prompt, code,
        trace, formulation="loop_bounds_exact", register=register,
        copy_focus="start_end_step_label", rng=rng,
        skeleton="loop_label_bounds",
        variant_params={"start": start, "end": end, "step": step,
                        "label": label},
        copied_values=[str(start), str(end), str(step), label])]


# ---------------------------------------------------------------------------
# Registre, quotas, génération atomique par groupe, split par groupe.
# ---------------------------------------------------------------------------

_BUILDERS: Dict[str, List[Callable]] = {
    "minimal_pair_number": [
        _pair_number_operand, _pair_number_threshold,
        _pair_number_loop_end, _pair_number_call_arg,
        _pair_number_append_value, _pair_number_delta],
    "minimal_pair_name": [
        _pair_name_function, _pair_name_person, _pair_name_word,
        _pair_name_label, _pair_name_var, _pair_name_array,
        _pair_name_target],
    "state_echo": [
        _echo_exact, _echo_modify_one, _echo_modify_string,
        _echo_reorder, _echo_two_lines],
    "value_first_arithmetic": [
        _vf_binary, _vf_two_step, _vf_compare, _vf_square_plus,
        _vf_sum_three],
    "def_call_exact": [
        _def_two_calls, _def_label_call, _def_two_args,
        _def_string_calls, _def_in_loop_exact],
    "list_append_exact": [
        _list_append_display_all, _list_append_two,
        _list_append_sum, _list_append_first_last],
    "loop_bounds_exact": [
        _loop_asc_bounds, _loop_desc_bounds, _loop_step_trace,
        _loop_sum_bounds, _loop_label_each],
}
assert set(_BUILDERS) == set(QUOTAS)


def scaled_quotas(total: int) -> Dict[str, int]:
    """Quotas proportionnels aux quotas par défaut, somme exacte.

    Répartition déterministe au plus fort reste, comme en v4, avec
    une contrainte v5 : les quotas des catégories en paires minimales
    sont toujours **pairs** (une paire ne se tronque jamais). Si
    l'arrondi rend une catégorie paire impaire, un exemple est
    déplacé vers/depuis la plus grande catégorie non-paire."""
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
    # Parité des paires minimales, somme préservée.
    for category in PAIR_CATEGORIES:
        if quotas[category] % 2 == 1:
            donor = max((c for c in quotas
                         if c not in PAIR_CATEGORIES),
                        key=lambda c: quotas[c])
            if quotas[donor] > 0:
                quotas[category] += 1
                quotas[donor] -= 1
            else:  # total minuscule : la paire cède un exemple
                quotas[category] -= 1
                quotas[donor] += 1
    assert sum(quotas.values()) == total
    return quotas


def _record(cand: CandidateV5, p_hash: str, c_hash: str,
            o_hash: str) -> dict:
    prompt = cand.instruction
    return {
        "id": "",  # attribué après mélange déterministe des groupes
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
        "generator_family": "train-v5/%s/%s" % (
            cand.category, cand.subcategory),
        "source": "synthetic:shion_data/synthetic_v5.py templates "
                  "(generator v5), execution-verified "
                  "(tree-walker + VM)",
        "license": "GPL-3.0 (repo license); synthetic template output",
        # Métadonnées de forme de consigne (comme v4) + copie exacte.
        "formulation": cand.formulation,
        "register": cand.register,
        "copy_focus": cand.copy_focus,
        "prompt_chars": len(prompt),
        "prompt_words": len(prompt.split()),
        "prompt_lines": prompt.count("\n") + 1,
        # Métadonnées de conditionnement / contraste (comme v3/v4).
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
    """Génère le jeu v5 vérifié. Déterministe à graine donnée.

    Retourne (enregistrements JSONL, statistiques). Disjonction par
    empreintes vis-à-vis de l'évaluation PR #3 (consigne ou trace) et,
    en option, vis-à-vis d'un pool existant à combiner (empreintes de
    consigne/code, par exemple le JSONL v4). Tout rejet emporte le
    groupe contrastif entier ; une paire minimale n'est jamais
    tronquée (si le quota restant est inférieur à la taille du
    groupe, le candidat est sauté et compté). Les groupes acceptés
    sont mélangés atomiquement ; ``contrast_group`` permet un split
    qui ne les sépare jamais (voir ``group_aware_split``)."""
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
                # Jamais de paire tronquée : on saute ce candidat.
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
            failed = [c for c in group if not _candidate_ok_v5(c)]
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
                group_id = "cg5-%06d" % group_counter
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
        record["id"] = "uvi-train-v7-v5-%05d" % index
    stats["prompt_length"] = prompt_length_stats(records)
    return records, stats


def group_aware_split(records: List[dict], val_fraction: float = 0.1,
                      seed: int = DEFAULT_SEED
                      ) -> Tuple[List[dict], List[dict]]:
    """Split train/val déterministe qui ne sépare jamais un groupe.

    Même sémantique que v3/v4 (réutilisée par import), graine par
    défaut v5. Les ids de groupe ``cg5-`` ne collisionnent ni avec
    ``cg-`` (v3) ni avec ``cg4-`` (v4)."""
    return _v4_split(records, val_fraction=val_fraction, seed=seed)


def build_manifest(stats: dict, seed: int, file_sha256: str,
                   eval_info: Optional[dict],
                   extra: Optional[dict] = None) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7_v5.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
        "generator": "shion_data/synthetic_v5.py",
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
                "train generator families (train-v5/* templates and "
                "phrasings) are disjoint from eval generator families "
                "(PR #3): no shared category/subcategory names, "
                "skeletons or phrasings; skills overlap by design, "
                "templates do not. Eval public file used only for "
                "prompt/output digest rejection, in addition to this "
                "family separation."),
        },
        "combined_pool_guidance": (
            "v5 is sized (12,000) for a curated pool of about 6,000 "
            "(v5 4,500 + v4 replay 1,500) seen in full epochs; "
            "generate with --exclude-jsonl pointing at the v4 JSONL "
            "so no prompt/code digest is shared, and keep "
            "contrast_group together in train/val splits "
            "(group_aware_split; cg4- v4 and cg5- v5 group ids do "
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
            "assigned once; prompts <= 320 chars; minimal pairs are "
            "groups of exactly 2 differing in one number or one "
            "name/string/label"),
        "deduplication": "by prompt_sha256 and code_sha256, plus "
                         "optional exclusion digests from an existing "
                         "pool (--exclude-jsonl); contrast groups "
                         "accepted/rejected atomically, never "
                         "truncated",
        "provenance": (
            "100% synthetic templates in synthetic_v5.py; no external "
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
    """Empreintes consigne/code d'un ou plusieurs JSONL existants."""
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
        description="Génère les données synthétiques UVI v7 v5 "
                    "(copie exacte ; TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="graine déterministe (défaut v5 : %d)"
                             % DEFAULT_SEED)
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help="nombre total d'exemples ; quotas mis à l'échelle "
             "proportionnellement (défaut : %d)" % DEFAULT_COUNT)
    parser.add_argument(
        "--eval-tasks", default="",
        help="chemin vers eval_v7/tasks_public.jsonl (PR #3) ; seules "
             "ses empreintes sont lues, pour la disjonction")
    parser.add_argument(
        "--exclude-jsonl", action="append", default=[],
        help="JSONL existant (répétable, ex. train_v7_v4.jsonl) dont "
             "les empreintes de consigne/code sont rejetées, pour "
             "combiner les pools sans doublon")
    parser.add_argument(
        "--out-dir", default=str(Path(__file__).resolve().parent),
        help="dossier shion_data de sortie")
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
            "prompt_overlap": 0,          # vérifié après génération
            "expected_output_overlap": 0,  # vérifié après génération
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
    jsonl_path = out_dir / "data" / "train_v7_v5.jsonl"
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
    manifest_path = out_dir / "data" / "train_v7_v5_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("generation_seconds=%.2f" % elapsed, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
