"""Générateur de données synthétiques UVI v7, version 4 (Track B).

TRAINING-ONLY. Contexte : le run Micro conditionné sur les données v3
(PR #8) parse 35/40 tâches d'évaluation mais 0/40 fidèlement
(``vm_faithful``). Les échecs restants sont les consignes courtes et
hors gabarit — les consignes v3 font ~340 caractères en médiane, avec
un suffixe de format quasi systématique — et la régurgitation de
gabarits quand seule une valeur change. La v4 attaque la *forme* de la
consigne, pas de nouvelles compétences :

- ``terse_prompts`` (20 %) : consignes d'une ligne, très courtes
  (souvent < 110 caractères), sans suffixe de format — le format vient
  du prompt système, comme dans l'évaluation. Fragments, questions,
  impératifs secs.
- ``paraphrase_varied`` (15 %) : mêmes familles de tâches, formulations
  de longueurs et registres variés (formel, informel, neutre, question,
  liste de spécification), pour casser l'association gabarit→réponse.
- ``instruction_first_copying`` (15 %) : valeurs, nom, format de sortie
  ou tableau donnés *en tête* de consigne, puis la règle ; distracteurs
  et corrections tardives à ignorer. Recopie exacte exigée.
- ``minimal_exact_trace`` (10 %) : programmes minimaux (quelques
  lignes) dont la trace de sortie est spécifiée ligne par ligne, dans
  l'ordre, sans ligne en trop ni manquante.
- ``anti_regurgitation_contrastive`` (20 %) : groupes où la consigne a
  exactement la même surface d'une variante à l'autre, à *un* élément
  près (valeur, opérateur, étiquettes, cible, direction, nom de
  fonction, ordre du tableau, mot/personne). Régurgiter la variante
  précédente donne une trace fausse. Groupes atomiques, métadonnées
  ``contrast_group``/``variant``/``skeleton`` comme en v3.
- ``state_and_composed`` (10 %) : conservation d'état (lignes
  préservées, témoins intouchés) combinée à une étape composée
  (boucle+filtre, fonction+boucle, condition+rapport…), consignes plus
  courtes qu'en v3.
- ``def_call_short`` (10 %) : cohérence DEF/CALL sous consignes
  courtes : deux appels, récursion, deux fonctions, fonction en boucle,
  fonction sur chaînes, deux arguments dont l'ordre compte.

18 000 exemples par défaut (graine 20261222), pensés pour être combinés
au pool d'entraînement v3 : ``--exclude-jsonl`` rejette tout candidat
dont l'empreinte de consigne ou de code figure déjà dans un fichier
donné (par exemple le JSONL v3), en plus de la déduplication interne.

Provenance : 100 % synthétique, gabarits paramétrés de ce fichier,
aucune donnée externe, aucun corpus historique lu ou entraîné (le
corpus historique est deprecated/do-not-train), aucune sortie de
modèle. Licence : celle du dépôt (GPL-3.0). Bibliothèque standard
uniquement ; l'infrastructure v3 est réutilisée par import
(``CandidateV3``, vérification par exécution tree-walker == VM ==
trace, ``group_aware_split``, motifs de manifeste) sans modifier v3.

Disjonction vis-à-vis de l'évaluation (PR #3) : familles
d'entraînement ``train-v4/<catégorie>/<sous-catégorie>``, disjointes
des familles d'évaluation ; le fichier public ne sert qu'à fournir des
empreintes de rejet (``load_eval_digests``), jamais de gabarit ni de
contenu. Un groupe contrastif est rejeté en bloc si une variante est
rejetée. Chaque exemple accepté est vérifié par exécution.

Régénération depuis la racine du dépôt :

    python3 -m shion_data.synthetic_v4 \
        --eval-tasks ../UVI-eval-v7/eval_v7/tasks_public.jsonl \
        --exclude-jsonl shion_data/data/train_v7_v3.jsonl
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
    CandidateV3,
    _candidate_ok,
    call_names,
    def_names,
)
from shion_data.synthetic_v3 import group_aware_split as _v3_split

__all__ = [
    "GENERATOR_VERSION", "DEFAULT_SEED", "DEFAULT_COUNT", "QUOTAS",
    "CATEGORIES", "CandidateV4", "scaled_quotas", "generate_dataset",
    "group_aware_split", "build_manifest", "prompt_length_stats",
    "write_jsonl", "TRAIN_GENERATOR_FAMILIES",
    "EVAL_GENERATOR_FAMILIES_EXCLUDED", "load_eval_digests",
    "overlap_counts", "def_names", "call_names", "main",
]

GENERATOR_VERSION = "v4"
DEFAULT_SEED = 20261222
HEADER = "@UVI\n@SYNTAX INDENT\n"

QUOTAS = {
    "terse_prompts": 3600,
    "paraphrase_varied": 2700,
    "instruction_first_copying": 2700,
    "minimal_exact_trace": 1800,
    "anti_regurgitation_contrastive": 3600,
    "state_and_composed": 1800,
    "def_call_short": 1800,
}
DEFAULT_COUNT = sum(QUOTAS.values())  # 18 000
CATEGORIES = tuple(QUOTAS)

CATEGORY_RATIONALE = {
    "terse_prompts": "one-line, very short prompts with no format "
                     "suffix; the output format must come from the "
                     "system prompt, as at eval time",
    "paraphrase_varied": "same task families in varied phrasings, "
                         "lengths and registers, breaking the "
                         "template-to-answer association",
    "instruction_first_copying": "values/name/output format/array "
                                 "stated first, rule after; exact "
                                 "copying, late distractors and "
                                 "corrections to ignore",
    "minimal_exact_trace": "minimal programs whose output trace is "
                           "specified line by line, in order, with "
                           "no extra or missing line",
    "anti_regurgitation_contrastive": "identical prompt surface "
                                      "across variants except one "
                                      "element (value, operator, "
                                      "labels, target, direction, "
                                      "function name, array order, "
                                      "word/person); regurgitating "
                                      "the sibling variant fails",
    "state_and_composed": "state conservation (preserved lines, "
                          "untouched witnesses) combined with one "
                          "composed step, in shorter prompts than v3",
    "def_call_short": "DEF/CALL name consistency under short prompts: "
                      "ordered calls, recursion, two functions, "
                      "function in loop, string function, two args",
}

# Séparation par familles de générateurs : les familles v4 sont des
# gabarits/formulations nouveaux ; les familles d'évaluation PR #3 ne
# sont ni importées ni réutilisées (empreintes publiques uniquement).
TRAIN_GENERATOR_FAMILIES = tuple(
    "train-v4/%s" % category for category in QUOTAS)
assert not set(QUOTAS) & set(EVAL_GENERATOR_FAMILIES_EXCLUDED)

# ---------------------------------------------------------------------------
# Vocabulaire propre à ce lot (nouveau par rapport à v2/v3).
# ---------------------------------------------------------------------------

_VARS = ["cagnotte", "ardoise", "cellier", "coffret", "tiroir",
         "casier", "registre", "carnet", "sacoche", "jarre", "cruche",
         "seau", "corbeille", "malle", "reliquat", "report", "encours",
         "provision", "dotation", "enveloppe", "forfait", "remise",
         "acompte", "solde2", "reserve2", "panier2", "bourse2",
         "compteur3", "total3", "mesure2", "lecture2", "valeur3"]
_VARS_ASCII = [v for v in _VARS if v.isascii()]
_WORDS = ["luciole", "fougère", "bruyère", "rosée", "givre", "sève",
          "écorce", "mousse", "lichen", "galet", "coquillage", "écume",
          "ressac", "marais", "étang", "roseau", "saule", "bouleau",
          "châtaigne", "noisette", "mûre", "framboise", "groseille",
          "myrtille", "pissenlit", "coquelicot", "tournesol", "lavande",
          "thym", "romarin", "sauge", "menthe", "basilic", "persil",
          "ciboulette", "estragon", "cerfeuil", "oseille", "pourpier"]
_PEOPLE = ["Nolan", "Maya", "Iris", "Sacha", "Alba", "Romy", "Timéo",
           "Enzo", "Violette", "Basile", "Côme", "Salomé", "Auguste",
           "Margot", "Léon", "Adèle", "Marius", "Jeanne", "Oscar",
           "Céleste", "Barnabé", "Ondine", "Félix", "Suzanne"]
_FUNC_VERBS = ["Arpenter", "Balayer", "Cadenasser", "Decompter",
               "Empiler", "Ficeler", "Graver", "Hisser", "Jalonner",
               "Lester", "Mouler", "Niveler", "Ourler", "Plomber",
               "Riveter", "Souder", "Tamiser", "Visser", "Zinguer",
               "Agrafer", "Boucler", "Cercler", "Damer", "Epointer"]
_FUNC_NOUNS = ["Ancre", "Cadenas", "Dune", "Enclume", "Fanal",
               "Gouvernail", "Hublot", "Ilot", "Jetee", "Kiosque",
               "Mat", "Pieu", "Quai", "Rade", "Semaphore", "Timon",
               "Vigie", "Bordage", "Carene", "Drisse"]
_ARRAYS = ["billes", "cartes", "galets", "coquillages", "feuilles",
           "graines", "perles", "boutons", "clous", "vis", "ecrous",
           "rondelles", "timbres", "vignettes", "cailloux", "jetons3"]
_LABEL_PAIRS = [
    ("feu vert", "feu orange"),
    ("porte ouverte", "porte close"),
    ("sac plein", "sac léger"),
    ("barque prête", "barque à quai"),
    ("four chaud", "four froid"),
    ("cloche sonnée", "cloche muette"),
    ("panier garni", "panier vide"),
    ("lampe allumée", "lampe éteinte"),
    ("voile hissée", "voile baissée"),
    ("serrure ouverte", "serrure fermée"),
    ("mare pleine", "mare basse"),
    ("grange rangée", "grange en désordre"),
]
_INTROS = ["Voici :", "Voilà :", "Tiens :", "D'accord :",
           "Voici le programme :", "Code complet :",
           "Je m'en occupe :", "Voilà le code :",
           "Voici, exactement ça :", "C'est parti :"]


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
class CandidateV4(CandidateV3):
    """Candidat v4 : ``CandidateV3`` + forme de la consigne.

    ``formulation`` décrit la famille de forme (terse, paraphrase,
    instruction_first, minimal_trace, contrastive_surface,
    state_composed, def_call_short) et ``register`` le registre
    (terse, fragment, question, informal, formal, neutral, spec_list).
    """
    formulation: str = ""
    register: str = ""


def _cand(category: str, subcategory: str, prompt: str, code: str,
          expected: List[str], *, formulation: str, register: str,
          intro: Optional[str] = None, rng: Optional[random.Random] = None,
          **kwargs) -> CandidateV4:
    if intro is None:
        intro = rng.choice(_INTROS) if rng is not None else _INTROS[0]
    return CandidateV4(
        category=category, subcategory=subcategory,
        instruction=prompt, code=code,
        expected_output=[str(x) for x in expected],
        assistant=intro + "\n\n" + _block(code),
        formulation=formulation, register=register, **kwargs)


def _candidate_ok_v4(cand: CandidateV4) -> bool:
    """Contrôles v4 + vérification v3 (structure + exécution)."""
    if cand.category == "def_call_short":
        defs, calls = def_names(cand.code), call_names(cand.code)
        if not (defs and calls and set(calls) <= set(defs)):
            return False
    if cand.category == "terse_prompts":
        # Une ligne, courte : c'est la définition de la catégorie.
        if "\n" in cand.instruction or len(cand.instruction) > 170:
            return False
    return _candidate_ok(cand)


# ---------------------------------------------------------------------------
# terse_prompts : une ligne, très court, pas de suffixe de format.
# ---------------------------------------------------------------------------

def _terse_add_print(rng):
    var = rng.choice(_VARS)
    a, b = rng.randint(3, 480), rng.randint(2, 240)
    op, result = rng.choice([("+", a + b), ("-", a - b), ("*", a * b)])
    prompt, register = rng.choice([
        (f"`{var}` = {a} {op} {b}. Affiche `{var}=<résultat>`.", "terse"),
        (f"{var} vaut {a} {op} {b}, affiche « {var}=<valeur> »",
         "fragment"),
        (f"Combien font {a} {op} {b} ? Range dans `{var}`, "
         f"affiche `{var}=<…>`.", "question"),
        (f"{a} {op} {b} dans `{var}`, puis `! \"{var}=<…>\"`. UVI v7.",
         "fragment"),
    ])
    code = _prog(f"{var} = {a} {op} {b}\n! \"{var}={{{var}}}\"")
    return [_cand("terse_prompts", "terse_arithmetic", prompt, code,
                  [f"{var}={result}"], formulation="terse",
                  register=register, rng=rng,
                  skeleton="terse_binary_op",
                  variant_params={"var": var, "a": a, "b": b, "op": op},
                  copied_values=[var, str(a), str(b)])]


def _terse_loop_trace(rng):
    var = rng.choice(_VARS)
    depart, step, count = (rng.randint(0, 200), rng.randint(2, 30),
                           rng.randint(3, 8))
    prompt, register = rng.choice([
        (f"`{var}` part de {depart}, +{step} à chaque tour, {count} "
         f"tours, affiche `{var}=<…>` à chaque tour.", "terse"),
        (f"{count} fois : {var} += {step} (départ {depart}), "
         f"affiche {var} après chaque ajout.", "fragment"),
        (f"Boucle : {var}={depart}, ajoute {step}, affiche, "
         f"répète {count} fois.", "terse"),
    ])
    code = _prog(f"{var} = {depart}\n% {count} ->\n"
                 f"    {var} = {var} + {step}\n"
                 f"    ! \"{var}={{{var}}}\"")
    trace = [f"{var}={depart + step * i}" for i in range(1, count + 1)]
    return [_cand("terse_prompts", "terse_loop_trace", prompt, code,
                  trace, formulation="terse", register=register, rng=rng,
                  skeleton="terse_repeat_trace",
                  variant_params={"var": var, "start": depart,
                                  "step": step, "count": count},
                  copied_values=[var, str(depart), str(step),
                                 str(count)])]


def _terse_threshold(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(30, 400)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 90)
    oui, non = rng.choice(_LABEL_PAIRS)
    prompt, register = rng.choice([
        (f"{var}={value}, seuil {seuil} : « {oui} » si ≥, "
         f"sinon « {non} ».", "fragment"),
        (f"`{var}` vaut {value}. Au moins {seuil} ? « {oui} », "
         f"sinon « {non} ».", "question"),
        (f"Test : {var}={value} contre {seuil}, affiche « {oui} » "
         f"ou « {non} ».", "terse"),
    ])
    code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                 f"    ! \"{oui}\"\n|| ->\n    ! \"{non}\"")
    return [_cand("terse_prompts", "terse_threshold", prompt, code,
                  [oui if value >= seuil else non],
                  formulation="terse", register=register, rng=rng,
                  skeleton="terse_threshold_verdict",
                  variant_params={"var": var, "value": value,
                                  "threshold": seuil, "label_oui": oui,
                                  "label_non": non},
                  copied_values=[var, str(value), str(seuil), oui, non])]


def _terse_word_upper(rng):
    # Personne + mot + tranche : espace de paramètres large (un mot
    # seul n'offrirait que quelques dizaines de consignes uniques).
    person = rng.choice(_PEOPLE)
    word = rng.choice(_WORDS)
    k = rng.randint(2, 4)
    prompt, register = rng.choice([
        (f"{person}, mot « {word} » : « {person} : <MAJ> "
         f"début=<{k} lettres> (<longueur>) ».", "terse"),
        (f"« {word} » pour {person} : majuscules, {k} premières "
         f"lettres, longueur — « {person} : <MAJ> début=<…> (<n>) ».",
         "fragment"),
        (f"Tu affiches « {word} » en majuscules pour {person}, "
         f"avec début=<{k} lettres> et la longueur ?",
         "informal"),
    ])
    code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                 f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                 f"STR.LEN mot -> taille\n"
                 f"! \"{person} : {{maj}} début={{debut}} "
                 f"({{taille}})\"")
    return [_cand("terse_prompts", "terse_word_upper_length", prompt,
                  code,
                  [f"{person} : {word.upper()} début={word[:k]} "
                   f"({len(word)})"],
                  formulation="terse", register=register, rng=rng,
                  skeleton="terse_word_ops",
                  variant_params={"person": person, "word": word,
                                  "slice": k},
                  copied_values=[person, word, str(k)])]


def _terse_array_sum(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 160), rng.randint(4, 5))
    seuil = rng.choice([25, 40, 60, 80, 100])
    retenus = [v for v in vals if v >= seuil]
    prompt = (f"Tableau {nom} = {', '.join(map(str, vals))}. "
              f"Affiche « somme=<somme des ≥{seuil}> "
              f"retenus=<compte> ».")
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\ni = 0\ncompteur = 0\nsomme = 0\n"
        f"%% i < n ->\n    TAB.GET {nom} -> i -> v\n"
        f"    ~ v >= {seuil} ->\n        compteur = compteur + 1\n"
        f"        somme = somme + v\n    i = i + 1\n"
        f"! \"somme={{somme}} retenus={{compteur}}\"")
    return [_cand("terse_prompts", "terse_array_filter_sum", prompt,
                  code,
                  [f"somme={sum(retenus)} retenus={len(retenus)}"],
                  formulation="terse", register="terse", rng=rng,
                  skeleton="terse_array_filter",
                  variant_params={"array": nom, "values": vals,
                                  "threshold": seuil},
                  copied_values=[nom, str(seuil)]
                  + [str(v) for v in vals])]


def _terse_function(rng):
    fn = _fn_name(rng)
    k, c, arg = rng.randint(2, 15), rng.randint(1, 80), rng.randint(2, 70)
    prompt, register = rng.choice([
        (f"DEF {fn}(n) = n*{k}+{c}. Affiche « {fn}({arg})=<r> ».",
         "fragment"),
        (f"Fonction {fn} : n*{k}+{c}. {fn}({arg}) = ? "
         f"Affiche « {fn}({arg})=<…> ».", "question"),
        (f"`{fn}` renvoie n * {k} + {c} ; appelle-la avec {arg}, "
         f"affiche le résultat.", "terse"),
    ])
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
                 f"CALL {fn}({arg}) -> r\n! \"{fn}({arg})={{r}}\"")
    return [_cand("terse_prompts", "terse_function_call", prompt, code,
                  [f"{fn}({arg})={arg * k + c}"],
                  formulation="terse", register=register, rng=rng,
                  skeleton="terse_def_call",
                  variant_params={"function": fn, "k": k, "c": c,
                                  "arg": arg},
                  copied_values=[fn, str(k), str(c), str(arg)])]


def _terse_countdown(rng):
    haut = rng.randint(6, 18)
    bas = rng.randint(1, haut - 3)
    mot = rng.choice(["fin", "terminé", "stop", "voilà", "rideau",
                      "clap"])
    prompt, register = rng.choice([
        (f"De {haut} à {bas}, affiche chaque nombre, puis "
         f"« {mot} ».", "terse"),
        (f"Compte à rebours de {haut} jusqu'à {bas}, un nombre "
         f"par ligne, « {mot} » à la fin.", "fragment"),
        (f"{haut}, {haut - 1}, … jusqu'à {bas}, puis « {mot} ». "
         f"En UVI ?", "question"),
    ])
    code = _prog(f"i = {haut}\n%% i >= {bas} ->\n    ! \"{{i}}\"\n"
                 f"    i = i - 1\n! \"{mot}\"")
    trace = [str(i) for i in range(haut, bas - 1, -1)] + [mot]
    return [_cand("terse_prompts", "terse_countdown", prompt, code,
                  trace, formulation="terse", register=register, rng=rng,
                  skeleton="terse_while_countdown",
                  variant_params={"high": haut, "low": bas,
                                  "end_word": mot},
                  copied_values=[str(haut), str(bas), mot])]


def _terse_two_vars_order(rng):
    var_a, var_b = rng.sample(_VARS, 2)
    value_a, value_b = rng.randint(2, 300), rng.randint(2, 300)
    prompt, register = rng.choice([
        (f"{var_a}={value_a}, {var_b}={value_b}. Affiche d'abord "
         f"{var_b}, puis {var_a} : « {var_b}=<…> {var_a}=<…> ».",
         "terse"),
        (f"Affiche « {var_b}=<{var_b}> {var_a}=<{var_a}> » avec "
         f"{var_a}={value_a} et {var_b}={value_b}.", "terse"),
    ])
    code = _prog(f"{var_a} = {value_a}\n{var_b} = {value_b}\n"
                 + _print_vars([var_b, var_a]))
    return [_cand("terse_prompts", "terse_print_order", prompt, code,
                  [f"{var_b}={value_b} {var_a}={value_a}"],
                  formulation="terse", register=register, rng=rng,
                  skeleton="terse_reversed_print",
                  variant_params={"var_a": var_a, "var_b": var_b,
                                  "value_a": value_a,
                                  "value_b": value_b},
                  copied_values=[var_a, var_b, str(value_a),
                                 str(value_b)])]


# ---------------------------------------------------------------------------
# paraphrase_varied : même tâche, formulations/registres/longueurs variés.
# Chaque constructeur pioche une formulation parmi ~5, du fragment
# informel à la demande formelle détaillée.
# ---------------------------------------------------------------------------

def _para_accumulate(rng):
    var = rng.choice(_VARS)
    depart, step, count = (rng.randint(0, 250), rng.randint(2, 35),
                           rng.randint(3, 9))
    prompt, register = rng.choice([
        (f"stp, {var} commence à {depart}, tu ajoutes {step} "
         f"{count} fois en affichant à chaque fois « {var}=<…> » ?",
         "informal"),
        (f"Je vous prie d'écrire un programme où `{var}`, initialisé "
         f"à {depart}, est augmenté de {step} à {count} reprises, "
         f"avec affichage de « {var}=<valeur> » après chaque "
         f"augmentation.", "formal"),
        (f"Accumulation : départ {depart} dans `{var}`, pas {step}, "
         f"{count} tours, trace « {var}=<…> » par tour.", "spec_list"),
        (f"Imagine une jauge `{var}` à {depart}. À chaque tour on "
         f"verse {step} dedans, {count} tours en tout, et on note "
         f"le niveau après chaque versement, sous la forme "
         f"« {var}=<niveau> ». Tu me codes ça ?", "informal"),
        (f"`{var}` = {depart} ; répéter {count} fois "
         f"`{var}` = `{var}` + {step} puis afficher `{var}`.",
         "neutral"),
    ])
    code = _prog(f"{var} = {depart}\n% {count} ->\n"
                 f"    {var} = {var} + {step}\n"
                 f"    ! \"{var}={{{var}}}\"")
    trace = [f"{var}={depart + step * i}" for i in range(1, count + 1)]
    return [_cand("paraphrase_varied", "paraphrase_accumulate", prompt,
                  code, trace, formulation="paraphrase",
                  register=register, rng=rng,
                  skeleton="para_repeat_trace",
                  variant_params={"var": var, "start": depart,
                                  "step": step, "count": count},
                  copied_values=[var, str(depart), str(step),
                                 str(count)])]


def _para_filter_array(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(2, 220), rng.randint(5, 7))
    seuil = rng.choice([30, 50, 75, 100, 125, 150])
    retenus = [v for v in vals if v >= seuil]
    liste = ", ".join(map(str, vals))
    prompt, register = rng.choice([
        (f"j'ai {liste} dans `{nom}`, compte-moi ceux ≥ {seuil} "
         f"et leur somme, format « retenus=<n> somme=<s> »",
         "informal"),
        (f"Veuillez stocker les valeurs {liste} dans le tableau "
         f"`{nom}`, puis déterminer combien d'entre elles atteignent "
         f"au moins {seuil} ainsi que leur somme, et afficher "
         f"« retenus=<compte> somme=<somme> ».", "formal"),
        (f"Tableau `{nom}` : {liste}. Filtre ≥ {seuil} → compte + "
         f"somme → « retenus=… somme=… ».", "spec_list"),
        (f"Dans `{nom}` on range {liste}. En parcourant le tableau, "
         f"ne garde que les valeurs d'au moins {seuil} : combien "
         f"sont-elles, et que vaut leur somme ? Réponds par "
         f"« retenus=<compte> somme=<somme> ».", "question"),
    ])
    code = _prog(
        f"TAB {nom} = {liste}\nTAB.LEN {nom} -> n\n"
        f"i = 0\ncompteur = 0\nsomme = 0\n%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n    ~ v >= {seuil} ->\n"
        f"        compteur = compteur + 1\n        somme = somme + v\n"
        f"    i = i + 1\n! \"retenus={{compteur}} somme={{somme}}\"")
    return [_cand("paraphrase_varied", "paraphrase_array_filter",
                  prompt, code,
                  [f"retenus={len(retenus)} somme={sum(retenus)}"],
                  formulation="paraphrase", register=register, rng=rng,
                  skeleton="para_array_filter",
                  variant_params={"array": nom, "values": vals,
                                  "threshold": seuil},
                  copied_values=[nom, str(seuil)]
                  + [str(v) for v in vals])]


def _para_threshold_bonus(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(50, 500)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 130)
    bonus = rng.randint(3, 95)
    oui, non = rng.choice(_LABEL_PAIRS)
    final = value + bonus if value >= seuil else value
    verdict = oui if value >= seuil else non
    prompt, register = rng.choice([
        (f"si {var} ({value}) ≥ {seuil} tu ajoutes {bonus} et "
         f"« {oui} », sinon « {non} », et tu finis par "
         f"« {var}=<…> », ok ?", "informal"),
        (f"Règle : `{var}` débute à {value}. Lorsque `{var}` atteint "
         f"au moins {seuil}, on lui ajoute {bonus} et l'on affiche "
         f"« {oui} » ; dans le cas contraire, on affiche « {non} » "
         f"sans rien ajouter. Dans les deux cas, la dernière ligne "
         f"est « {var}=<valeur finale> ».", "formal"),
        (f"{var}={value} ; seuil {seuil} ; bonus {bonus} si atteint "
         f"(« {oui} »), sinon « {non} » ; puis « {var}=<…> ».",
         "spec_list"),
        (f"Est-ce que `{var}`, qui vaut {value}, franchit le seuil "
         f"de {seuil} ? Si oui, ajoute {bonus} et affiche « {oui} » ; "
         f"si non, affiche « {non} ». Termine par « {var}=<…> ».",
         "question"),
    ])
    code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                 f"    {var} = {var} + {bonus}\n    ! \"{oui}\"\n"
                 f"|| ->\n    ! \"{non}\"\n! \"{var}={{{var}}}\"")
    return [_cand("paraphrase_varied", "paraphrase_threshold_bonus",
                  prompt, code, [verdict, f"{var}={final}"],
                  formulation="paraphrase", register=register, rng=rng,
                  skeleton="para_threshold_bonus",
                  variant_params={"var": var, "value": value,
                                  "threshold": seuil, "bonus": bonus,
                                  "label_oui": oui, "label_non": non},
                  copied_values=[var, str(value), str(seuil),
                                 str(bonus), oui, non])]


def _para_string_ops(rng):
    person = rng.choice(_PEOPLE)
    word = rng.choice(_WORDS)
    k = rng.randint(2, 4)
    prompt, register = rng.choice([
        (f"{person} a le mot « {word} », affiche « {person} : "
         f"<MAJ> début=<{k} premières lettres> (<longueur>) » stp",
         "informal"),
        (f"Le mot retenu par {person} est « {word} ». Veuillez "
         f"afficher, sur une seule ligne, « {person} : <mot en "
         f"majuscules> début=<{k} premières lettres> "
         f"(<longueur>) ».", "formal"),
        (f"Mot : {word} ({person}). Sortie : « {person} : <MAJ> "
         f"début=<{k} lettres> (<n>) ».", "spec_list"),
        (f"Que donne « {word} » en majuscules, avec ses {k} "
         f"premières lettres et sa longueur ? Format : "
         f"« {person} : <MAJ> début=<…> (<longueur>) ».", "question"),
    ])
    code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                 f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                 f"STR.LEN mot -> taille\n"
                 f"! \"{person} : {{maj}} debut={{debut}} "
                 f"({{taille}})\"")
    # La consigne écrit « début= », le code aussi : aligner les deux.
    code = code.replace("debut={debut}", "début={debut}")
    return [_cand("paraphrase_varied", "paraphrase_string_ops", prompt,
                  code,
                  [f"{person} : {word.upper()} début={word[:k]} "
                   f"({len(word)})"],
                  formulation="paraphrase", register=register, rng=rng,
                  skeleton="para_word_ops",
                  variant_params={"person": person, "word": word,
                                  "slice": k},
                  copied_values=[person, word, str(k)])]


def _para_function_calls(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 14), rng.randint(1, 70)
    args = rng.sample(range(2, 90), 2)
    prompt, register = rng.choice([
        (f"crée {fn} (n*{k}+{c}), appelle-la avec {args[0]} puis "
         f"{args[1]}, affiche « {fn}(<x>)=<r> » à chaque fois",
         "informal"),
        (f"Définissez une fonction nommée `{fn}` qui, à n, associe "
         f"n * {k} + {c}. Appelez-la successivement avec {args[0]} "
         f"et {args[1]}, en affichant après chaque appel une ligne "
         f"« {fn}(<argument>)=<résultat> ».", "formal"),
        (f"{fn}(n) = n*{k}+{c} ; appels : {args[0]}, {args[1]} ; "
         f"sortie « {fn}(<x>)=<r> » par appel.", "spec_list"),
        (f"Que vaut `{fn}` en {args[0]}, puis en {args[1]}, si "
         f"`{fn}` transforme n en n * {k} + {c} ? Une ligne "
         f"« {fn}(<x>)=<r> » par appel, dans l'ordre.", "question"),
    ])
    lines = [f"DEF {fn}(n) ->", f"    _retour = n * {k} + {c}"]
    expected = []
    for idx, arg in enumerate(args, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f"! \"{fn}({arg})={{r{idx}}}\"")
        expected.append(f"{fn}({arg})={arg * k + c}")
    return [_cand("paraphrase_varied", "paraphrase_function_calls",
                  prompt, _prog("\n".join(lines)), expected,
                  formulation="paraphrase", register=register, rng=rng,
                  skeleton="para_def_two_calls",
                  variant_params={"function": fn, "k": k, "c": c,
                                  "args": args},
                  copied_values=[fn, str(k), str(c)]
                  + [str(a) for a in args])]


def _para_while_drain(rng):
    var = rng.choice(_VARS_ASCII)
    depart = rng.randint(30, 220)
    pas = rng.randint(3, 25)
    # Trace calculée indépendamment : retraits tant que > 0.
    values, current = [], depart
    while current > 0:
        current -= pas
        values.append(current)
    prompt, register = rng.choice([
        (f"{var}={depart}, enlève {pas} tant que c'est > 0, "
         f"affiche « {var}=<…> » à chaque retrait", "informal"),
        (f"Partant de `{var}` = {depart}, soustrayez {pas} de "
         f"`{var}` de façon répétée tant que `{var}` reste "
         f"strictement positif, en affichant « {var}=<valeur> » "
         f"après chaque soustraction.", "formal"),
        (f"{var} : {depart} → -{pas} tant que > 0 ; trace "
         f"« {var}=<…> » par pas.", "spec_list"),
        (f"On vide `{var}` ({depart}) par retraits de {pas} : "
         f"affiche « {var}=<…> » après chaque retrait, jusqu'à "
         f"passer à zéro ou en dessous.", "neutral"),
    ])
    code = _prog(f"{var} = {depart}\n%% {var} > 0 ->\n"
                 f"    {var} = {var} - {pas}\n"
                 f"    ! \"{var}={{{var}}}\"")
    return [_cand("paraphrase_varied", "paraphrase_while_drain", prompt,
                  code, [f"{var}={v}" for v in values],
                  formulation="paraphrase", register=register, rng=rng,
                  skeleton="para_while_drain",
                  variant_params={"var": var, "start": depart,
                                  "step": pas},
                  copied_values=[var, str(depart), str(pas)])]


# ---------------------------------------------------------------------------
# instruction_first_copying : l'essentiel (valeurs, nom, format, tableau)
# est en tête de consigne ; la règle vient après.
# ---------------------------------------------------------------------------

def _first_values_arithmetic(rng):
    var = rng.choice(_VARS)
    label = rng.choice(["registre du matin", "compte de la grange",
                        "ardoise du quai", "carnet de bord",
                        "relevé du cellier", "journal de la vigie"])
    depart, ajout = rng.randint(15, 380), rng.randint(3, 120)
    distracteurs = rng.sample(range(600, 1000), 2)
    prompt, register = rng.choice([
        (f"{depart} puis +{ajout}, dans `{var}`. Affiche "
         f"« {label} : {var}=<total> ». (Les nombres "
         f"{distracteurs[0]} et {distracteurs[1]} traînent dans le "
         f"carnet, ils ne servent pas.)", "neutral"),
        (f"Valeurs : {depart}, {ajout}. Variable : `{var}`. "
         f"Sortie : « {label} : {var}=<somme> ». Ignore "
         f"{distracteurs[0]} et {distracteurs[1]}.", "spec_list"),
    ])
    code = _prog(f"{var} = {depart} + {ajout}\n"
                 f"! \"{label} : {var}={{{var}}}\"")
    return [_cand("instruction_first_copying", "values_first_arithmetic",
                  prompt, code,
                  [f"{label} : {var}={depart + ajout}"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_two_values_label",
                  variant_params={"var": var, "label": label,
                                  "start": depart, "add": ajout,
                                  "distractors": distracteurs},
                  copied_values=[var, label, str(depart), str(ajout)],
                  forbidden_values=[str(d) for d in distracteurs])]


def _first_format_label(rng):
    person = rng.choice(_PEOPLE)
    var = rng.choice(_VARS)
    value, bonus = rng.randint(10, 420), rng.randint(2, 90)
    prompt, register = rng.choice([
        (f"« {person} — {var}=<total> » : voilà la ligne à produire. "
         f"Pour la remplir, `{var}` part de {value} et reçoit "
         f"{bonus} de plus.", "neutral"),
        (f"Format imposé : « {person} — {var}=<…> ». Données : "
         f"{var} = {value} + {bonus}.", "spec_list"),
        (f"La sortie doit ressembler à « {person} — {var}=<nombre> ». "
         f"Le nombre, c'est {value} augmenté de {bonus}, rangé dans "
         f"`{var}`.", "neutral"),
    ])
    code = _prog(f"{var} = {value} + {bonus}\n"
                 f"! \"{person} — {var}={{{var}}}\"")
    return [_cand("instruction_first_copying", "format_first_label",
                  prompt, code, [f"{person} — {var}={value + bonus}"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_format_person_var",
                  variant_params={"person": person, "var": var,
                                  "value": value, "bonus": bonus},
                  copied_values=[person, var, str(value), str(bonus)])]


def _first_name_function(rng):
    fn, distractor = _fn_names(rng, 2)
    k, c = rng.randint(2, 15), rng.randint(1, 75)
    args = rng.sample(range(2, 85), 2)
    prompt, register = rng.choice([
        (f"`{fn}` — retiens ce nom, c'est lui qu'il faut dans le "
         f"`DEF` et les `CALL` (pas `{distractor}`). Elle renvoie "
         f"n * {k} - {c}. Appels : {args[0]}, puis {args[1]}. "
         f"Affiche « {fn} : <r1> / <r2> ».", "neutral"),
        (f"Nom de la fonction : {fn}. Formule : n*{k}-{c}. "
         f"Arguments, dans l'ordre : {args[0]}, {args[1]}. Sortie : "
         f"« {fn} : <r1> / <r2> ». N'utilise pas {distractor}.",
         "spec_list"),
    ])
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} - {c}\n"
                 f"CALL {fn}({args[0]}) -> premier\n"
                 f"CALL {fn}({args[1]}) -> second\n"
                 f"! \"{fn} : {{premier}} / {{second}}\"")
    return [_cand("instruction_first_copying", "name_first_function",
                  prompt, code,
                  [f"{fn} : {args[0] * k - c} / {args[1] * k - c}"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_function_name_args",
                  variant_params={"function": fn,
                                  "distractor": distractor, "k": k,
                                  "c": c, "args": args},
                  copied_values=[fn, str(k), str(c)]
                  + [str(a) for a in args],
                  forbidden_values=[distractor])]


def _first_array_order(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 420), rng.randint(4, 6))
    liste = ", ".join(map(str, vals))
    prompt, register = rng.choice([
        (f"{liste} — dans cet ordre, dans le tableau `{nom}`. "
         f"Ensuite seulement : affiche « premier=<premier> "
         f"dernier=<dernier> somme=<somme> ».", "neutral"),
        (f"Valeurs imposées : {liste}. Tableau : `{nom}`. "
         f"À afficher : premier, dernier et somme, sur une ligne "
         f"« premier=… dernier=… somme=… ».", "spec_list"),
    ])
    code = _prog(
        f"TAB {nom} = {liste}\nTAB.LEN {nom} -> n\n"
        f"TAB.GET {nom} -> 0 -> premier\n"
        f"TAB.GET {nom} -> {len(vals) - 1} -> dernier\n"
        f"i = 0\nsomme = 0\n%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n    somme = somme + v\n"
        f"    i = i + 1\n"
        f"! \"premier={{premier}} dernier={{dernier}} "
        f"somme={{somme}}\"")
    return [_cand("instruction_first_copying", "array_first_order",
                  prompt, code,
                  [f"premier={vals[0]} dernier={vals[-1]} "
                   f"somme={sum(vals)}"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_array_values_order",
                  variant_params={"array": nom, "values": vals},
                  copied_values=[nom] + [str(v) for v in vals])]


def _first_rule_then_correction(rng):
    var = rng.choice(_VARS)
    ancien = rng.randint(600, 999)
    depart = rng.randint(5, 220)
    pas, count = rng.randint(2, 22), rng.randint(3, 8)
    prompt, register = rng.choice([
        (f"Règle d'abord : {count} tours, +{pas} par tour, puis "
         f"« {var} final=<…> ». Valeur de départ : finalement "
         f"{depart}, pas {ancien} comme noté au début.", "neutral"),
        (f"À faire : ajouter {pas} à `{var}`, {count} fois, "
         f"afficher « {var} final=<valeur> ». Correction : `{var}` "
         f"démarre à {depart} (oublie {ancien}).", "spec_list"),
    ])
    code = _prog(f"{var} = {depart}\n% {count} ->\n"
                 f"    {var} = {var} + {pas}\n"
                 f"! \"{var} final={{{var}}}\"")
    return [_cand("instruction_first_copying",
                  "rule_first_late_correction", prompt, code,
                  [f"{var} final={depart + pas * count}"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_rule_corrected_start",
                  variant_params={"var": var, "old_value": ancien,
                                  "start": depart, "step": pas,
                                  "count": count},
                  copied_values=[var, str(depart), str(pas),
                                 str(count)],
                  forbidden_values=[str(ancien)])]


def _first_word_slice(rng):
    word, distractor = rng.sample(_WORDS, 2)
    person = rng.choice(_PEOPLE)
    k = rng.randint(2, 4)
    prompt, register = rng.choice([
        (f"« {word} » : c'est le mot de {person} (pas "
         f"« {distractor} »). Affiche « {person} : <MAJ> / "
         f"début=<{k} premières lettres> / <longueur> lettres ».",
         "neutral"),
        (f"Mot : {word}. Personne : {person}. Sortie : "
         f"« {person} : <majuscules> / début=<{k} lettres> / "
         f"<longueur> lettres ». Ignore « {distractor} ».",
         "spec_list"),
    ])
    code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                 f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                 f"STR.LEN mot -> taille\n"
                 f"! \"{person} : {{maj}} / début={{debut}} / "
                 f"{{taille}} lettres\"")
    return [_cand("instruction_first_copying", "word_first_slice",
                  prompt, code,
                  [f"{person} : {word.upper()} / début={word[:k]} / "
                   f"{len(word)} lettres"],
                  formulation="instruction_first", register=register,
                  rng=rng, skeleton="first_word_person_ops",
                  variant_params={"person": person, "word": word,
                                  "distractor": distractor, "slice": k},
                  copied_values=[person, word, str(k)],
                  forbidden_values=[distractor])]


# ---------------------------------------------------------------------------
# minimal_exact_trace : programmes minimaux, trace spécifiée ligne par
# ligne (forme et ordre), ni ligne en trop ni ligne manquante.
# ---------------------------------------------------------------------------

def _minimal_two_prints(rng):
    var_a, var_b = rng.sample(_VARS, 2)
    value_a, value_b = rng.randint(2, 350), rng.randint(2, 350)
    prompt = (f"{var_a}={value_a}, {var_b}={value_b}. Exactement deux "
              f"lignes, dans cet ordre : « {var_a}=<…> » puis "
              f"« {var_b}=<…> ». Rien d'autre.")
    code = _prog(f"{var_a} = {value_a}\n{var_b} = {value_b}\n"
                 f"! \"{var_a}={{{var_a}}}\"\n"
                 f"! \"{var_b}={{{var_b}}}\"")
    return [_cand("minimal_exact_trace", "minimal_two_lines", prompt,
                  code, [f"{var_a}={value_a}", f"{var_b}={value_b}"],
                  formulation="minimal_trace", register="terse",
                  rng=rng, skeleton="minimal_two_prints",
                  variant_params={"var_a": var_a, "var_b": var_b,
                                  "value_a": value_a,
                                  "value_b": value_b},
                  copied_values=[var_a, var_b, str(value_a),
                                 str(value_b)])]


def _minimal_loop_lines(rng):
    var = rng.choice(_VARS)
    depart, step, count = (rng.randint(0, 150), rng.randint(2, 25),
                           rng.randint(3, 5))
    prompt = (f"`{var}` démarre à {depart}. {count} lignes "
              f"exactement : à chaque tour, ajoute {step} puis "
              f"affiche « {var}=<…> ». Pas de ligne finale en plus.")
    code = _prog(f"{var} = {depart}\n% {count} ->\n"
                 f"    {var} = {var} + {step}\n"
                 f"    ! \"{var}={{{var}}}\"")
    trace = [f"{var}={depart + step * i}" for i in range(1, count + 1)]
    return [_cand("minimal_exact_trace", "minimal_loop_trace", prompt,
                  code, trace, formulation="minimal_trace",
                  register="neutral", rng=rng,
                  skeleton="minimal_repeat_trace",
                  variant_params={"var": var, "start": depart,
                                  "step": step, "count": count},
                  copied_values=[var, str(depart), str(step),
                                 str(count)])]


def _minimal_if_else(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(30, 380)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 80)
    oui, non = rng.choice(_LABEL_PAIRS)
    prompt = (f"Une seule ligne de sortie. `{var}` vaut {value} : "
              f"« {oui} : <{var}> » si `{var}` ≥ {seuil}, sinon "
              f"« {non} : <{var}> ».")
    code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                 f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                 f"    ! \"{non} : {{{var}}}\"")
    verdict = oui if value >= seuil else non
    return [_cand("minimal_exact_trace", "minimal_if_else_one_line",
                  prompt, code, [f"{verdict} : {value}"],
                  formulation="minimal_trace", register="neutral",
                  rng=rng, skeleton="minimal_threshold_line",
                  variant_params={"var": var, "value": value,
                                  "threshold": seuil, "label_oui": oui,
                                  "label_non": non},
                  copied_values=[var, str(value), str(seuil), oui, non])]


def _minimal_string_line(rng):
    # Trois opérations possibles sur un mot (majuscules, longueur,
    # début) : programme minimal, espace de paramètres suffisant.
    word = rng.choice(_WORDS)
    mode = rng.choice(["upper", "length", "slice"])
    # Préfixe personne optionnel : double l'espace de codes uniques.
    person = rng.choice(_PEOPLE) if rng.random() < 0.5 else ""
    prefix = f"{person} : " if person else ""
    qui = f" pour {person}" if person else ""
    if mode == "upper":
        prompt, register = rng.choice([
            (f"Une ligne : « {prefix}<{word} en majuscules> », "
             f"rien d'autre.", "terse"),
            (f"Affiche uniquement « {word} » en majuscules{qui}, "
             f"sur une seule ligne"
             + (f", préfixée « {person} : »." if person else "."),
             "neutral"),
        ])
        code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                     f"! \"{prefix}{{maj}}\"")
        expected = [prefix + word.upper()]
        copied = [word] + ([person] if person else [])
        params = {"word": word, "mode": mode, "person": person}
    elif mode == "length":
        prompt, register = rng.choice([
            (f"Une ligne : « {prefix}{word} : <longueur> lettres ».",
             "terse"),
            (f"Affiche uniquement « {prefix}{word} : <n> lettres ».",
             "neutral"),
        ])
        code = _prog(f"mot = \"{word}\"\nSTR.LEN mot -> taille\n"
                     f"! \"{prefix}{word} : {{taille}} lettres\"")
        expected = [f"{prefix}{word} : {len(word)} lettres"]
        copied = [word] + ([person] if person else [])
        params = {"word": word, "mode": mode, "person": person}
    else:
        k = rng.randint(2, 4)
        prompt, register = rng.choice([
            (f"Une ligne : « {prefix}début=<{k} premières lettres "
             f"de {word}> ».", "terse"),
            (f"Affiche uniquement les {k} premières lettres de "
             f"« {word} »{qui}, sous la forme "
             f"« {prefix}début=<…> ».", "neutral"),
        ])
        code = _prog(f"mot = \"{word}\"\n"
                     f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                     f"! \"{prefix}début={{debut}}\"")
        expected = [f"{prefix}début={word[:k]}"]
        copied = [word, str(k)] + ([person] if person else [])
        params = {"word": word, "mode": mode, "slice": k,
                  "person": person}
    return [_cand("minimal_exact_trace", "minimal_string_one_line",
                  prompt, code, expected,
                  formulation="minimal_trace", register=register,
                  rng=rng, skeleton="minimal_string_op",
                  variant_params=params, copied_values=copied)]


def _minimal_array_first_last(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 380), rng.randint(3, 5))
    prompt = (f"Tableau `{nom}` = {', '.join(map(str, vals))}. "
              f"Deux lignes : « premier=<…> » puis « dernier=<…> ».")
    code = _prog(f"TAB {nom} = {', '.join(map(str, vals))}\n"
                 f"TAB.GET {nom} -> 0 -> premier\n"
                 f"TAB.GET {nom} -> {len(vals) - 1} -> dernier\n"
                 f"! \"premier={{premier}}\"\n"
                 f"! \"dernier={{dernier}}\"")
    return [_cand("minimal_exact_trace", "minimal_array_two_lines",
                  prompt, code,
                  [f"premier={vals[0]}", f"dernier={vals[-1]}"],
                  formulation="minimal_trace", register="terse",
                  rng=rng, skeleton="minimal_first_last",
                  variant_params={"array": nom, "values": vals},
                  copied_values=[nom] + [str(v) for v in vals])]


def _minimal_countdown(rng):
    # Bornes et sens variables : sinon quelques consignes uniques
    # seulement, vite épuisées par la déduplication.
    bas = rng.randint(1, 60)
    haut = bas + rng.randint(2, 10)
    count = haut - bas + 1
    if rng.random() < 0.5:
        prompt, register = rng.choice([
            (f"Exactement {count} lignes : {haut}, {haut - 1}, …, "
             f"{bas}. Rien après le {bas}.", "terse"),
            (f"Affiche {haut} puis en descendant jusqu'à {bas}, un "
             f"nombre par ligne, et arrête-toi là.", "neutral"),
        ])
        code = _prog(f"i = {haut}\n%% i >= {bas} ->\n"
                     f"    ! \"{{i}}\"\n    i = i - 1")
        trace = [str(i) for i in range(haut, bas - 1, -1)]
        sens = "descendant"
    else:
        prompt, register = rng.choice([
            (f"Exactement {count} lignes : {bas}, {bas + 1}, …, "
             f"{haut}. Rien après le {haut}.", "terse"),
            (f"Affiche {bas} puis en montant jusqu'à {haut}, un "
             f"nombre par ligne, et arrête-toi là.", "neutral"),
        ])
        code = _prog(f"i = {bas}\n%% i <= {haut} ->\n"
                     f"    ! \"{{i}}\"\n    i = i + 1")
        trace = [str(i) for i in range(bas, haut + 1)]
        sens = "montant"
    return [_cand("minimal_exact_trace", "minimal_countdown_lines",
                  prompt, code, trace,
                  formulation="minimal_trace", register=register,
                  rng=rng, skeleton="minimal_countdown",
                  variant_params={"low": bas, "high": haut,
                                  "direction": sens},
                  copied_values=[str(bas), str(haut)])]


# ---------------------------------------------------------------------------
# anti_regurgitation_contrastive : même surface de consigne dans tout le
# groupe, un seul élément change. La formulation est figée dans le
# groupe (pas de variation de style) : seule la lecture de cet élément
# distingue les variantes.
# ---------------------------------------------------------------------------

def _anti_value_flip(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(40, 400)
    oui, non = rng.choice(_LABEL_PAIRS)
    values = [seuil - rng.randint(1, 60), seuil + rng.randint(0, 60)]
    if rng.random() < 0.5:
        values.reverse()
    group = []
    for value in values:
        code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                     f"    ! \"{oui} : {{{var}}}\"\n|| ->\n"
                     f"    ! \"{non} : {{{var}}}\"")
        verdict = oui if value >= seuil else non
        group.append(_cand(
            "anti_regurgitation_contrastive", "same_shape_value_flip",
            f"{var}={value}, seuil {seuil} : « {oui} : <{var}> » si "
            f"≥, sinon « {non} : <{var}> ».",
            code, [f"{verdict} : {value}"],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_threshold_value",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _anti_operator(rng):
    var = rng.choice(_VARS)
    a, b = rng.randint(15, 190), rng.randint(3, 65)
    formes = [("+", a + b), ("*", a * b), ("-", a - b)]
    rng.shuffle(formes)
    group = []
    for op, result in formes:
        code = _prog(f"{var} = {a} {op} {b}\n! \"{var}={{{var}}}\"")
        group.append(_cand(
            "anti_regurgitation_contrastive", "same_shape_operator",
            f"`{var}` = {a} {op} {b}. Affiche `{var}=<résultat>`.",
            code, [f"{var}={result}"],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_binary_operator",
            variant_params={"var": var, "a": a, "b": b, "operator": op},
            copied_values=[var, str(a), str(b)]))
    return group


def _anti_label_swap(rng):
    var = rng.choice(_VARS)
    seuil = rng.randint(40, 400)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 80)
    label_a, label_b = rng.choice(_LABEL_PAIRS)
    group = []
    for oui, non in ((label_a, label_b), (label_b, label_a)):
        code = _prog(f"{var} = {value}\n~ {var} >= {seuil} ->\n"
                     f"    ! \"{oui} ({{{var}}})\"\n|| ->\n"
                     f"    ! \"{non} ({{{var}}})\"")
        verdict = oui if value >= seuil else non
        group.append(_cand(
            "anti_regurgitation_contrastive", "same_shape_label_swap",
            f"{var}={value} ; ≥ {seuil} → « {oui} (<{var}>) », "
            f"sinon « {non} (<{var}>) ». Affiche la bonne ligne.",
            code, [f"{verdict} ({value})"],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_threshold_labels",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _anti_update_target(rng):
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 320) for _ in names]
    delta = rng.randint(2, 70)
    initial = [f"{name} = {value}" for name, value in zip(names, values)]
    etat = ", ".join(f"{name}={value}"
                     for name, value in zip(names, values))
    group = []
    for idx, target in enumerate(names):
        final = list(values)
        final[idx] += delta
        code = _prog("\n".join(
            initial + [f"{target} = {target} + {delta}",
                       _print_vars(names)]))
        original = _prog("\n".join(initial + [_print_vars(names)]))
        group.append(_cand(
            "anti_regurgitation_contrastive",
            "same_shape_update_target",
            f"État : {etat}. Ajoute {delta} à `{target}` seulement, "
            f"puis affiche « "
            f"{' '.join('%s=<%s>' % (n, n) for n in names)} ».",
            code,
            [" ".join("%s=%d" % pair for pair in zip(names, final))],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_update_one_of_three",
            variant_params={"names": names, "initial": values,
                            "target": target, "delta": delta},
            copied_values=names + [str(v) for v in values]
            + [str(delta)],
            untouched_names=[n for n in names if n != target],
            preserve_lines=initial, original_code=original))
    return group


def _anti_loop_direction(rng):
    var = rng.choice(_VARS)
    depart = rng.randint(60, 220)
    step, count = rng.randint(2, 25), rng.randint(3, 7)
    group = []
    for signe, mot in (("+", "monte"), ("-", "descend")):
        code = _prog(f"{var} = {depart}\n% {count} ->\n"
                     f"    {var} = {var} {signe} {step}\n"
                     f"    ! \"{var}={{{var}}}\"")
        delta = step if signe == "+" else -step
        trace = [f"{var}={depart + delta * i}"
                 for i in range(1, count + 1)]
        group.append(_cand(
            "anti_regurgitation_contrastive",
            "same_shape_loop_direction",
            f"`{var}` part de {depart} et {mot} de {step} par tour, "
            f"{count} tours, affiche « {var}=<…> » à chaque tour.",
            code, trace,
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_loop_direction",
            variant_params={"var": var, "start": depart, "step": step,
                            "count": count, "direction": mot},
            copied_values=[var, str(depart), str(step), str(count)]))
    return group


def _anti_function_name(rng):
    k, c, arg = rng.randint(2, 14), rng.randint(1, 70), rng.randint(2, 70)
    group = []
    for fn in _fn_names(rng, 3):
        code = _prog(f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
                     f"CALL {fn}({arg}) -> r\n"
                     f"! \"{fn}({arg})={{r}}\"")
        group.append(_cand(
            "anti_regurgitation_contrastive",
            "same_shape_function_name",
            f"DEF {fn}(n) = n*{k}+{c}. Affiche « {fn}({arg})=<r> ».",
            code, [f"{fn}({arg})={arg * k + c}"],
            formulation="contrastive_surface", register="fragment",
            rng=rng, skeleton="anti_function_name",
            variant_params={"function": fn, "k": k, "c": c,
                            "arg": arg},
            copied_values=[fn, str(k), str(c), str(arg)]))
    return group


def _anti_array_order(rng):
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 400), rng.randint(4, 5))
    group = []
    for ordered in (vals, list(reversed(vals))):
        code = _prog(
            f"TAB {nom} = {', '.join(map(str, ordered))}\n"
            f"TAB.GET {nom} -> 0 -> premier\n"
            f"TAB.GET {nom} -> {len(ordered) - 1} -> dernier\n"
            f"! \"premier={{premier}} dernier={{dernier}}\"")
        group.append(_cand(
            "anti_regurgitation_contrastive", "same_shape_array_order",
            f"Tableau {nom} = {', '.join(map(str, ordered))}. "
            f"Affiche « premier=<…> dernier=<…> ».",
            code, [f"premier={ordered[0]} dernier={ordered[-1]}"],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_array_order",
            variant_params={"array": nom, "values": ordered},
            copied_values=[nom] + [str(v) for v in ordered]))
    return group


def _anti_word_person(rng):
    people = rng.sample(_PEOPLE, 3)
    words = rng.sample(_WORDS, 3)
    k = rng.randint(2, 4)
    group = []
    for person, word in zip(people, words):
        code = _prog(f"mot = \"{word}\"\nSTR.UPPER mot -> maj\n"
                     f"STR.LEN mot -> taille\n"
                     f"STR.SLICE mot -> 0 -> {k} -> debut\n"
                     f"! \"{person} : {{maj}} ({{taille}}) "
                     f"début={{debut}}\"")
        group.append(_cand(
            "anti_regurgitation_contrastive", "same_shape_word_person",
            f"{person} a choisi « {word} ». Affiche « {person} : "
            f"<MAJ> (<longueur>) début=<{k} premières lettres> ».",
            code,
            [f"{person} : {word.upper()} ({len(word)}) "
             f"début={word[:k]}"],
            formulation="contrastive_surface", register="terse",
            rng=rng, skeleton="anti_word_person",
            variant_params={"person": person, "word": word,
                            "slice": k},
            copied_values=[person, word, str(k)]))
    return group


# ---------------------------------------------------------------------------
# state_and_composed : conservation d'état + une étape composée,
# consignes plus courtes qu'en v3 (état en une ligne quand possible).
# ---------------------------------------------------------------------------

def _state_comp_filter_preserve(rng):
    nom = rng.choice(_ARRAYS)
    temoin, mot_var = rng.sample(_VARS, 2)
    temoin_value = rng.randint(5, 300)
    mot = rng.choice(_WORDS)
    vals = rng.sample(range(2, 220), rng.randint(5, 6))
    seuil = rng.choice([30, 50, 75, 100, 125])
    retenus = [v for v in vals if v >= seuil]
    initial = [f"TAB {nom} = {', '.join(map(str, vals))}",
               f"{temoin} = {temoin_value}", f"mot = \"{mot}\""]
    code = _prog("\n".join(
        initial + [f"TAB.LEN {nom} -> n", "i = 0", "compteur = 0",
                   "somme = 0", "%% i < n ->",
                   f"    TAB.GET {nom} -> i -> v",
                   f"    ~ v >= {seuil} ->",
                   "        compteur = compteur + 1",
                   "        somme = somme + v",
                   "    i = i + 1",
                   f"! \"{{mot}} : retenus={{compteur}} "
                   f"somme={{somme}} {temoin}={{{temoin}}}\""]))
    original = _prog("\n".join(
        initial + [f"! \"{{mot}} : {temoin}={{{temoin}}}\""]))
    prompt = (
        f"État de départ, à recopier tel quel :\n"
        + _block(_prog("\n".join(initial)))
        + f"\nParcours `{nom}` : compte les valeurs ≥ {seuil} et "
          f"leur somme, sans toucher à `{temoin}` ni à `mot`. "
          f"Affiche « <mot> : retenus=<compte> somme=<somme> "
          f"{temoin}=<{temoin}> ».")
    return [_cand("state_and_composed", "state_filter_preserve_witness",
                  prompt, code,
                  [f"{mot} : retenus={len(retenus)} "
                   f"somme={sum(retenus)} {temoin}={temoin_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_array_filter",
                  variant_params={"array": nom, "values": vals,
                                  "threshold": seuil,
                                  "witness": temoin, "word": mot},
                  copied_values=[nom, temoin, mot, str(temoin_value),
                                 str(seuil)] + [str(v) for v in vals],
                  untouched_names=[temoin, "mot"],
                  preserve_lines=initial, original_code=original)]


def _state_comp_function_loop(rng):
    fn = _fn_name(rng)
    var, temoin = rng.sample(_VARS_ASCII, 2)
    depart, temoin_value = rng.randint(0, 150), rng.randint(5, 300)
    step, count = rng.randint(2, 25), rng.randint(3, 7)
    mot = rng.choice(_WORDS)
    initial = [f"{var} = {depart}", f"{temoin} = {temoin_value}",
               f"mot = \"{mot}\""]
    code = _prog("\n".join(
        initial + [f"DEF {fn}(n) ->", f"    _retour = n + {step}",
                   f"% {count} ->",
                   f"    CALL {fn}({var}) -> {var}",
                   f"! \"{{mot}} : {var}={{{var}}} "
                   f"{temoin}={{{temoin}}}\""]))
    original = _prog("\n".join(
        initial + [f"! \"{{mot}} : {var}={{{var}}} "
                   f"{temoin}={{{temoin}}}\""]))
    prompt = (
        f"Départ : {var}={depart}, {temoin}={temoin_value}, "
        f"mot=\"{mot}\" (recopie ces trois lignes telles quelles). "
        f"Définis `{fn}` (n + {step}), applique-la {count} fois à "
        f"`{var}` dans une boucle, sans toucher à `{temoin}` ni à "
        f"`mot`. Affiche « <mot> : {var}=<{var}> "
        f"{temoin}=<{temoin}> ».")
    return [_cand("state_and_composed", "state_function_loop_preserve",
                  prompt, code,
                  [f"{mot} : {var}={depart + step * count} "
                   f"{temoin}={temoin_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_function_loop",
                  variant_params={"function": fn, "var": var,
                                  "witness": temoin, "start": depart,
                                  "step": step, "count": count,
                                  "word": mot},
                  copied_values=[fn, var, temoin, mot, str(depart),
                                 str(temoin_value), str(step),
                                 str(count)],
                  untouched_names=[temoin, "mot"],
                  preserve_lines=initial, original_code=original)]


def _state_comp_conditional_report(rng):
    cond, target, keep = rng.sample(_VARS, 3)
    seuil = rng.randint(50, 400)
    cond_value = seuil + rng.choice([-1, 1]) * rng.randint(0, 100)
    target_value, keep_value = rng.randint(10, 300), rng.randint(10, 300)
    bonus, malus = rng.randint(2, 60), rng.randint(2, 60)
    oui, non = rng.choice(_LABEL_PAIRS)
    initial = [f"{cond} = {cond_value}", f"{target} = {target_value}",
               f"{keep} = {keep_value}"]
    atteint = cond_value >= seuil
    final_target = target_value + bonus if atteint \
        else target_value - malus
    code = _prog("\n".join(
        initial + [f"~ {cond} >= {seuil} ->",
                   f"    {target} = {target} + {bonus}",
                   f"    ! \"{oui}\"",
                   "|| ->",
                   f"    {target} = {target} - {malus}",
                   f"    ! \"{non}\"",
                   _print_vars([cond, target, keep])]))
    original = _prog("\n".join(initial + [_print_vars(
        [cond, target, keep])]))
    prompt = (
        f"État : {cond}={cond_value}, {target}={target_value}, "
        f"{keep}={keep_value} (à recopier tel quel). Si `{cond}` "
        f"≥ {seuil} : `{target}` += {bonus} et affiche « {oui} » ; "
        f"sinon `{target}` -= {malus} et affiche « {non} ». "
        f"`{cond}` et `{keep}` ne bougent jamais. Termine par "
        f"« {cond}=<{cond}> {target}=<{target}> {keep}=<{keep}> ».")
    return [_cand("state_and_composed",
                  "state_conditional_update_report", prompt, code,
                  [oui if atteint else non,
                   f"{cond}={cond_value} {target}={final_target} "
                   f"{keep}={keep_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_conditional",
                  variant_params={"cond": cond, "target": target,
                                  "keep": keep, "threshold": seuil,
                                  "cond_value": cond_value,
                                  "bonus": bonus, "malus": malus,
                                  "label_oui": oui, "label_non": non},
                  copied_values=[cond, target, keep, str(cond_value),
                                 str(target_value), str(keep_value),
                                 str(seuil), str(bonus), str(malus),
                                 oui, non],
                  untouched_names=[cond, keep],
                  preserve_lines=initial, original_code=original)]


def _state_comp_push_filter(rng):
    nom = rng.choice(_ARRAYS)
    temoin = rng.choice(_VARS)
    temoin_value = rng.randint(5, 300)
    vals = rng.sample(range(2, 220), 4)
    ajout = rng.randint(2, 220)
    seuil = rng.choice([30, 50, 75, 100, 125])
    retenus = [v for v in vals + [ajout] if v >= seuil]
    initial = [f"TAB {nom} = {', '.join(map(str, vals))}",
               f"{temoin} = {temoin_value}"]
    code = _prog("\n".join(
        initial + [f"TAB.PUSH {nom} -> {ajout}",
                   f"TAB.LEN {nom} -> n", "i = 0", "compteur = 0",
                   "somme = 0", "%% i < n ->",
                   f"    TAB.GET {nom} -> i -> v",
                   f"    ~ v >= {seuil} ->",
                   "        compteur = compteur + 1",
                   "        somme = somme + v",
                   "    i = i + 1",
                   f"! \"retenus={{compteur}} somme={{somme}} "
                   f"{temoin}={{{temoin}}}\""]))
    original = _prog("\n".join(
        initial + [f"! \"{temoin}={{{temoin}}}\""]))
    prompt = (
        f"Départ, tel quel :\n" + _block(_prog("\n".join(initial)))
        + f"\nAjoute {ajout} à la fin de `{nom}` (`TAB.PUSH`), puis "
          f"compte les valeurs ≥ {seuil} et leur somme. `{temoin}` "
          f"ne change pas. Affiche « retenus=<compte> somme=<somme> "
          f"{temoin}=<{temoin}> ».")
    return [_cand("state_and_composed", "state_push_then_filter",
                  prompt, code,
                  [f"retenus={len(retenus)} somme={sum(retenus)} "
                   f"{temoin}={temoin_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_push_filter",
                  variant_params={"array": nom, "initial": vals,
                                  "append": ajout, "threshold": seuil,
                                  "witness": temoin},
                  copied_values=[nom, temoin, str(temoin_value),
                                 str(ajout), str(seuil)]
                  + [str(v) for v in vals],
                  untouched_names=[temoin],
                  preserve_lines=initial, original_code=original)]


def _state_comp_string_counter(rng):
    mot_a, mot_b = rng.sample(_WORDS, 2)
    temoin = rng.choice(_VARS)
    temoin_value = rng.randint(5, 300)
    count = rng.randint(2, 4)
    initial = [f"phrase = \"{mot_a}\"", f"{temoin} = {temoin_value}"]
    phrase = mot_a + (" " + mot_b) * count
    code = _prog("\n".join(
        initial + [f"% {count} ->",
                   f"    phrase = phrase + \" {mot_b}\"",
                   "STR.LEN phrase -> longueur",
                   f"! \"{{phrase}} ({{longueur}}) "
                   f"{temoin}={{{temoin}}}\""]))
    original = _prog("\n".join(
        initial + ["STR.LEN phrase -> longueur",
                   f"! \"{{phrase}} ({{longueur}}) "
                   f"{temoin}={{{temoin}}}\""]))
    prompt = (
        f"Départ : phrase=\"{mot_a}\", {temoin}={temoin_value} "
        f"(recopie tel quel). Ajoute «  {mot_b} » à `phrase`, "
        f"{count} fois de suite, sans changer le début ni "
        f"`{temoin}`. Affiche « <phrase> (<longueur>) "
        f"{temoin}=<{temoin}> ».")
    return [_cand("state_and_composed", "state_string_repeat_append",
                  prompt, code,
                  [f"{phrase} ({len(phrase)}) "
                   f"{temoin}={temoin_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_string_loop",
                  variant_params={"word_a": mot_a, "word_b": mot_b,
                                  "witness": temoin, "count": count},
                  copied_values=[mot_a, mot_b, temoin,
                                 str(temoin_value), str(count)],
                  untouched_names=[temoin],
                  preserve_lines=initial, original_code=original)]


def _state_comp_grid_witness(rng):
    temoin = rng.choice(_VARS)
    temoin_value = rng.randint(5, 300)
    mot = rng.choice(_WORDS)
    lignes, colonnes = rng.randint(2, 5), rng.randint(2, 6)
    d = rng.choice([2, 3, 4, 5])
    cellules = [i * colonnes + j for i in range(lignes)
                for j in range(colonnes)]
    retenues = [c for c in cellules if c % d == 0]
    initial = [f"{temoin} = {temoin_value}", f"mot = \"{mot}\""]
    code = _prog("\n".join(
        initial + ["compteur = 0", "somme = 0", "i = 0",
                   f"%% i < {lignes} ->", "    j = 0",
                   f"    %% j < {colonnes} ->",
                   f"        cellule = i * {colonnes} + j",
                   f"        ~ cellule % {d} == 0 ->",
                   "            compteur = compteur + 1",
                   "            somme = somme + cellule",
                   "        j = j + 1",
                   "    i = i + 1",
                   f"! \"{{mot}} : cellules={{compteur}} "
                   f"somme={{somme}} {temoin}={{{temoin}}}\""]))
    original = _prog("\n".join(
        initial + [f"! \"{{mot}} : {temoin}={{{temoin}}}\""]))
    prompt = (
        f"Départ : {temoin}={temoin_value}, mot=\"{mot}\" (tel "
        f"quel, intouchés ensuite). Grille de {lignes} lignes × "
        f"{colonnes} colonnes, cellule = i*{colonnes}+j : compte "
        f"les cellules divisibles par {d} et leur somme. Affiche "
        f"« <mot> : cellules=<compte> somme=<somme> "
        f"{temoin}=<{temoin}> ».")
    return [_cand("state_and_composed", "state_grid_count_preserve",
                  prompt, code,
                  [f"{mot} : cellules={len(retenues)} "
                   f"somme={sum(retenues)} {temoin}={temoin_value}"],
                  formulation="state_composed", register="neutral",
                  rng=rng, skeleton="state_comp_nested_grid",
                  variant_params={"witness": temoin, "word": mot,
                                  "rows": lignes, "cols": colonnes,
                                  "divisor": d},
                  copied_values=[temoin, mot, str(temoin_value),
                                 str(lignes), str(colonnes), str(d)],
                  untouched_names=[temoin, "mot"],
                  preserve_lines=initial, original_code=original)]


# ---------------------------------------------------------------------------
# def_call_short : cohérence DEF/CALL sous consignes courtes.
# ---------------------------------------------------------------------------

def _short_def_two_calls(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(2, 14), rng.randint(1, 70)
    args = rng.sample(range(2, 90), 3)
    prompt, register = rng.choice([
        (f"{fn}(n)=n*{k}+{c}. Appels {args[0]}, {args[1]}, "
         f"{args[2]} : « {fn}(<x>)=<r> » par appel, dans l'ordre.",
         "fragment"),
        (f"Définis `{fn}` (n * {k} + {c}), appelle-la avec "
         f"{args[0]}, {args[1]} puis {args[2]}, une ligne par appel.",
         "terse"),
    ])
    lines = [f"DEF {fn}(n) ->", f"    _retour = n * {k} + {c}"]
    expected = []
    for idx, arg in enumerate(args, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f"! \"{fn}({arg})={{r{idx}}}\"")
        expected.append(f"{fn}({arg})={arg * k + c}")
    return [_cand("def_call_short", "short_ordered_calls", prompt,
                  _prog("\n".join(lines)), expected,
                  formulation="def_call_short", register=register,
                  rng=rng, skeleton="short_def_three_calls",
                  variant_params={"function": fn, "k": k, "c": c,
                                  "args": args},
                  copied_values=[fn, str(k), str(c)]
                  + [str(a) for a in args])]


def _short_def_recursive(rng):
    fn = _fn_name(rng)
    mode = rng.choice(["sum", "product"])
    if mode == "sum":
        args = rng.sample(range(3, 16), 2)
        body_lines = ["    ~ n <= 1 ->", "        _retour = n",
                      "    || ->",
                      f"        CALL {fn}(n - 1) -> precedent",
                      "        _retour = n + precedent"]
        desc = "somme 1+…+n"
        results = [a * (a + 1) // 2 for a in args]
    else:
        args = rng.sample(range(3, 8), 2)
        body_lines = ["    ~ n <= 1 ->", "        _retour = 1",
                      "    || ->",
                      f"        CALL {fn}(n - 1) -> precedent",
                      "        _retour = n * precedent"]
        desc = "produit 1*…*n"
        results = []
        for a in args:
            produit = 1
            for i in range(2, a + 1):
                produit *= i
            results.append(produit)
    prompt, register = rng.choice([
        (f"`{fn}` récursive : {desc} (appel à `{fn}` avec n-1). "
         f"Affiche « {fn}({args[0]})=<r> {fn}({args[1]})=<r> ».",
         "terse"),
        (f"Fonction récursive {fn} = {desc}. {fn}({args[0]}) et "
         f"{fn}({args[1]}) sur une ligne « {fn}(<x>)=<r> "
         f"{fn}(<x>)=<r> ».", "fragment"),
    ])
    lines = [f"DEF {fn}(n) ->"] + body_lines + [
        f"CALL {fn}({args[0]}) -> premier",
        f"CALL {fn}({args[1]}) -> second",
        f"! \"{fn}({args[0]})={{premier}} {fn}({args[1]})={{second}}\""]
    return [_cand("def_call_short", "short_recursive", prompt,
                  _prog("\n".join(lines)),
                  [f"{fn}({args[0]})={results[0]} "
                   f"{fn}({args[1]})={results[1]}"],
                  formulation="def_call_short", register=register,
                  rng=rng, skeleton="short_def_recursive",
                  variant_params={"function": fn, "mode": mode,
                                  "args": args},
                  copied_values=[fn] + [str(a) for a in args])]


def _short_def_two_functions(rng):
    fn_a, fn_b = _fn_names(rng, 2)
    k, c = rng.randint(2, 12), rng.randint(1, 55)
    x, y = rng.sample(range(2, 70), 2)
    calls = [(fn_b, x, x * k), (fn_a, x, x + c), (fn_b, y, y * k),
             (fn_a, y, y + c)]
    prompt, register = rng.choice([
        (f"{fn_a}(n)=n+{c}, {fn_b}(n)=n*{k}. Appels dans l'ordre : "
         f"{fn_b}({x}), {fn_a}({x}), {fn_b}({y}), {fn_a}({y}). "
         f"« <nom>(<x>)=<r> » par appel.", "fragment"),
        (f"Deux fonctions : `{fn_a}` (+{c}) et `{fn_b}` (*{k}). "
         f"Appelle {fn_b}({x}), {fn_a}({x}), {fn_b}({y}), "
         f"{fn_a}({y}), une ligne par appel.", "terse"),
    ])
    lines = [f"DEF {fn_a}(n) ->", f"    _retour = n + {c}",
             f"DEF {fn_b}(n) ->", f"    _retour = n * {k}"]
    expected = []
    for idx, (fn, arg, result) in enumerate(calls, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f"! \"{fn}({arg})={{r{idx}}}\"")
        expected.append(f"{fn}({arg})={result}")
    return [_cand("def_call_short", "short_two_functions", prompt,
                  _prog("\n".join(lines)), expected,
                  formulation="def_call_short", register=register,
                  rng=rng, skeleton="short_two_functions",
                  variant_params={"function_a": fn_a,
                                  "function_b": fn_b, "k": k, "c": c,
                                  "x": x, "y": y},
                  copied_values=[fn_a, fn_b, str(k), str(c), str(x),
                                 str(y)])]


def _short_def_in_loop(rng):
    fn = _fn_name(rng)
    var = rng.choice(_VARS_ASCII)
    step, depart, count = (rng.randint(2, 25), rng.randint(0, 150),
                           rng.randint(3, 7))
    prompt, register = rng.choice([
        (f"{fn}(n)=n+{step} ; {var}={depart} ; {count} fois "
         f"`CALL {fn}({var}) -> {var}`, affiche « {var}=<…> » "
         f"à chaque tour.", "fragment"),
        (f"`{fn}` ajoute {step}. Pars de {var}={depart}, "
         f"applique `{fn}` {count} fois, trace « {var}=<…> ».",
         "terse"),
    ])
    code = _prog(f"DEF {fn}(n) ->\n    _retour = n + {step}\n"
                 f"{var} = {depart}\n% {count} ->\n"
                 f"    CALL {fn}({var}) -> {var}\n"
                 f"    ! \"{var}={{{var}}}\"")
    trace = [f"{var}={depart + step * i}" for i in range(1, count + 1)]
    return [_cand("def_call_short", "short_function_in_loop", prompt,
                  code, trace, formulation="def_call_short",
                  register=register, rng=rng,
                  skeleton="short_def_loop_apply",
                  variant_params={"function": fn, "var": var,
                                  "step": step, "start": depart,
                                  "count": count},
                  copied_values=[fn, var, str(step), str(depart),
                                 str(count)])]


def _short_def_string(rng):
    fn = _fn_name(rng)
    words = rng.sample(_WORDS, 2)
    mode = rng.choice(["upper", "length"])
    if mode == "upper":
        lines = [f"DEF {fn}(mot) ->", "    STR.UPPER mot -> maj",
                 "    _retour = maj"]
        desc = "mot en majuscules"
        results = [w.upper() for w in words]
    else:
        bonus = rng.randint(2, 30)
        lines = [f"DEF {fn}(mot) ->", "    STR.LEN mot -> taille",
                 f"    _retour = taille + {bonus}"]
        desc = f"longueur du mot + {bonus}"
        results = [str(len(w) + bonus) for w in words]
    prompt, register = rng.choice([
        (f"`{fn}`(mot) = {desc}. Appels : « {words[0]} » puis "
         f"« {words[1]} », « {fn}(<mot>)=<r> » par appel.", "fragment"),
        (f"Fonction `{fn}` : {desc}. {fn}(« {words[0]} ») puis "
         f"{fn}(« {words[1]} »), une ligne par appel.", "terse"),
    ])
    expected = []
    for idx, word in enumerate(words, start=1):
        lines.append(f"CALL {fn}(\"{word}\") -> r{idx}")
        lines.append(f"! \"{fn}({word})={{r{idx}}}\"")
        expected.append(f"{fn}({word})={results[idx - 1]}")
    return [_cand("def_call_short", "short_string_function", prompt,
                  _prog("\n".join(lines)), expected,
                  formulation="def_call_short", register=register,
                  rng=rng, skeleton="short_def_string",
                  variant_params={"function": fn, "mode": mode,
                                  "words": words},
                  copied_values=[fn] + words)]


def _short_def_two_args(rng):
    fn = _fn_name(rng)
    k, c = rng.randint(3, 12), rng.randint(1, 50)
    x, y = rng.sample(range(3, 70), 2)
    prompt, register = rng.choice([
        (f"{fn}(a, b)=a*{k}-b+{c}. {fn}({x}, {y}) puis "
         f"{fn}({y}, {x}) : « {fn}(<a>, <b>)=<r> » par appel.",
         "fragment"),
        (f"`{fn}` prend a puis b, renvoie a * {k} - b + {c}. "
         f"Appels ({x}, {y}) puis ({y}, {x}), une ligne par appel.",
         "terse"),
    ])
    code = _prog(f"DEF {fn}(a, b) ->\n    _retour = a * {k} - b + {c}\n"
                 f"CALL {fn}({x}, {y}) -> premier\n"
                 f"CALL {fn}({y}, {x}) -> second\n"
                 f"! \"{fn}({x}, {y})={{premier}}\"\n"
                 f"! \"{fn}({y}, {x})={{second}}\"")
    return [_cand("def_call_short", "short_two_args_order", prompt,
                  code,
                  [f"{fn}({x}, {y})={x * k - y + c}",
                   f"{fn}({y}, {x})={y * k - x + c}"],
                  formulation="def_call_short", register=register,
                  rng=rng, skeleton="short_def_two_args",
                  variant_params={"function": fn, "k": k, "c": c,
                                  "x": x, "y": y},
                  copied_values=[fn, str(k), str(c), str(x), str(y)])]


# ---------------------------------------------------------------------------
# Registre, quotas, génération atomique par groupe, split par groupe.
# ---------------------------------------------------------------------------

_BUILDERS: Dict[str, List[Callable]] = {
    "terse_prompts": [
        _terse_add_print, _terse_loop_trace, _terse_threshold,
        _terse_word_upper, _terse_array_sum, _terse_function,
        _terse_countdown, _terse_two_vars_order],
    "paraphrase_varied": [
        _para_accumulate, _para_filter_array, _para_threshold_bonus,
        _para_string_ops, _para_function_calls, _para_while_drain],
    "instruction_first_copying": [
        _first_values_arithmetic, _first_format_label,
        _first_name_function, _first_array_order,
        _first_rule_then_correction, _first_word_slice],
    "minimal_exact_trace": [
        _minimal_two_prints, _minimal_loop_lines, _minimal_if_else,
        _minimal_string_line, _minimal_array_first_last,
        _minimal_countdown],
    "anti_regurgitation_contrastive": [
        _anti_value_flip, _anti_operator, _anti_label_swap,
        _anti_update_target, _anti_loop_direction, _anti_function_name,
        _anti_array_order, _anti_word_person],
    "state_and_composed": [
        _state_comp_filter_preserve, _state_comp_function_loop,
        _state_comp_conditional_report, _state_comp_push_filter,
        _state_comp_string_counter, _state_comp_grid_witness],
    "def_call_short": [
        _short_def_two_calls, _short_def_recursive,
        _short_def_two_functions, _short_def_in_loop,
        _short_def_string, _short_def_two_args],
}
assert set(_BUILDERS) == set(QUOTAS)


def scaled_quotas(total: int) -> Dict[str, int]:
    """Quotas proportionnels aux quotas par défaut, somme exacte.

    Répartition déterministe au plus fort reste, comme en v3. Les
    quotas contrastifs comptent des exemples, pas des groupes ; la
    génération tronque le dernier groupe si nécessaire."""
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
    return quotas


def prompt_length_stats(records: List[dict]) -> dict:
    """Statistiques de longueur des consignes (caractères/mots/lignes).

    Sert à prouver le déplacement voulu par rapport à v3 (médiane
    ~340 caractères) : médiane globale, part de consignes ≤ 120 et
    ≤ 170 caractères, et médiane par catégorie."""
    if not records:
        return {"count": 0}
    lengths = sorted(r["prompt_chars"] for r in records)
    words = sorted(r["prompt_words"] for r in records)

    def _median(sorted_values):
        mid = len(sorted_values) // 2
        if len(sorted_values) % 2:
            return sorted_values[mid]
        return (sorted_values[mid - 1] + sorted_values[mid]) / 2

    by_category: Dict[str, List[int]] = {}
    for record in records:
        by_category.setdefault(record["category"], []).append(
            record["prompt_chars"])
    return {
        "count": len(records),
        "chars_min": lengths[0],
        "chars_median": _median(lengths),
        "chars_mean": round(sum(lengths) / len(lengths), 1),
        "chars_max": lengths[-1],
        "words_median": _median(words),
        "share_chars_le_120": round(
            sum(1 for n in lengths if n <= 120) / len(lengths), 4),
        "share_chars_le_170": round(
            sum(1 for n in lengths if n <= 170) / len(lengths), 4),
        "share_single_line": round(
            sum(1 for r in records if r["prompt_lines"] == 1)
            / len(records), 4),
        "chars_median_by_category": {
            category: _median(sorted(values))
            for category, values in sorted(by_category.items())},
    }


def _record(cand: CandidateV4, p_hash: str, c_hash: str,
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
        "generator_family": "train-v4/%s/%s" % (
            cand.category, cand.subcategory),
        "source": "synthetic:shion_data/synthetic_v4.py templates "
                  "(generator v4), execution-verified "
                  "(tree-walker + VM)",
        "license": "GPL-3.0 (repo license); synthetic template output",
        # Métadonnées de forme de consigne (nouveau en v4).
        "formulation": cand.formulation,
        "register": cand.register,
        "prompt_chars": len(prompt),
        "prompt_words": len(prompt.split()),
        "prompt_lines": prompt.count("\n") + 1,
        # Métadonnées de conditionnement / contraste (comme v3).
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
    """Génère le jeu v4 vérifié. Déterministe à graine donnée.

    Retourne (enregistrements JSONL, statistiques). Disjonction par
    empreintes vis-à-vis de l'évaluation PR #3 (consigne ou trace) et,
    en option, vis-à-vis d'un pool existant à combiner (empreintes de
    consigne/code, par exemple le JSONL v3). Tout rejet emporte le
    groupe contrastif entier. Les groupes acceptés sont mélangés
    atomiquement ; ``contrast_group`` permet un split qui ne les
    sépare jamais (voir ``group_aware_split``)."""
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
        "group_sizes": {},
        "by_category": {}, "by_subcategory": {},
        "by_formulation": {}, "by_register": {},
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
            # Dernier groupe éventuellement tronqué pour le compte
            # exact ; un groupe de 1 en fin de quota est un singleton
            # honnête (contrast_group=None), jamais une paire cassée.
            group = group[:quota - accepted]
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
            failed = [c for c in group if not _candidate_ok_v4(c)]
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
                group_id = "cg4-%06d" % group_counter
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
            size_key = str(len(group))
            stats["group_sizes"][size_key] = \
                stats["group_sizes"].get(size_key, 0) + 1
            units.append(unit)
            accepted += len(group)
            stats["accepted"] += len(group)
    rng.shuffle(units)
    records = [record for unit in units for record in unit]
    for index, record in enumerate(records, start=1):
        record["id"] = "uvi-train-v7-v4-%05d" % index
    stats["prompt_length"] = prompt_length_stats(records)
    return records, stats


def group_aware_split(records: List[dict], val_fraction: float = 0.1,
                      seed: int = DEFAULT_SEED
                      ) -> Tuple[List[dict], List[dict]]:
    """Split train/val déterministe qui ne sépare jamais un groupe.

    Même sémantique que v3 (réutilisée par import), graine par défaut
    v4. Compatible avec des enregistrements v3+v4 mélangés : la clé de
    groupe est ``contrast_group`` (préfixée ``cg-`` en v3, ``cg4-`` en
    v4, donc sans collision) ou l'id pour les singletons."""
    return _v3_split(records, val_fraction=val_fraction, seed=seed)


def build_manifest(stats: dict, seed: int, file_sha256: str,
                   eval_info: Optional[dict],
                   extra: Optional[dict] = None) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7_v4.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
        "generator": "shion_data/synthetic_v4.py",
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
        "prompt_length": stats.get("prompt_length", {}),
        "contrast_groups": stats["contrast_groups"],
        "group_sizes": stats["group_sizes"],
        "generator_family_separation": {
            "train_families": list(TRAIN_GENERATOR_FAMILIES),
            "eval_families_excluded": list(
                EVAL_GENERATOR_FAMILIES_EXCLUDED),
            "statement": (
                "train generator families (train-v4/* templates and "
                "phrasings) are disjoint from eval generator families "
                "(PR #3): no shared category/subcategory names, "
                "skeletons or phrasings; skills overlap by design, "
                "templates do not. Eval public file used only for "
                "prompt/output digest rejection, in addition to this "
                "family separation."),
        },
        "combined_pool_guidance": (
            "v4 is sized (18,000) to be combined with the v3 train "
            "pool; generate with --exclude-jsonl pointing at the v3 "
            "JSONL so no prompt/code digest is shared, and keep "
            "contrast_group together in train/val splits "
            "(group_aware_split; cg- v3 and cg4- v4 group ids do "
            "not collide)"),
        "split_guidance": (
            "keep contrast_group together in train/val splits "
            "(group_aware_split); variants of one skeleton must not "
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
            "verification_rejects_by_subcategory":
                stats["verification_rejects_by_subcategory"],
        },
        "verification": (
            "every accepted example: parse without UnknownNode, "
            "tree-walker output == VM output == independently computed "
            "expected trace; every CALL targets a DEF in the same "
            "program; copied_values present in instruction and code/"
            "output; forbidden distractors absent from code; "
            "preserve_lines verbatim; untouched_names assigned once; "
            "terse_prompts are single-line and <= 170 chars"),
        "deduplication": "by prompt_sha256 and code_sha256, plus "
                         "optional exclusion digests from an existing "
                         "pool (--exclude-jsonl); contrast groups "
                         "accepted/rejected atomically",
        "provenance": (
            "100% synthetic templates in synthetic_v4.py; no external "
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
        description="Génère les données synthétiques UVI v7 v4 "
                    "(consignes courtes/variées ; TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="graine déterministe (défaut v4 : %d)"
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
        help="JSONL existant (répétable, ex. train_v7_v3.jsonl) dont "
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
    jsonl_path = out_dir / "data" / "train_v7_v4.jsonl"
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
    manifest_path = out_dir / "data" / "train_v7_v4_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("generation_seconds=%.2f" % elapsed, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
