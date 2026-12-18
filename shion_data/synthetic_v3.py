"""Générateur de données synthétiques UVI v7, version 3 (Track B).

TRAINING-ONLY. Objectif de ce lot : le *conditionnement par la
consigne*. Le run Micro sur les données v2 (PR #7) parsait 15/40
tâches d'évaluation mais 0/40 fidèlement : régurgitation de gabarits,
noms DEF/CALL incohérents, valeurs de la consigne ignorées, et
``state_conservation`` (évaluation) à 0/8 même en parse. La v3 attaque ces quatre
échecs directement, avec des programmes courts et simples (le parse
ne doit plus être le goulot) :

- ``contrastive`` (25 %) : groupes de variantes du *même squelette*
  où une seule dimension change (valeur qui franchit un seuil,
  étiquettes échangées, nom de fonction, pas de boucle, valeurs de
  tableau, mot/personne, opérateur, variable mise à jour). Les
  métadonnées ``contrast_group`` / ``variant`` / ``group_size`` /
  ``skeleton`` / ``variant_params`` permettent un split train/val qui
  garde chaque groupe entier (voir ``group_aware_split``) ; les
  groupes sont aussi générés et mélangés atomiquement.
- ``value_copying`` (20 %) : nombres, noms, mots et étiquettes de la
  consigne doivent être recopiés exactement ; distracteurs et
  valeurs remplacées (« finalement, pars de … ») à ignorer
  (``forbidden_values``, contrôlés dans le code de référence).
- ``def_call_consistency`` (15 %) : le nom de fonction ne vient que
  de la consigne (souvent un nom composé inhabituel, impossible à
  régurgiter), appels multiples ordonnés, deux arguments dont
  l'ordre compte, récursion, deux fonctions distinctes. Contrôle
  structurel : tout ``CALL`` vise un ``DEF`` du même programme.
- ``state_preservation_drills`` (20 %) : état initial donné ligne par ligne
  dans la consigne, à recopier tel quel (``preserve_lines``
  contrôlées), une seule mise à jour, le reste intact
  (``untouched_names`` : une seule affectation dans le code),
  format de sortie exact.
- ``composed_instruction`` (15 %) : boucle + filtre + compte +
  rapport, fonction + boucle, tableau + condition, traces
  séquentielles ordonnées.
- ``diagnostics_repair`` (5 %, part volontairement faible) : la
  priorité est la génération fidèle depuis une consigne, pas le
  diagnostic ; une petite part suffit à entretenir la réparation
  (dont l'appel à un nom inexistant, l'erreur DEF/CALL typique)
  sans diluer le signal de conditionnement ni enseigner un format
  de réponse différent : même réponse courte + un bloc ```uvi.

Provenance : 100 % synthétique, gabarits paramétrés de ce fichier,
aucune donnée externe (donc aucune question de licence CC-BY/CC-BY-SA),
aucun corpus historique lu ou entraîné, aucune sortie de modèle.
Licence : celle du dépôt (GPL-3.0). Bibliothèque standard uniquement
(la vérification réutilise ``shion_data.synthetic`` par import ;
``synthetic.py`` n'est pas modifié).

Disjonction vis-à-vis de l'évaluation (PR #3) : comme en v2, tout
candidat dont l'empreinte de consigne OU l'empreinte de trace
attendue figure dans le jeu public est rejeté ; le fichier public ne
sert qu'à fournir ces empreintes (``load_eval_digests``), jamais de
gabarit ni de contenu. Un groupe contrastif est rejeté en bloc si
une variante est rejetée, pour ne jamais casser une paire.
Déduplication par empreinte de consigne et de code. Chaque exemple
accepté est vérifié par exécution : parse sans nœud inconnu,
tree-walker == VM == trace attendue calculée indépendamment.

Génération déterministe, graine par défaut 20261221, 24 000 exemples
par défaut (quotas proportionnels via ``scaled_quotas``). Régénération
depuis la racine du dépôt :

    python3 -m shion_data.synthetic_v3
    (empreintes publiques épinglées du jeu figé PR #3 par défaut ;
    --eval-tasks n'accepte que ce même fichier figé)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from shion_data.synthetic import (
    PINNED_EVAL_SOURCE_COMMIT,
    PINNED_EVAL_TASKS_SHA256,
    SYSTEM_PROMPT,
    Candidate,
    assert_pinned_eval_source,
    code_digest,
    dataset_size_stats,
    load_eval_digests,
    output_digest,
    overlap_counts,
    prompt_digest,
    run_tree_walker,
    verify_code,
    write_jsonl,
)

__all__ = [
    "GENERATOR_VERSION", "DEFAULT_SEED", "DEFAULT_COUNT", "QUOTAS",
    "CATEGORIES", "CandidateV3", "scaled_quotas", "generate_dataset",
    "group_aware_split", "build_manifest", "write_jsonl",
    "TRAIN_GENERATOR_FAMILIES", "EVAL_GENERATOR_FAMILIES_EXCLUDED",
    "load_eval_digests", "overlap_counts", "main",
]

GENERATOR_VERSION = "v3"
DEFAULT_SEED = 20261221
HEADER = "@UVI\n@SYNTAX INDENT\n"

QUOTAS = {
    "contrastive": 6000,
    "value_copying": 4800,
    "def_call_consistency": 3600,
    "state_preservation_drills": 4800,
    "composed_instruction": 3600,
    "diagnostics_repair": 1200,
}
DEFAULT_COUNT = sum(QUOTAS.values())  # 24 000
CATEGORIES = tuple(QUOTAS)

CATEGORY_RATIONALE = {
    "contrastive": "same skeleton, one dimension changed per variant; "
                   "teaches conditioning on the instruction, not the "
                   "template",
    "value_copying": "numbers/names/words/labels copied exactly from "
                     "the instruction; distractors and overridden "
                     "values must be ignored",
    "def_call_consistency": "function name comes only from the "
                            "instruction; ordered/multiple/recursive/"
                            "two-arg calls must reuse it exactly",
    "state_preservation_drills": "initial state copied verbatim, one update, "
                          "everything else untouched, exact output "
                          "format",
    "composed_instruction": "loop+filter+count+report and other "
                            "composed, ordered instructions",
    "diagnostics_repair": "small share on purpose: faithful generation "
                          "is the priority; repair (incl. wrong CALL "
                          "name) is maintained without diluting the "
                          "conditioning signal",
}

# Séparation par familles de générateurs (demande Ylan, revue PR #3) :
# les familles d'ENTRAÎNEMENT v3 ci-dessous sont des gabarits/squelettes
# nouveaux, écrits pour ce lot ; les familles d'ÉVALUATION PR #3 ne sont
# ni importées ni réutilisées (seules leurs empreintes publiques servent
# au rejet). Les compétences visées se recouvrent volontairement (état,
# composition, diagnostics) mais ni les noms de catégories/sous-catégories,
# ni les squelettes, ni les formulations ne sont partagés.
TRAIN_GENERATOR_FAMILIES = tuple(QUOTAS)
EVAL_GENERATOR_FAMILIES_EXCLUDED = (
    "composed_instructions", "state_conservation", "ordered_traces",
    "diagnostics", "write_fix_complete",
)
assert not set(TRAIN_GENERATOR_FAMILIES) & set(
    EVAL_GENERATOR_FAMILIES_EXCLUDED)

# ---------------------------------------------------------------------------
# Vocabulaire propre à ce lot (gabarits et formulations nouveaux).
# Les noms de fonctions composés (verbe + nom) sont volontairement
# inhabituels : ils ne peuvent venir que de la consigne.
# ---------------------------------------------------------------------------

_VARS = ["solde", "quota", "réserve", "marge", "charge", "cumul",
         "écart", "butin", "palier", "débit", "reste", "jauge",
         "stock", "crédit", "avance", "plafond", "bonus", "points",
         "jetons", "niveau", "score", "compte", "budget", "trésor",
         "coffre", "panier", "sac", "bourse", "caisse", "grenier2",
         "atelier2", "compteur2", "total2", "mesure", "lecture",
         "indice2", "valeur2", "montant", "somme2", "reste2"]
_WORDS = ["cascade", "velours", "phare", "grenier", "boussole",
          "atelier", "marée", "orchestre", "sentier", "cristal",
          "murmure", "horizon", "prairie", "tonnerre", "librairie",
          "cabane", "lanterne", "ruisseau", "jardin", "montagne",
          "rivière", "soleil", "nuage", "forêt", "désert", "océan",
          "vallée", "colline", "brume", "étoile", "comète", "planète",
          "galaxie", "météore", "aurore", "crépuscule", "tempête",
          "avalanche", "volcan", "glacier", "savane", "jungle",
          "oasis", "lagune", "falaises", "dunes", "verger", "source",
          "falaise", "grotte", "plateau", "sommet", "rivage",
          "clairière", "bosquet", "terrasse", "balcon", "passerelle",
          "digue", "écluse", "moulin", "fontaine"]
_PEOPLE = ["Inès", "Ruben", "Sofia", "Elias", "Anna", "Milo", "Célia",
           "Yanis", "Nora", "Tomas", "Léa", "Hugo", "Emma", "Louis",
           "Jade", "Raphaël", "Chloé", "Nathan", "Mia", "Adam",
           "Zoé", "Ethan", "Lina", "Maël", "Alice", "Noah", "Rose",
           "Gabriel", "Louna", "Arthur", "Agathe", "Paul"]
_FUNC_VERBS = ["Ajuster", "Jauger", "Calibrer", "Majorer", "Sommer",
               "Baliser", "Reduire", "Etalonner", "Ponderer",
               "Amplifier", "Borner", "Plafonner", "Cumuler",
               "Filtrer", "Compter", "Mesurer", "Convertir",
               "Arrondir", "Doubler", "Tripler", "Partager",
               "Classer", "Noter", "Estimer", "Peser", "Graduer",
               "Lisser", "Hausser", "Baisser", "Sceller"]
_FUNC_NOUNS = ["Cap", "Brume", "Phare", "Seuil", "Marge", "Flux",
               "Onde", "Cime", "Rive", "Sable", "Vent", "Lune",
               "Roche", "Source", "Vague", "Colline", "Signal",
               "Repere", "Balise", "Etape"]
_ARRAYS = ["relevés", "mesures", "jauges", "charges", "paliers",
           "valeurs", "nombres", "scores", "lectures", "échantillons",
           "données", "montants", "soldes", "quotas", "réserves",
           "marges", "cumuls", "points3", "jetons2", "niveaux"]
# Les destinations après `->` (CALL/TAB/STR) n'acceptent pas les
# identifiants accentués dans la grammaire v7 : les constructeurs qui
# écrivent le résultat dans la variable elle-même piochent ici.
_VARS_ASCII = [v for v in _VARS if v.isascii()]
_LABEL_PAIRS = [
    ("cap franchi", "cap manqué"),
    ("quota validé", "quota en attente"),
    ("réserve suffisante", "réserve faible"),
    ("objectif atteint", "objectif manqué"),
    ("palier haut", "palier bas"),
    ("signal vert", "signal rouge"),
    ("seuil dépassé", "seuil non atteint"),
    ("budget tenu", "budget dépassé"),
    ("jauge pleine", "jauge basse"),
    ("voie libre", "voie fermée"),
    ("marée haute", "marée basse"),
    ("vent favorable", "vent contraire"),
]
_LABEL_PHRASES = ["capitaine brume", "gardien du phare", "veilleur de nuit",
                  "passeur de rivière", "cartographe du vent",
                  "teneur de jauge", "veilleuse des dunes",
                  "arpenteur des cimes", "gardienne des sources",
                  "messager des marées", "veilleur des falaises",
                  "passeuse de brume", "teneur du registre",
                  "gardien des écluses", "veilleuse du moulin",
                  "arpenteuse des plateaux"]

_INTROS = ["Voici le programme :", "Voilà ce que je propose :",
           "Voici une version qui suit exactement ta consigne :",
           "D'accord, voici le code complet :",
           "Voici le code, en syntaxe indentée v7 :",
           "Je te propose ce programme :",
           "Voilà, tout tient dans ce bloc :",
           "Voici une solution complète :",
           "C'est noté, voici le programme :",
           "Voici, avec les valeurs demandées :"]
_OPENERS = ["", "", "", "Salut Shion, ", "Petit défi : ",
            "J'ai besoin d'aide : ", "Dans mon projet UVI, ",
            "Question de code : ", "Pour mon atelier, ",
            "Un exercice pour toi : "]
_SUFFIXES = [
    " Réponds avec le programme complet en grammaire indentée v7 "
    "(en-tête `@UVI` / `@SYNTAX INDENT`, blocs indentés de quatre "
    "espaces) dans un bloc ```uvi.",
    " Donne le programme complet en syntaxe indentée v7, dans un seul "
    "bloc ```uvi.",
    " Écris le programme entier (en-tête `@UVI` puis `@SYNTAX INDENT`) "
    "dans un bloc ```uvi.",
    " Le programme complet, en v7 indentée, dans un bloc ```uvi, "
    "s'il te plaît.",
]


@dataclass(frozen=True)
class _Style:
    opener: str
    suffix: str
    intro: str


def _style(rng: random.Random) -> _Style:
    return _Style(rng.choice(_OPENERS), rng.choice(_SUFFIXES),
                  rng.choice(_INTROS))


def _prog(body: str) -> str:
    return HEADER + body.rstrip("\n") + "\n"


def _block(code: str) -> str:
    return "```uvi\n" + code.rstrip("\n") + "\n```"


def _ask(style: _Style, body: str) -> str:
    if style.opener and body:
        body = style.opener + body[0].lower() + body[1:]
    return body + style.suffix


def _answer(style: _Style, code: str, intro: Optional[str] = None) -> str:
    return (intro or style.intro) + "\n\n" + _block(code)


def _fn_name(rng: random.Random, compound: bool = True) -> str:
    verb = rng.choice(_FUNC_VERBS)
    return verb + rng.choice(_FUNC_NOUNS) if compound else verb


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
class CandidateV3(Candidate):
    """Candidat v3 : ``Candidate`` v2 + métadonnées de conditionnement.

    ``contrast_group``/``variant``/``group_size`` sont attribués à la
    génération (groupe atomique) ; les constructeurs remplissent
    ``skeleton``, ``variant_params`` (ce qui change d'une variante à
    l'autre), ``copied_values`` (doivent figurer dans la consigne et
    dans le code ou la sortie), ``forbidden_values`` (distracteurs,
    absents du code) et ``untouched_names`` (une seule affectation).
    """
    skeleton: str = ""
    variant_params: Dict[str, object] = field(default_factory=dict)
    copied_values: List[str] = field(default_factory=list)
    forbidden_values: List[str] = field(default_factory=list)
    untouched_names: List[str] = field(default_factory=list)
    contrast_group: str = ""
    variant: int = -1
    group_size: int = 1


def _cand(category: str, subcategory: str, style: _Style, body: str,
          code: str, expected: List[str], *,
          intro: Optional[str] = None, **kwargs) -> CandidateV3:
    return CandidateV3(
        category=category, subcategory=subcategory,
        instruction=_ask(style, body), code=code,
        expected_output=[str(x) for x in expected],
        assistant=_answer(style, code, intro), **kwargs)


_DEF_RE = re.compile(r"(?m)^DEF\s+([A-Za-zÀ-ÿ_][\wÀ-ÿ]*)\s*\(")
_CALL_RE = re.compile(r"\bCALL\s+([A-Za-zÀ-ÿ_][\wÀ-ÿ]*)\s*\(")


def def_names(code: str) -> List[str]:
    return _DEF_RE.findall(code)


def call_names(code: str) -> List[str]:
    return _CALL_RE.findall(code)


def _structural_ok(cand: CandidateV3) -> bool:
    """Contrôles de conditionnement, avant la vérification par exécution."""
    # Réponse : intro courte + exactement un bloc, le programme complet.
    if cand.assistant.count("```uvi") != 1:
        return False
    if _block(cand.code) not in cand.assistant:
        return False
    # DEF/CALL : tout appel vise une fonction définie dans le programme.
    defs = def_names(cand.code)
    calls = call_names(cand.code)
    if calls and not set(calls) <= set(defs):
        return False
    if cand.category == "def_call_consistency" and not (defs and calls):
        return False
    # Valeurs recopiées : présentes dans la consigne et le code/sortie.
    output = "\n".join(cand.expected_output)
    for value in cand.copied_values:
        if value not in cand.instruction:
            return False
        if value not in cand.code and value not in output:
            return False
    # Distracteurs : absents du code de référence (mot entier pour les
    # nombres, sous-chaîne pour les noms/mots).
    for value in cand.forbidden_values:
        if value.isdigit():
            if re.search(r"(?<!\d)%s(?!\d)" % re.escape(value), cand.code):
                return False
        elif value in cand.code:
            return False
    # État conservé : lignes intactes présentes, variables intouchées
    # affectées une seule fois (leur initialisation).
    code_lines = cand.code.splitlines()
    if not all(line in code_lines for line in cand.preserve_lines):
        return False
    for name in cand.untouched_names:
        assigns = re.findall(r"(?m)^\s*%s\s*=" % re.escape(name),
                             cand.code)
        if len(assigns) != 1:
            return False
    return True


def _candidate_ok(cand: CandidateV3) -> bool:
    """Structure + exécution (tree-walker et VM) + trace exacte."""
    if not _structural_ok(cand):
        return False
    verified = verify_code(cand.code, cand.expected_output)
    if not (verified["parse"] and verified["run"]
            and verified["vm_agree"] and verified["output_match"]):
        return False
    if cand.broken_code:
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
    return True


# ---------------------------------------------------------------------------
# contrastive : même squelette, une dimension change par variante.
# Le style (amorce, suffixe, intro) est partagé dans le groupe : seules
# les valeurs/noms/étiquettes visés diffèrent d'une variante à l'autre.
# ---------------------------------------------------------------------------

def _contrast_threshold_value(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    seuil = rng.randint(40, 400)
    oui, non = rng.choice(_LABEL_PAIRS)
    dessous = seuil - rng.randint(1, 60)
    dessus = seuil + rng.randint(0, 60)
    values = [dessous, dessus]
    if rng.random() < 0.5:
        values.reverse()
    group = []
    for value in values:
        code = _prog(
            f"{var} = {value}\n"
            f"~ {var} >= {seuil} ->\n"
            f'    ! "{oui} : {{{var}}}"\n'
            "|| ->\n"
            f'    ! "{non} : {{{var}}}"')
        verdict = oui if value >= seuil else non
        group.append(_cand(
            "contrastive", "threshold_value_flip", style,
            f"`{var}` vaut {value}. Si `{var}` atteint au moins "
            f"{seuil}, affiche « {oui} : <{var}> », sinon affiche "
            f"« {non} : <{var}> ».",
            code, [f"{verdict} : {value}"],
            skeleton="threshold_verdict",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _contrast_label_swap(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    seuil = rng.randint(40, 400)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 80)
    label_a, label_b = rng.choice(_LABEL_PAIRS)
    group = []
    for oui, non in ((label_a, label_b), (label_b, label_a)):
        code = _prog(
            f"{var} = {value}\n"
            f"~ {var} >= {seuil} ->\n"
            f'    ! "{oui} ({{{var}}})"\n'
            "|| ->\n"
            f'    ! "{non} ({{{var}}})"')
        verdict = oui if value >= seuil else non
        group.append(_cand(
            "contrastive", "label_swap", style,
            f"Attention aux étiquettes : `{var}` vaut {value}. Quand "
            f"`{var}` atteint au moins {seuil}, le message est "
            f"« {oui} (<{var}>) » ; en dessous de {seuil}, le message "
            f"est « {non} (<{var}>) ». Affiche le message qui convient.",
            code, [f"{verdict} ({value})"],
            skeleton="threshold_verdict_labels",
            variant_params={"var": var, "value": value,
                            "threshold": seuil, "label_oui": oui,
                            "label_non": non},
            copied_values=[var, str(value), str(seuil), oui, non]))
    return group


def _contrast_function_name(rng):
    style = _style(rng)
    k, c, arg = rng.randint(2, 13), rng.randint(1, 60), rng.randint(2, 60)
    group = []
    for fn in _fn_names(rng, 3):
        code = _prog(
            f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
            f"CALL {fn}({arg}) -> r\n"
            f'! "{fn}({arg})={{r}}"')
        group.append(_cand(
            "contrastive", "function_name_change", style,
            f"Définis une fonction nommée exactement `{fn}` qui "
            f"renvoie n * {k} + {c}. Appelle `{fn}` avec {arg} et "
            f"affiche `{fn}({arg})=<résultat>`.",
            code, [f"{fn}({arg})={arg * k + c}"],
            skeleton="function_affine_one_call",
            variant_params={"function": fn, "k": k, "c": c, "arg": arg},
            copied_values=[fn, str(k), str(c), str(arg)]))
    return group


def _contrast_loop_step_or_count(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    depart = rng.randint(0, 120)
    dimension = rng.choice(["step", "count"])
    if dimension == "step":
        count = rng.randint(3, 7)
        steps = rng.sample(range(2, 25), 2)
        variants = [(count, step) for step in steps]
    else:
        step = rng.randint(2, 20)
        counts = rng.sample(range(2, 9), 2)
        variants = [(count, step) for count in counts]
    group = []
    for count, step in variants:
        code = _prog(
            f"{var} = {depart}\n% {count} ->\n"
            f"    {var} = {var} + {step}\n"
            f'    ! "{var}={{{var}}}"')
        trace = [f"{var}={depart + step * i}"
                 for i in range(1, count + 1)]
        group.append(_cand(
            "contrastive", "loop_step_or_count", style,
            f"`{var}` démarre à {depart}. Répète {count} fois : "
            f"ajoute {step} à `{var}`, puis affiche `{var}=<{var}>`.",
            code, trace,
            skeleton="repeat_accumulate_trace",
            variant_params={"var": var, "start": depart,
                            "count": count, "step": step,
                            "dimension": dimension},
            copied_values=[var, str(depart), str(count), str(step)]))
    return group


def _contrast_array_values(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    seuil = rng.choice([30, 45, 60, 75, 90])
    taille = rng.randint(4, 6)
    hautes = [seuil + rng.randint(0, 40) for _ in range(taille)]
    basses = [max(2, seuil - rng.randint(1, 40)) for _ in range(taille)]
    # Une valeur de l'autre côté dans chaque variante, pour ne pas
    # enseigner « tout ou rien ».
    hautes[rng.randrange(taille)] = max(2, seuil - rng.randint(1, 25))
    basses[rng.randrange(taille)] = seuil + rng.randint(0, 25)
    group = []
    for vals in (hautes, basses):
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
        group.append(_cand(
            "contrastive", "array_values_change", style,
            f"Stocke {', '.join(map(str, vals))} dans un tableau "
            f"`{nom}`. Parcours-le : compte les valeurs qui atteignent "
            f"au moins {seuil} et calcule leur somme. Affiche "
            f"`retenus=<compte> somme=<somme>`.",
            code, [f"retenus={len(retenus)} somme={sum(retenus)}"],
            skeleton="array_filter_count_sum",
            variant_params={"array": nom, "values": vals,
                            "threshold": seuil},
            copied_values=[nom, str(seuil)] + [str(v) for v in vals]))
    return group


def _contrast_word_person(rng):
    style = _style(rng)
    people = rng.sample(_PEOPLE, 3)
    words = rng.sample(_WORDS, 3)
    k = rng.randint(2, 4)
    group = []
    for person, word in zip(people, words):
        code = _prog(
            f'mot = "{word}"\n'
            "STR.UPPER mot -> maj\n"
            "STR.LEN mot -> taille\n"
            f"STR.SLICE mot -> 0 -> {k} -> début\n"
            f'! "{person} : {{maj}} ({{taille}}) début={{début}}"')
        group.append(_cand(
            "contrastive", "word_person_change", style,
            f"{person} a choisi le mot « {word} ». Affiche "
            f"`{person} : <mot en majuscules> (<longueur>) "
            f"début=<{k} premières lettres>`.",
            code, [f"{person} : {word.upper()} ({len(word)}) "
                   f"début={word[:k]}"],
            skeleton="word_upper_length_slice",
            variant_params={"person": person, "word": word, "slice": k},
            copied_values=[person, word, str(k)]))
    return group


def _contrast_operator(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    a, b = rng.randint(15, 180), rng.randint(3, 60)
    formes = [
        ("+", a + b, f"additionne {a} et {b}"),
        ("*", a * b, f"multiplie {a} par {b}"),
        ("-", a - b, f"soustrais {b} de {a}"),
    ]
    group = []
    for op, value, desc in formes:
        code = _prog(f"{var} = {a} {op} {b}\n"
                     f'! "{var}={{{var}}}"')
        group.append(_cand(
            "contrastive", "operator_change", style,
            f"Range dans `{var}` le résultat quand on {desc}, puis "
            f"affiche `{var}=<résultat>`.",
            code, [f"{var}={value}"],
            skeleton="binary_operator",
            variant_params={"var": var, "a": a, "b": b, "operator": op},
            copied_values=[var, str(a), str(b)]))
    return group


def _contrast_update_target(rng):
    style = _style(rng)
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 300) for _ in names]
    delta = rng.randint(2, 60)
    initial = [f"{name} = {value}" for name, value in zip(names, values)]
    group = []
    for idx, target in enumerate(names):
        final = list(values)
        final[idx] += delta
        code = _prog("\n".join(
            initial + [f"{target} = {target} + {delta}",
                       _print_vars(names)]))
        original = _prog("\n".join(initial + [_print_vars(names)]))
        group.append(_cand(
            "contrastive", "update_target_change", style,
            "État de départ, à recopier tel quel :\n"
            + _block(_prog("\n".join(initial)))
            + f"\nAjoute {delta} à `{target}` seulement — les deux "
              f"autres variables ne bougent pas. Affiche ensuite "
              f"`{' '.join('%s=<%s>' % (n, n) for n in names)}`.",
            code,
            [" ".join("%s=%d" % pair for pair in zip(names, final))],
            skeleton="state_update_one_of_three",
            variant_params={"names": names, "initial": values,
                            "target": target, "delta": delta},
            copied_values=names + [str(v) for v in values]
            + [str(delta)],
            untouched_names=[n for n in names if n != target],
            preserve_lines=initial, original_code=original))
    return group


# ---------------------------------------------------------------------------
# value_copying : recopier exactement, ignorer les distracteurs.
# ---------------------------------------------------------------------------

def _copy_numbers_distractors(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    label = rng.choice(_LABEL_PHRASES)
    depart, ajout = rng.randint(20, 320), rng.randint(3, 95)
    distracteurs = rng.sample(range(500, 1000), 2)
    code = _prog(
        f"{var} = {depart} + {ajout}\n"
        f'! "{label} : {var}={{{var}}}"')
    body = rng.choice([
        f"Le numéro du casier est {distracteurs[0]} et l'ancien relevé "
        f"valait {distracteurs[1]} : ignore ces deux nombres. Pars de "
        f"{depart}, ajoute {ajout}, range le résultat dans `{var}` et "
        f"affiche « {label} : {var}=<résultat> ».",
        f"Deux nombres ne servent à rien ici : {distracteurs[0]} "
        f"(code du portail) et {distracteurs[1]} (année du registre). "
        f"Ce qui compte : `{var}` vaut {depart} + {ajout}. Affiche "
        f"« {label} : {var}=<{var}> ».",
    ])
    return [_cand(
        "value_copying", "numbers_with_distractors", style, body, code,
        [f"{label} : {var}={depart + ajout}"],
        skeleton="copy_two_numbers",
        variant_params={"var": var, "start": depart, "add": ajout,
                        "distractors": distracteurs},
        copied_values=[var, label, str(depart), str(ajout)],
        forbidden_values=[str(d) for d in distracteurs])]


def _copy_name_label_exact(rng):
    style = _style(rng)
    person = rng.choice(_PEOPLE)
    label = rng.choice(_LABEL_PHRASES)
    var = rng.choice(_VARS)
    value, bonus = rng.randint(10, 400), rng.randint(2, 80)
    code = _prog(
        f"{var} = {value} + {bonus}\n"
        f'! "{person} — {label} : {var}={{{var}}}"')
    body = rng.choice([
        f"{person}, {label}, tient le registre : son `{var}` part de "
        f"{value} et reçoit un bonus de {bonus}. Affiche exactement "
        f"« {person} — {label} : {var}=<total> ».",
        f"Recopie le nom et le titre sans les changer : {person}, "
        f"{label}. Son `{var}` vaut {value} plus {bonus}. La ligne à "
        f"afficher est « {person} — {label} : {var}=<{var}> ».",
    ])
    return [_cand(
        "value_copying", "name_label_exact", style, body, code,
        [f"{person} — {label} : {var}={value + bonus}"],
        skeleton="copy_person_label",
        variant_params={"person": person, "label": label, "var": var,
                        "value": value, "bonus": bonus},
        copied_values=[person, label, var, str(value), str(bonus)])]


def _copy_word_distractor(rng):
    style = _style(rng)
    word, distractor = rng.sample(_WORDS, 2)
    person = rng.choice(_PEOPLE)
    k = rng.randint(2, 4)
    code = _prog(
        f'mot = "{word}"\n'
        "STR.UPPER mot -> maj\n"
        f"STR.SLICE mot -> 0 -> {k} -> début\n"
        "STR.LEN mot -> taille\n"
        f'! "{person} : {{maj}} / début={{début}} / '
        f'{{taille}} lettres"')
    body = rng.choice([
        f"{person} doit traiter le mot « {word} » — pas "
        f"« {distractor} », celui-là est un piège. Affiche "
        f"« {person} : <MOT> / début=<{k} premières lettres> / "
        f"<longueur> lettres ».",
        f"On garde « {word} » pour {person} et on oublie "
        f"« {distractor} ». Programme : « {person} : <mot en "
        f"majuscules> / début=<{k} premières lettres> / <longueur> "
        f"lettres ».",
    ])
    return [_cand(
        "value_copying", "word_with_distractor", style, body, code,
        [f"{person} : {word.upper()} / début={word[:k]} / "
         f"{len(word)} lettres"],
        skeleton="copy_word_ops",
        variant_params={"person": person, "word": word,
                        "distractor": distractor, "slice": k},
        copied_values=[person, word, str(k)],
        forbidden_values=[distractor])]


def _copy_array_order(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 400), rng.randint(4, 6))
    code = _prog(
        f"TAB {nom} = {', '.join(map(str, vals))}\n"
        f"TAB.LEN {nom} -> n\n"
        f"TAB.GET {nom} -> 0 -> premier\n"
        f"TAB.GET {nom} -> {len(vals) - 1} -> dernier\n"
        "i = 0\nsomme = 0\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        "    somme = somme + v\n"
        "    i = i + 1\n"
        '! "premier={premier} dernier={dernier} somme={somme}"')
    body = rng.choice([
        f"Recopie ces valeurs dans cet ordre exact dans le tableau "
        f"`{nom}` : {', '.join(map(str, vals))}. Affiche ensuite "
        f"« premier=<premier> dernier=<dernier> somme=<somme> ».",
        f"Tableau `{nom}`, valeurs imposées dans l'ordre : "
        f"{', '.join(map(str, vals))}. Calcule la somme en le "
        f"parcourant et affiche premier, dernier et somme sur une "
        f"ligne « premier=… dernier=… somme=… ».",
    ])
    return [_cand(
        "value_copying", "array_values_in_order", style, body, code,
        [f"premier={vals[0]} dernier={vals[-1]} somme={sum(vals)}"],
        skeleton="copy_array_order",
        variant_params={"array": nom, "values": vals},
        copied_values=[nom] + [str(v) for v in vals])]


def _copy_override_value(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    ancien = rng.randint(500, 999)
    depart = rng.randint(5, 200)
    pas, count = rng.randint(2, 20), rng.randint(3, 8)
    code = _prog(
        f"{var} = {depart}\n% {count} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'! "{var} final={{{var}}}"')
    body = rng.choice([
        f"On avait d'abord noté {ancien} pour `{var}`, mais c'est "
        f"{depart} qu'il faut utiliser, pas {ancien}. Pars donc de "
        f"{depart}, ajoute {pas} pendant {count} tours, puis affiche "
        f"« {var} final=<{var}> ».",
        f"Correction de consigne : `{var}` ne démarre pas à {ancien} "
        f"mais à {depart}. Ajoute-lui {pas}, {count} fois de suite, "
        f"et affiche « {var} final=<valeur> ».",
    ])
    return [_cand(
        "value_copying", "overridden_value", style, body, code,
        [f"{var} final={depart + pas * count}"],
        skeleton="copy_final_value_only",
        variant_params={"var": var, "old_value": ancien,
                        "start": depart, "step": pas, "count": count},
        copied_values=[var, str(depart), str(pas), str(count)],
        forbidden_values=[str(ancien)])]


def _copy_function_name_args(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    k, c = rng.randint(2, 15), rng.randint(1, 70)
    args = rng.sample(range(2, 80), 2)
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} - {c}\n"
        f"CALL {fn}({args[0]}) -> premier\n"
        f"CALL {fn}({args[1]}) -> second\n"
        f'! "{fn} : {{premier}} puis {{second}}"')
    body = rng.choice([
        f"La fonction s'appelle `{fn}` — recopie ce nom tel quel dans "
        f"le `DEF` et dans les `CALL`. Elle renvoie n * {k} - {c}. "
        f"Appelle-la avec {args[0]}, puis avec {args[1]}, et affiche "
        f"« {fn} : <premier> puis <second> ».",
        f"Crée `{fn}` : elle transforme n en n * {k} - {c}. Deux "
        f"appels, dans cet ordre : {args[0]} puis {args[1]}. "
        f"Affiche « {fn} : <résultat 1> puis <résultat 2> ».",
    ])
    return [_cand(
        "value_copying", "function_name_and_args", style, body, code,
        [f"{fn} : {args[0] * k - c} puis {args[1] * k - c}"],
        skeleton="copy_function_name_args",
        variant_params={"function": fn, "k": k, "c": c, "args": args},
        copied_values=[fn, str(k), str(c)] + [str(a) for a in args])]


def _copy_threshold_bonus(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    seuil = rng.randint(50, 500)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 120)
    bonus = rng.randint(3, 90)
    oui, non = rng.choice(_LABEL_PAIRS)
    final = value + bonus if value >= seuil else value
    verdict = oui if value >= seuil else non
    code = _prog(
        f"{var} = {value}\n"
        f"~ {var} >= {seuil} ->\n"
        f"    {var} = {var} + {bonus}\n"
        f'    ! "{oui}"\n'
        "|| ->\n"
        f'    ! "{non}"\n'
        f'! "{var}={{{var}}}"')
    body = rng.choice([
        f"`{var}` vaut {value}. Le seuil exact est {seuil} : si "
        f"`{var}` l'atteint, ajoute {bonus} et affiche « {oui} » ; "
        f"sinon affiche « {non} » sans rien ajouter. Termine par "
        f"« {var}=<{var}> ».",
        f"Règle du registre : départ {value} dans `{var}`, seuil "
        f"{seuil}, bonus {bonus} seulement si le seuil est atteint. "
        f"Message « {oui} » si oui, « {non} » si non, puis "
        f"« {var}=<valeur finale> ».",
    ])
    return [_cand(
        "value_copying", "threshold_and_bonus", style, body, code,
        [verdict, f"{var}={final}"],
        skeleton="copy_threshold_bonus",
        variant_params={"var": var, "value": value, "threshold": seuil,
                        "bonus": bonus, "label_oui": oui,
                        "label_non": non},
        copied_values=[var, str(value), str(seuil), str(bonus),
                       oui, non])]


def _copy_separator_join(rng):
    style = _style(rng)
    words = rng.sample(_WORDS, 3)
    sep = rng.choice([" :: ", " >> ", " | ", " ~~ ", " ## ", " @@ "])
    phrase = sep.join(words)
    code = _prog(
        "TAB mots = " + ", ".join('"%s"' % w for w in words) + "\n"
        f'STR.JOIN mots -> "{sep}" -> phrase\n'
        "STR.LEN phrase -> longueur\n"
        '! "{phrase} ({longueur})"')
    body = rng.choice([
        f"Joins les mots « {words[0]} », « {words[1]} » et "
        f"« {words[2]} » avec le séparateur exact «{sep}» "
        f"(`STR.JOIN`), puis affiche « <phrase> (<longueur>) ».",
        f"Trois mots dans l'ordre : {words[0]}, {words[1]}, "
        f"{words[2]}. Séparateur imposé : «{sep}». Affiche la phrase "
        f"jointe suivie de sa longueur entre parenthèses.",
    ])
    return [_cand(
        "value_copying", "separator_join", style, body, code,
        [f"{phrase} ({len(phrase)})"],
        skeleton="copy_words_separator",
        variant_params={"words": words, "separator": sep},
        copied_values=words + [sep])]


# ---------------------------------------------------------------------------
# def_call_consistency : le nom ne vient que de la consigne, les appels
# le réutilisent exactement, dans l'ordre demandé.
# ---------------------------------------------------------------------------

def _defcall_ordered_calls(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    k, c = rng.randint(2, 14), rng.randint(1, 70)
    args = rng.sample(range(2, 90), 3)
    lines = [f"DEF {fn}(n) ->", f"    _retour = n * {k} + {c}"]
    expected = []
    for idx, arg in enumerate(args, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f'! "{fn}({arg})={{r{idx}}}"')
        expected.append(f"{fn}({arg})={arg * k + c}")
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"Définis `{fn}` : elle renvoie n * {k} + {c}. Appelle-la "
        f"trois fois, dans cet ordre précis : {args[0]}, {args[1]}, "
        f"{args[2]}. Après chaque appel, affiche "
        f"« {fn}(<argument>)=<résultat> » sur sa propre ligne.",
        f"Fonction `{fn}` (n * {k} + {c}), trois appels ordonnés "
        f"avec {args[0]}, {args[1]} puis {args[2]}. Une ligne par "
        f"appel : « {fn}(<argument>)=<résultat> ».",
    ])
    return [_cand(
        "def_call_consistency", "ordered_calls", style, body, code,
        expected, skeleton="defcall_three_ordered",
        variant_params={"function": fn, "k": k, "c": c, "args": args},
        copied_values=[fn, str(k), str(c)] + [str(a) for a in args])]


def _defcall_two_args_order(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    k, c = rng.randint(3, 12), rng.randint(1, 50)
    x, y = rng.sample(range(3, 70), 2)
    code = _prog(
        f"DEF {fn}(a, b) ->\n    _retour = a * {k} - b + {c}\n"
        f"CALL {fn}({x}, {y}) -> premier\n"
        f"CALL {fn}({y}, {x}) -> second\n"
        f'! "{fn}({x}, {y})={{premier}}"\n'
        f'! "{fn}({y}, {x})={{second}}"')
    body = rng.choice([
        f"`{fn}` prend deux paramètres a et b et renvoie "
        f"a * {k} - b + {c} — l'ordre des arguments compte. "
        f"Appelle-la avec ({x}, {y}), affiche "
        f"« {fn}({x}, {y})=<résultat> », puis avec ({y}, {x}) et "
        f"affiche « {fn}({y}, {x})=<résultat> ».",
        f"Deux paramètres pour `{fn}` : a d'abord, b ensuite, "
        f"résultat a * {k} - b + {c}. Deux appels : ({x}, {y}) puis "
        f"les mêmes nombres inversés ({y}, {x}). Une ligne "
        f"« {fn}(<a>, <b>)=<résultat> » par appel, dans l'ordre.",
    ])
    return [_cand(
        "def_call_consistency", "two_args_order", style, body, code,
        [f"{fn}({x}, {y})={x * k - y + c}",
         f"{fn}({y}, {x})={y * k - x + c}"],
        skeleton="defcall_two_args_swapped",
        variant_params={"function": fn, "k": k, "c": c, "x": x, "y": y},
        copied_values=[fn, str(k), str(c), str(x), str(y)])]


def _defcall_recursive(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    mode = rng.choice(["sum", "product"])
    if mode == "sum":
        args = rng.sample(range(3, 16), 2)
        body_lines = ["    ~ n <= 1 ->", "        _retour = n",
                      "    || ->",
                      f"        CALL {fn}(n - 1) -> precedent",
                      "        _retour = n + precedent"]
        desc = (f"la somme 1 + 2 + ... + n : si n <= 1, elle renvoie "
                f"n ; sinon elle s'appelle elle-même avec n - 1 et "
                f"ajoute n au résultat")
        results = [a * (a + 1) // 2 for a in args]
    else:
        args = rng.sample(range(3, 8), 2)
        body_lines = ["    ~ n <= 1 ->", "        _retour = 1",
                      "    || ->",
                      f"        CALL {fn}(n - 1) -> precedent",
                      "        _retour = n * precedent"]
        desc = (f"le produit 1 * 2 * ... * n : si n <= 1, elle "
                f"renvoie 1 ; sinon elle s'appelle elle-même avec "
                f"n - 1 et multiplie le résultat par n")
        results = []
        for a in args:
            produit = 1
            for i in range(2, a + 1):
                produit *= i
            results.append(produit)
    lines = [f"DEF {fn}(n) ->"] + body_lines + [
        f"CALL {fn}({args[0]}) -> premier",
        f"CALL {fn}({args[1]}) -> second",
        f'! "{fn}({args[0]})={{premier}} {fn}({args[1]})={{second}}"']
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"Fonction récursive nommée `{fn}` : elle renvoie {desc}. "
        f"Attention, l'appel récursif doit utiliser exactement le "
        f"nom `{fn}`. Appelle-la avec {args[0]} puis {args[1]} et "
        f"affiche « {fn}({args[0]})=<résultat> "
        f"{fn}({args[1]})=<résultat> ».",
        f"Définis `{fn}` en récursion : {desc}. Ensuite deux "
        f"appels, {args[0]} et {args[1]}, et une seule ligne "
        f"« {fn}({args[0]})=<r1> {fn}({args[1]})=<r2> ».",
    ])
    return [_cand(
        "def_call_consistency", "recursive_name", style, body, code,
        [f"{fn}({args[0]})={results[0]} {fn}({args[1]})={results[1]}"],
        skeleton="defcall_recursive",
        variant_params={"function": fn, "mode": mode, "args": args},
        copied_values=[fn] + [str(a) for a in args])]


def _defcall_name_not_distractor(rng):
    style = _style(rng)
    fn, distractor = _fn_names(rng, 2)
    k, c = rng.randint(2, 14), rng.randint(1, 60)
    args = rng.sample(range(2, 80), 2)
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n + {k} * {c}\n"
        f"CALL {fn}({args[0]}) -> premier\n"
        f"CALL {fn}({args[1]}) -> second\n"
        f'! "{fn} : {{premier}} / {{second}}"')
    body = rng.choice([
        f"La fonction s'appelle `{fn}` — pas `{distractor}`, ce nom-là "
        f"n'existe pas dans ce programme. `{fn}` renvoie "
        f"n + {k} * {c}. Appelle `{fn}` avec {args[0]} puis "
        f"{args[1]}, affiche « {fn} : <premier> / <second> ».",
        f"Nom imposé : `{fn}` (et surtout pas `{distractor}`). Elle "
        f"renvoie n + {k} * {c}. Deux appels ordonnés, {args[0]} et "
        f"{args[1]}, puis la ligne « {fn} : <r1> / <r2> ».",
    ])
    return [_cand(
        "def_call_consistency", "name_not_distractor", style, body,
        code, [f"{fn} : {args[0] + k * c} / {args[1] + k * c}"],
        skeleton="defcall_name_distractor",
        variant_params={"function": fn, "distractor": distractor,
                        "k": k, "c": c, "args": args},
        copied_values=[fn, str(k), str(c)] + [str(a) for a in args],
        forbidden_values=[distractor])]


def _defcall_function_in_loop(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    var = rng.choice(_VARS_ASCII)
    step = rng.randint(2, 25)
    depart = rng.randint(0, 150)
    count = rng.randint(3, 7)
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n + {step}\n"
        f"{var} = {depart}\n% {count} ->\n"
        f"    CALL {fn}({var}) -> {var}\n"
        f'    ! "{var}={{{var}}}"')
    trace = [f"{var}={depart + step * i}" for i in range(1, count + 1)]
    body = rng.choice([
        f"`{fn}` renvoie n + {step}. `{var}` démarre à {depart} : "
        f"répète {count} fois l'appel `CALL {fn}({var}) -> {var}` "
        f"et affiche « {var}=<{var}> » après chaque appel.",
        f"Définis `{fn}` (n + {step}), puis pars de `{var}` = "
        f"{depart} et applique `{fn}` à `{var}` {count} fois de "
        f"suite, en affichant « {var}=<valeur> » à chaque tour.",
    ])
    return [_cand(
        "def_call_consistency", "function_in_loop", style, body, code,
        trace, skeleton="defcall_loop_apply",
        variant_params={"function": fn, "var": var, "step": step,
                        "start": depart, "count": count},
        copied_values=[fn, var, str(step), str(depart), str(count)])]


def _defcall_guard_calls(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    bas = rng.choice([10, 20, 30, 40, 50])
    haut = bas + rng.choice([30, 50, 70, 90])
    args = [bas - rng.randint(1, bas + 20),
            rng.randint(bas + 1, haut - 1),
            haut + rng.randint(1, 60)]
    rng.shuffle(args)
    lines = [f"DEF {fn}(x) ->",
             f"    ~ x < {bas} ->",
             f"        _retour = {bas}",
             "    || ->",
             f"        ~ x > {haut} ->",
             f"            _retour = {haut}",
             "        || ->",
             "            _retour = x"]
    expected = []
    for idx, arg in enumerate(args, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f'! "{fn}({arg})={{r{idx}}}"')
        expected.append(f"{fn}({arg})={min(max(arg, bas), haut)}")
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"`{fn}` borne son argument entre {bas} et {haut} : en "
        f"dessous de {bas} elle renvoie {bas}, au-dessus de {haut} "
        f"elle renvoie {haut}, sinon elle renvoie l'argument. "
        f"Appelle `{fn}` avec {args[0]}, {args[1]} puis {args[2]} "
        f"(dans cet ordre) et affiche « {fn}(<x>)=<résultat> » après "
        f"chaque appel.",
        f"Fonction de bornage `{fn}` : minimum {bas}, maximum "
        f"{haut}. Trois appels ordonnés — {args[0]}, {args[1]}, "
        f"{args[2]} — et une ligne « {fn}(<x>)=<résultat> » par appel.",
    ])
    return [_cand(
        "def_call_consistency", "guard_function_calls", style, body,
        code, expected, skeleton="defcall_clamp_three",
        variant_params={"function": fn, "low": bas, "high": haut,
                        "args": args},
        copied_values=[fn, str(bas), str(haut)]
        + [str(a) for a in args])]


def _defcall_string_function(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    words = rng.sample(_WORDS, 2)
    mode = rng.choice(["upper", "length"])
    if mode == "upper":
        lines = [f"DEF {fn}(mot) ->",
                 "    STR.UPPER mot -> maj",
                 "    _retour = maj"]
        desc = "renvoie le mot en majuscules (`STR.UPPER`)"
        results = [w.upper() for w in words]
    else:
        bonus = rng.randint(2, 30)
        lines = [f"DEF {fn}(mot) ->",
                 "    STR.LEN mot -> taille",
                 f"    _retour = taille + {bonus}"]
        desc = f"renvoie la longueur du mot plus {bonus} (`STR.LEN`)"
        results = [str(len(w) + bonus) for w in words]
    expected = []
    for idx, word in enumerate(words, start=1):
        lines.append(f'CALL {fn}("{word}") -> r{idx}')
        lines.append(f'! "{fn}({word})={{r{idx}}}"')
        expected.append(f"{fn}({word})={results[idx - 1]}")
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"`{fn}` reçoit un mot et {desc}. Appelle `{fn}` avec "
        f"« {words[0]} », affiche « {fn}({words[0]})=<résultat> », "
        f"puis avec « {words[1]} » et affiche "
        f"« {fn}({words[1]})=<résultat> ».",
        f"Fonction sur les chaînes, nommée `{fn}` : elle {desc}. "
        f"Deux appels dans l'ordre, « {words[0]} » puis "
        f"« {words[1]} », une ligne « {fn}(<mot>)=<résultat> » "
        f"par appel.",
    ])
    return [_cand(
        "def_call_consistency", "string_function", style, body, code,
        expected, skeleton="defcall_string",
        variant_params={"function": fn, "mode": mode, "words": words},
        copied_values=[fn] + words)]


def _defcall_two_functions(rng):
    style = _style(rng)
    fn_a, fn_b = _fn_names(rng, 2)
    k, c = rng.randint(2, 12), rng.randint(1, 50)
    x, y = rng.sample(range(2, 70), 2)
    # Appels entrelacés : chaque CALL doit viser le bon DEF.
    calls = [(fn_b, x, x * k), (fn_a, x, x + c), (fn_b, y, y * k),
             (fn_a, y, y + c)]
    lines = [f"DEF {fn_a}(n) ->", f"    _retour = n + {c}",
             f"DEF {fn_b}(n) ->", f"    _retour = n * {k}"]
    expected = []
    for idx, (fn, arg, result) in enumerate(calls, start=1):
        lines.append(f"CALL {fn}({arg}) -> r{idx}")
        lines.append(f'! "{fn}({arg})={{r{idx}}}"')
        expected.append(f"{fn}({arg})={result}")
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"Deux fonctions : `{fn_a}` renvoie n + {c} et `{fn_b}` "
        f"renvoie n * {k}. Appelle-les dans cet ordre précis : "
        f"`{fn_b}` avec {x}, `{fn_a}` avec {x}, `{fn_b}` avec {y}, "
        f"`{fn_a}` avec {y}. Après chaque appel, affiche "
        f"« <nom>(<argument>)=<résultat> ».",
        f"Définis `{fn_a}` (n + {c}) et `{fn_b}` (n * {k}) — ne "
        f"confonds pas leurs noms. Quatre appels ordonnés : "
        f"{fn_b}({x}), {fn_a}({x}), {fn_b}({y}), {fn_a}({y}), avec "
        f"une ligne « <nom>(<argument>)=<résultat> » par appel.",
    ])
    return [_cand(
        "def_call_consistency", "two_functions_interleaved", style,
        body, code, expected, skeleton="defcall_two_functions",
        variant_params={"function_a": fn_a, "function_b": fn_b,
                        "k": k, "c": c, "x": x, "y": y},
        copied_values=[fn_a, fn_b, str(k), str(c), str(x), str(y)])]


# ---------------------------------------------------------------------------
# state_preservation_drills : état initial recopié tel quel, une seule mise à
# jour, le reste intact, format de sortie exact. Programmes courts :
# le parse ne doit pas être le goulot de cette catégorie.
# ---------------------------------------------------------------------------

def _state_body(initial_lines: List[str], task: str) -> str:
    return ("Voici le début du programme — conserve ces lignes "
            "exactement telles quelles, dans cet ordre :\n"
            + _block(_prog("\n".join(initial_lines)))
            + "\n" + task)


def _state_update_one(rng):
    style = _style(rng)
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 400) for _ in names]
    idx = rng.randrange(3)
    target = names[idx]
    delta = rng.choice([-1, 1]) * rng.randint(2, 80)
    if values[idx] + delta < 0:
        delta = abs(delta)
    initial = [f"{n} = {v}" for n, v in zip(names, values)]
    final = list(values)
    final[idx] += delta
    signe = "+" if delta >= 0 else "-"
    code = _prog("\n".join(
        initial + [f"{target} = {target} {signe} {abs(delta)}",
                   _print_vars(names)]))
    original = _prog("\n".join(initial + [_print_vars(names)]))
    task = rng.choice([
        f"Ensuite, modifie `{target}` seulement : "
        f"`{target} = {target} {signe} {abs(delta)}`. Les deux autres "
        f"variables gardent leur valeur de départ. Affiche enfin "
        f"`{' '.join('%s=<%s>' % (n, n) for n in names)}`.",
        f"Une seule retouche : `{target}` devient `{target} {signe} "
        f"{abs(delta)}`. Rien d'autre ne change. Termine en affichant "
        f"`{' '.join('%s=<%s>' % (n, n) for n in names)}` sur une ligne.",
    ])
    return [_cand(
        "state_preservation_drills", "update_one_of_three", style,
        _state_body(initial, task), code,
        [" ".join("%s=%d" % pair for pair in zip(names, final))],
        skeleton="state_update_one",
        variant_params={"names": names, "initial": values,
                        "target": target, "delta": delta},
        copied_values=names + [str(v) for v in values]
        + [str(abs(delta))],
        untouched_names=[n for n in names if n != target],
        preserve_lines=initial, original_code=original)]


def _array_print_lines(nom: str) -> List[str]:
    return [f"TAB.LEN {nom} -> n",
            "i = 0",
            "%% i < n ->",
            f"    TAB.GET {nom} -> i -> v",
            '    ! "indice {i} : {v}"',
            "    i = i + 1"]


def _state_append_array(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 300), 4)
    ajout = rng.randint(3, 300)
    initial = [f"TAB {nom} = {', '.join(map(str, vals))}"]
    code = _prog("\n".join(
        initial + [f"TAB.PUSH {nom} -> {ajout}"]
        + _array_print_lines(nom)))
    original = _prog("\n".join(initial + _array_print_lines(nom)))
    task = rng.choice([
        f"Ajoute {ajout} à la fin de `{nom}` avec `TAB.PUSH`, sans "
        f"toucher aux éléments déjà présents ni à leur ordre. "
        f"Affiche ensuite chaque élément sur sa ligne, sous la forme "
        f"« indice <i> : <valeur> » (i à partir de 0).",
        f"Un seul ajout : {ajout} en fin de tableau `{nom}` "
        f"(`TAB.PUSH`). Le préfixe existant reste inchangé. Puis "
        f"parcours le tableau et affiche « indice <i> : <valeur> » "
        f"pour chaque élément.",
    ])
    expected = [f"indice {i} : {v}"
                for i, v in enumerate(vals + [ajout])]
    return [_cand(
        "state_preservation_drills", "append_array_prefix", style,
        _state_body(initial, task), code, expected,
        skeleton="state_append_array",
        variant_params={"array": nom, "initial": vals, "append": ajout},
        copied_values=[nom] + [str(v) for v in vals] + [str(ajout)],
        preserve_lines=initial, original_code=original)]


def _state_string_append(rng):
    style = _style(rng)
    mot_a, mot_b = rng.sample(_WORDS, 2)
    temoin = rng.choice(_VARS)
    temoin_value = rng.randint(5, 300)
    initial = [f'phrase = "{mot_a}"', f"{temoin} = {temoin_value}"]
    phrase = f"{mot_a} {mot_b}"
    code = _prog("\n".join(
        initial + [f'phrase = phrase + " {mot_b}"',
                   "STR.LEN phrase -> longueur",
                   f'! "{{phrase}} ({{longueur}}) {temoin}={{{temoin}}}"']))
    original = _prog("\n".join(
        initial + ["STR.LEN phrase -> longueur",
                   f'! "{{phrase}} ({{longueur}}) {temoin}={{{temoin}}}"']))
    task = rng.choice([
        f"Prolonge `phrase` en lui ajoutant « {mot_b} » (avec une "
        f"espace avant), sans changer le début ni `{temoin}`. "
        f"Affiche « <phrase> (<longueur>) {temoin}=<{temoin}> ».",
        f"Ajoute «  {mot_b} » à la fin de `phrase` par concaténation ; "
        f"le préfixe « {mot_a} » et `{temoin}` restent intacts. "
        f"Affiche la phrase, sa longueur entre parenthèses, puis "
        f"« {temoin}=<{temoin}> ».",
    ])
    return [_cand(
        "state_preservation_drills", "string_append_prefix", style,
        _state_body(initial, task), code,
        [f"{phrase} ({len(phrase)}) {temoin}={temoin_value}"],
        skeleton="state_string_append",
        variant_params={"word_a": mot_a, "word_b": mot_b,
                        "witness": temoin,
                        "witness_value": temoin_value},
        copied_values=[mot_a, mot_b, temoin, str(temoin_value)],
        untouched_names=[temoin],
        preserve_lines=initial, original_code=original)]


def _state_table_set_one(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    vals = rng.sample(range(3, 300), 5)
    idx = rng.randrange(5)
    nouvelle = rng.randint(3, 300)
    while nouvelle == vals[idx]:
        nouvelle = rng.randint(3, 300)
    initial = [f"TAB {nom} = {', '.join(map(str, vals))}"]
    code = _prog("\n".join(
        initial + [f"TAB.SET {nom} -> {idx} -> {nouvelle}"]
        + _array_print_lines(nom)))
    original = _prog("\n".join(initial + _array_print_lines(nom)))
    task = rng.choice([
        f"Remplace uniquement l'élément d'indice {idx} de `{nom}` "
        f"par {nouvelle}, avec `TAB.SET`. Tous les autres éléments "
        f"gardent leur valeur. Affiche ensuite chaque élément sous "
        f"la forme « indice <i> : <valeur> ».",
        f"Une seule case change : l'indice {idx} de `{nom}` devient "
        f"{nouvelle} (`TAB.SET {nom} -> {idx} -> {nouvelle}`). "
        f"Puis affiche le tableau entier, une ligne "
        f"« indice <i> : <valeur> » par élément.",
    ])
    final = list(vals)
    final[idx] = nouvelle
    expected = [f"indice {i} : {v}" for i, v in enumerate(final)]
    return [_cand(
        "state_preservation_drills", "table_set_one_index", style,
        _state_body(initial, task), code, expected,
        skeleton="state_table_set_one",
        variant_params={"array": nom, "initial": vals, "index": idx,
                        "new_value": nouvelle},
        copied_values=[nom] + [str(v) for v in vals]
        + [str(idx), str(nouvelle)],
        preserve_lines=initial, original_code=original)]


def _state_untouched_word_numbers(rng):
    style = _style(rng)
    mot = rng.choice(_WORDS)
    var_a, var_b = rng.sample(_VARS, 2)
    value_a, value_b = rng.randint(5, 300), rng.randint(5, 300)
    delta = rng.randint(2, 90)
    initial = [f'mot = "{mot}"', f"{var_a} = {value_a}",
               f"{var_b} = {value_b}"]
    code = _prog("\n".join(
        initial + [f"{var_a} = {var_a} + {delta}",
                   f'! "{{mot}} : {var_a}={{{var_a}}} '
                   f'{var_b}={{{var_b}}}"']))
    original = _prog("\n".join(
        initial + [f'! "{{mot}} : {var_a}={{{var_a}}} '
                   f'{var_b}={{{var_b}}}"']))
    task = rng.choice([
        f"Ajoute {delta} à `{var_a}` seulement. Le mot et `{var_b}` "
        f"ne changent pas. Affiche « <mot> : {var_a}=<{var_a}> "
        f"{var_b}=<{var_b}> ».",
        f"Seul `{var_a}` bouge : +{delta}. `mot` et `{var_b}` "
        f"restent tels quels. Ligne finale : « <mot> : "
        f"{var_a}=<{var_a}> {var_b}=<{var_b}> ».",
    ])
    return [_cand(
        "state_preservation_drills", "untouched_word_and_number", style,
        _state_body(initial, task), code,
        [f"{mot} : {var_a}={value_a + delta} {var_b}={value_b}"],
        skeleton="state_word_number_untouched",
        variant_params={"word": mot, "var_a": var_a, "var_b": var_b,
                        "value_a": value_a, "value_b": value_b,
                        "delta": delta},
        copied_values=[mot, var_a, var_b, str(value_a), str(value_b),
                       str(delta)],
        untouched_names=["mot", var_b],
        preserve_lines=initial, original_code=original)]


def _state_conditional_update(rng):
    style = _style(rng)
    cond, target, keep = rng.sample(_VARS, 3)
    seuil = rng.randint(50, 400)
    cond_value = seuil + rng.choice([-1, 1]) * rng.randint(0, 100)
    target_value, keep_value = rng.randint(10, 300), rng.randint(10, 300)
    bonus, malus = rng.randint(2, 60), rng.randint(2, 60)
    initial = [f"{cond} = {cond_value}", f"{target} = {target_value}",
               f"{keep} = {keep_value}"]
    final_target = (target_value + bonus if cond_value >= seuil
                    else target_value - malus)
    code = _prog("\n".join(
        initial + [f"~ {cond} >= {seuil} ->",
                   f"    {target} = {target} + {bonus}",
                   "|| ->",
                   f"    {target} = {target} - {malus}",
                   _print_vars([cond, target, keep])]))
    original = _prog("\n".join(
        initial + [_print_vars([cond, target, keep])]))
    task = rng.choice([
        f"Si `{cond}` atteint au moins {seuil}, ajoute {bonus} à "
        f"`{target}` ; sinon retire {malus} à `{target}`. `{cond}` "
        f"et `{keep}` ne sont jamais modifiés. Affiche "
        f"`{cond}=<{cond}> {target}=<{target}> {keep}=<{keep}>`.",
        f"Test sur `{cond}` (seuil {seuil}) : au-dessus, `{target}` "
        f"gagne {bonus} ; en dessous, `{target}` perd {malus}. "
        f"`{keep}` reste intact. Termine par "
        f"`{cond}=<{cond}> {target}=<{target}> {keep}=<{keep}>`.",
    ])
    return [_cand(
        "state_preservation_drills", "conditional_update_only", style,
        _state_body(initial, task), code,
        [f"{cond}={cond_value} {target}={final_target} "
         f"{keep}={keep_value}"],
        skeleton="state_conditional_update",
        variant_params={"cond": cond, "target": target, "keep": keep,
                        "threshold": seuil, "cond_value": cond_value,
                        "bonus": bonus, "malus": malus},
        copied_values=[cond, target, keep, str(cond_value),
                       str(target_value), str(keep_value), str(seuil),
                       str(bonus), str(malus)],
        untouched_names=[cond, keep],
        preserve_lines=initial, original_code=original)]


def _state_loop_one_counter(rng):
    style = _style(rng)
    compteur, temoin = rng.sample(_VARS, 2)
    mot = rng.choice(_WORDS)
    depart = rng.randint(0, 200)
    temoin_value = rng.randint(5, 300)
    pas, count = rng.randint(2, 20), rng.randint(3, 8)
    initial = [f"{compteur} = {depart}", f"{temoin} = {temoin_value}",
               f'mot = "{mot}"']
    code = _prog("\n".join(
        initial + [f"% {count} ->",
                   f"    {compteur} = {compteur} + {pas}",
                   f'! "{{mot}} : {compteur}={{{compteur}}} '
                   f'{temoin}={{{temoin}}}"']))
    original = _prog("\n".join(
        initial + [f'! "{{mot}} : {compteur}={{{compteur}}} '
                   f'{temoin}={{{temoin}}}"']))
    task = rng.choice([
        f"Répète {count} fois : ajoute {pas} à `{compteur}`. "
        f"`{temoin}` et `mot` ne bougent pas pendant la boucle. "
        f"Affiche ensuite « <mot> : {compteur}=<{compteur}> "
        f"{temoin}=<{temoin}> ».",
        f"Boucle de {count} tours qui ne touche que `{compteur}` "
        f"(+{pas} par tour). `{temoin}` et le mot restent intacts. "
        f"Ligne finale : « <mot> : {compteur}=<{compteur}> "
        f"{temoin}=<{temoin}> ».",
    ])
    return [_cand(
        "state_preservation_drills", "loop_updates_one_counter", style,
        _state_body(initial, task), code,
        [f"{mot} : {compteur}={depart + pas * count} "
         f"{temoin}={temoin_value}"],
        skeleton="state_loop_one_counter",
        variant_params={"counter": compteur, "witness": temoin,
                        "word": mot, "start": depart, "step": pas,
                        "count": count},
        copied_values=[compteur, temoin, mot, str(depart),
                       str(temoin_value), str(pas), str(count)],
        untouched_names=[temoin, "mot"],
        preserve_lines=initial, original_code=original)]


def _state_function_preserves(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    var_a, var_b = rng.sample(_VARS, 2)
    mot = rng.choice(_WORDS)
    value_a, value_b = rng.randint(3, 120), rng.randint(3, 300)
    k, c = rng.randint(2, 12), rng.randint(1, 50)
    initial = [f"{var_a} = {value_a}", f"{var_b} = {value_b}",
               f'mot = "{mot}"']
    code = _prog("\n".join(
        initial + [f"DEF {fn}(n) ->",
                   f"    _retour = n * {k} + {c}",
                   f"CALL {fn}({var_a}) -> resultat",
                   f'! "{{mot}} : {var_a}={{{var_a}}} '
                   f'{var_b}={{{var_b}}} resultat={{resultat}}"']))
    # Référence « sans la fonction » : l'état initial seul, dont la
    # sortie doit différer de la trace attendue.
    original = _prog("\n".join(
        initial + [_print_vars([var_a, var_b])]))
    task = rng.choice([
        f"Définis ensuite `{fn}` (elle renvoie n * {k} + {c}), "
        f"appelle-la avec `{var_a}` et range le résultat dans "
        f"`resultat`, sans modifier `{var_a}`, `{var_b}` ni `mot`. "
        f"Affiche « <mot> : {var_a}=<{var_a}> {var_b}=<{var_b}> "
        f"resultat=<resultat> ».",
        f"Ajoute la fonction `{fn}` (n * {k} + {c}) après l'état "
        f"initial, calcule `resultat` à partir de `{var_a}`, et "
        f"laisse l'état initial intact. Ligne finale : « <mot> : "
        f"{var_a}=<{var_a}> {var_b}=<{var_b}> resultat=<resultat> ».",
    ])
    return [_cand(
        "state_preservation_drills", "function_preserves_state", style,
        _state_body(initial, task), code,
        [f"{mot} : {var_a}={value_a} {var_b}={value_b} "
         f"resultat={value_a * k + c}"],
        skeleton="state_function_preserves",
        variant_params={"function": fn, "var_a": var_a, "var_b": var_b,
                        "word": mot, "k": k, "c": c},
        copied_values=[fn, var_a, var_b, mot, str(value_a),
                       str(value_b), str(k), str(c)],
        untouched_names=[var_a, var_b, "mot"],
        preserve_lines=initial, original_code=original)]


# ---------------------------------------------------------------------------
# composed_instruction : étapes composées et ordonnées.
# ---------------------------------------------------------------------------

def _composed_loop_filter_report(rng):
    style = _style(rng)
    person = rng.choice(_PEOPLE)
    depart = rng.randint(0, 60)
    count = rng.randint(12, 30)
    d = rng.choice([3, 4, 5, 6, 7])
    retenus = [i for i in range(depart + 1, depart + count + 1)
               if i % d == 0]
    besoin = rng.randint(1, 8)
    verdict = "quota atteint" if len(retenus) >= besoin else "quota manqué"
    code = _prog(
        f"i = {depart}\ncompteur = 0\nsomme = 0\n"
        f"% {count} ->\n"
        "    i = i + 1\n"
        f"    ~ i % {d} == 0 ->\n"
        "        compteur = compteur + 1\n"
        "        somme = somme + i\n"
        f'! "{person} : multiples={{compteur}} somme={{somme}}"\n'
        f"~ compteur >= {besoin} ->\n"
        '    ! "quota atteint"\n'
        "|| ->\n"
        '    ! "quota manqué"')
    body = rng.choice([
        f"En trois temps : 1) parcours les nombres de {depart + 1} à "
        f"{depart + count} avec une boucle ; 2) compte ceux qui sont "
        f"divisibles par {d} et calcule leur somme ; 3) affiche "
        f"« {person} : multiples=<compte> somme=<somme> », puis "
        f"« quota atteint » si le compte atteint {besoin}, sinon "
        f"« quota manqué ».",
        f"Boucle sur {depart + 1}..{depart + count}, filtre les "
        f"multiples de {d}, compte-les et additionne-les. Rapport "
        f"final : « {person} : multiples=<compte> somme=<somme> » "
        f"suivi du verdict par rapport à {besoin} (« quota atteint » "
        f"ou « quota manqué »).",
    ])
    return [_cand(
        "composed_instruction", "loop_filter_count_report", style,
        body, code,
        [f"{person} : multiples={len(retenus)} somme={sum(retenus)}",
         verdict],
        skeleton="composed_loop_filter_report",
        variant_params={"person": person, "start": depart,
                        "count": count, "divisor": d, "need": besoin},
        # Les bornes de l'intervalle sont dans la consigne ; le code
        # les encode en départ + nombre de tours, donc seuls la
        # personne, le diviseur et le quota sont « recopiés » tels quels.
        copied_values=[person, str(d), str(besoin)])]


def _composed_function_loop_filter(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    k, c = rng.randint(2, 9), rng.randint(0, 30)
    count = rng.randint(5, 12)
    seuil = rng.randint(20, 120)
    results = [i * k + c for i in range(1, count + 1)]
    retenus = [r for r in results if r >= seuil]
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        "i = 0\ncompteur = 0\nsomme = 0\n"
        f"% {count} ->\n"
        "    i = i + 1\n"
        f"    CALL {fn}(i) -> resultat\n"
        f"    ~ resultat >= {seuil} ->\n"
        "        compteur = compteur + 1\n"
        "        somme = somme + resultat\n"
        f'! "{fn} : retenus={{compteur}} somme={{somme}}"')
    body = rng.choice([
        f"Définis `{fn}` (n * {k} + {c}). Avec une boucle, appelle "
        f"`{fn}` pour i de 1 à {count} ; compte les résultats qui "
        f"atteignent au moins {seuil} et calcule leur somme. "
        f"Affiche « {fn} : retenus=<compte> somme=<somme> ».",
        f"Fonction `{fn}` : n * {k} + {c}. Applique-la à chaque i "
        f"de 1 à {count} dans une boucle, filtre les résultats "
        f">= {seuil}, puis rapporte « {fn} : retenus=<compte> "
        f"somme=<somme> ».",
    ])
    return [_cand(
        "composed_instruction", "function_loop_filter", style, body,
        code, [f"{fn} : retenus={len(retenus)} somme={sum(retenus)}"],
        skeleton="composed_function_loop_filter",
        variant_params={"function": fn, "k": k, "c": c,
                        "count": count, "threshold": seuil},
        copied_values=[fn, str(k), str(c), str(count), str(seuil)])]


def _composed_array_condition_report(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    vals = [rng.randint(3, 200) for _ in range(rng.randint(5, 8))]
    seuil = rng.choice([40, 60, 80, 100, 130])
    retenus = [v for v in vals if v >= seuil]
    besoin = rng.randint(1, 6)
    verdict = "série validée" if len(retenus) >= besoin else "série rejetée"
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
        f'! "{nom} : retenus={{compteur}}/{{n}} somme={{somme}}"\n'
        f"~ compteur >= {besoin} ->\n"
        '    ! "série validée"\n'
        "|| ->\n"
        '    ! "série rejetée"')
    body = rng.choice([
        f"Tableau `{nom}` : {', '.join(map(str, vals))}. Parcours-le "
        f"et compte les valeurs >= {seuil}, avec leur somme. "
        f"Affiche « {nom} : retenus=<compte>/<taille> "
        f"somme=<somme> », puis « série validée » si le compte "
        f"atteint {besoin}, sinon « série rejetée ».",
        f"Stocke {', '.join(map(str, vals))} dans `{nom}`. Filtre "
        f"les valeurs qui atteignent {seuil} (compte et somme), "
        f"rapporte « {nom} : retenus=<compte>/<taille> "
        f"somme=<somme> », et conclus par « série validée » ou "
        f"« série rejetée » selon que le compte atteint {besoin}.",
    ])
    return [_cand(
        "composed_instruction", "array_condition_report", style, body,
        code,
        [f"{nom} : retenus={len(retenus)}/{len(vals)} "
         f"somme={sum(retenus)}", verdict],
        skeleton="composed_array_filter_report",
        variant_params={"array": nom, "values": vals,
                        "threshold": seuil, "need": besoin},
        copied_values=[nom, str(seuil), str(besoin)]
        + [str(v) for v in vals])]


def _composed_sequential_trace(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    depart = rng.randint(5, 120)
    ajout = rng.randint(3, 60)
    facteur = rng.randint(2, 6)
    retrait = rng.randint(2, 80)
    ajout2 = rng.randint(3, 60)
    etapes = [depart + ajout,
              (depart + ajout) * facteur,
              (depart + ajout) * facteur - retrait,
              (depart + ajout) * facteur - retrait + ajout2]
    ops = [f"{var} = {var} + {ajout}", f"{var} = {var} * {facteur}",
           f"{var} = {var} - {retrait}", f"{var} = {var} + {ajout2}"]
    lines = [f"{var} = {depart}"]
    for idx, op in enumerate(ops, start=1):
        lines.append(op)
        lines.append(f'! "étape {idx} : {var}={{{var}}}"')
    code = _prog("\n".join(lines))
    body = rng.choice([
        f"`{var}` démarre à {depart}. Applique ces étapes dans "
        f"l'ordre, en affichant « étape <numéro> : {var}=<{var}> » "
        f"après chacune : 1) ajoute {ajout} ; 2) multiplie par "
        f"{facteur} ; 3) retire {retrait} ; 4) ajoute {ajout2}.",
        f"Trace séquentielle sur `{var}` (départ {depart}) : "
        f"+{ajout}, puis ×{facteur}, puis -{retrait}, puis "
        f"+{ajout2}. Après chaque étape, une ligne « étape "
        f"<numéro> : {var}=<valeur> », numérotée de 1 à 4.",
    ])
    expected = [f"étape {i} : {var}={v}"
                for i, v in enumerate(etapes, start=1)]
    return [_cand(
        "composed_instruction", "sequential_trace", style, body, code,
        expected, skeleton="composed_sequential_steps",
        variant_params={"var": var, "start": depart, "add": ajout,
                        "factor": facteur, "subtract": retrait,
                        "add2": ajout2},
        copied_values=[var, str(depart), str(ajout), str(facteur),
                       str(retrait), str(ajout2)])]


def _composed_string_scan_report(rng):
    style = _style(rng)
    person = rng.choice(_PEOPLE)
    word = rng.choice(_WORDS)
    lettre = (rng.choice(sorted(set(word))) if rng.random() < 0.75
              else rng.choice("zqxywk"))
    compte = word.count(lettre)
    verdict = "lettre fréquente" if compte >= 2 else "lettre rare"
    code = _prog(
        f'mot = "{word}"\n'
        "STR.LEN mot -> n\n"
        "i = 0\ncompteur = 0\n"
        "%% i < n ->\n"
        "    j = i + 1\n"
        "    STR.SLICE mot -> i -> j -> lettre\n"
        f'    ~ lettre == "{lettre}" ->\n'
        "        compteur = compteur + 1\n"
        "    i = i + 1\n"
        f'! "{person} : {word} contient {{compteur}} fois '
        f'la lettre {lettre}"\n'
        "~ compteur >= 2 ->\n"
        '    ! "lettre fréquente"\n'
        "|| ->\n"
        '    ! "lettre rare"')
    body = rng.choice([
        f"{person} étudie le mot « {word} » : parcours-le lettre par "
        f"lettre (`STR.SLICE` dans une boucle WHILE) et compte les "
        f"occurrences de « {lettre} ». Affiche « {person} : {word} "
        f"contient <compte> fois la lettre {lettre} », puis "
        f"« lettre fréquente » si le compte atteint 2, sinon "
        f"« lettre rare ».",
        f"Mot imposé : « {word} », lettre cherchée : « {lettre} ». "
        f"Compte ses occurrences en scannant le mot, rapporte "
        f"« {person} : {word} contient <compte> fois la lettre "
        f"{lettre} », et conclus « lettre fréquente » (au moins 2) "
        f"ou « lettre rare ».",
    ])
    return [_cand(
        "composed_instruction", "string_scan_report", style, body,
        code,
        [f"{person} : {word} contient {compte} fois "
         f"la lettre {lettre}", verdict],
        skeleton="composed_string_scan",
        variant_params={"person": person, "word": word,
                        "letter": lettre},
        copied_values=[person, word, lettre])]


def _composed_nested_grid(rng):
    style = _style(rng)
    label = rng.choice(_LABEL_PHRASES)
    lignes, colonnes = rng.randint(2, 6), rng.randint(2, 6)
    base = rng.randint(0, 25)
    total = sum(i * j + base
                for i in range(1, lignes + 1)
                for j in range(1, colonnes + 1))
    code = _prog(
        "total = 0\ncellules = 0\ni = 0\n"
        f"% {lignes} ->\n"
        "    i = i + 1\n"
        "    j = 0\n"
        f"    % {colonnes} ->\n"
        "        j = j + 1\n"
        f"        total = total + i * j + {base}\n"
        "        cellules = cellules + 1\n"
        f'! "{label} : cellules={{cellules}} total={{total}}"')
    body = rng.choice([
        f"Grille de {lignes} lignes et {colonnes} colonnes, deux "
        f"boucles imbriquées : pour i de 1 à {lignes} et j de 1 à "
        f"{colonnes}, ajoute i * j + {base} à `total` et compte les "
        f"cellules. Affiche « {label} : cellules=<compte> "
        f"total=<total> ».",
        f"Avec deux boucles imbriquées ({lignes} × {colonnes}), "
        f"accumule i * j + {base} dans `total` en comptant les "
        f"cellules visitées. Rapport : « {label} : "
        f"cellules=<compte> total=<total> ».",
    ])
    return [_cand(
        "composed_instruction", "nested_grid_accumulator", style,
        body, code,
        [f"{label} : cellules={lignes * colonnes} total={total}"],
        skeleton="composed_nested_grid",
        variant_params={"label": label, "rows": lignes,
                        "cols": colonnes, "base": base},
        copied_values=[label, str(lignes), str(colonnes), str(base)])]


def _composed_while_function(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    var = rng.choice(_VARS_ASCII)
    step = rng.randint(3, 25)
    depart = rng.randint(0, 120)
    cible = depart + rng.randint(30, 220)
    valeur, tours = depart, 0
    while valeur < cible:
        valeur += step
        tours += 1
    code = _prog(
        f"DEF {fn}(n) ->\n    _retour = n + {step}\n"
        f"{var} = {depart}\ntours = 0\n"
        f"%% {var} < {cible} ->\n"
        f"    CALL {fn}({var}) -> {var}\n"
        "    tours = tours + 1\n"
        f'! "cible {cible} : tours={{tours}} {var}={{{var}}}"')
    body = rng.choice([
        f"`{fn}` renvoie n + {step}. `{var}` démarre à {depart} : "
        f"tant que `{var}` est inférieur à {cible}, applique "
        f"`{fn}` à `{var}` et compte un tour. Affiche ensuite "
        f"« cible {cible} : tours=<tours> {var}=<{var}> ».",
        f"Fonction `{fn}` (n + {step}) et boucle WHILE : pars de "
        f"`{var}` = {depart}, répète `CALL {fn}({var}) -> {var}` "
        f"jusqu'à atteindre {cible}, puis rapporte « cible {cible} "
        f": tours=<tours> {var}=<valeur> ».",
    ])
    return [_cand(
        "composed_instruction", "while_function_steps", style, body,
        code, [f"cible {cible} : tours={tours} {var}={valeur}"],
        skeleton="composed_while_function",
        variant_params={"function": fn, "var": var, "step": step,
                        "start": depart, "target": cible},
        copied_values=[fn, var, str(step), str(depart), str(cible)])]


def _composed_array_build_filter(rng):
    style = _style(rng)
    nom = rng.choice(_ARRAYS)
    count = rng.randint(4, 9)
    k, base = rng.randint(2, 12), rng.randint(0, 40)
    valeurs = [i * k + base for i in range(1, count + 1)]
    seuil = rng.choice(valeurs) if rng.random() < 0.7 else \
        rng.randint(min(valeurs), max(valeurs))
    retenus = [v for v in valeurs if v >= seuil]
    code = _prog(
        f"TAB.CREATE {nom}\n"
        "i = 0\n"
        f"% {count} ->\n"
        "    i = i + 1\n"
        f"    valeur = i * {k} + {base}\n"
        f"    TAB.PUSH {nom} -> valeur\n"
        f"TAB.LEN {nom} -> n\n"
        "i = 0\ncompteur = 0\nsomme = 0\n"
        "%% i < n ->\n"
        f"    TAB.GET {nom} -> i -> v\n"
        f"    ~ v >= {seuil} ->\n"
        "        compteur = compteur + 1\n"
        "        somme = somme + v\n"
        "    i = i + 1\n"
        '! "taille={n} retenus={compteur} somme={somme}"')
    body = rng.choice([
        f"Deux phases : 1) crée le tableau vide `{nom}` "
        f"(`TAB.CREATE`) et remplis-le avec i * {k} + {base} pour i "
        f"de 1 à {count} (`TAB.PUSH`) ; 2) parcours-le et compte "
        f"les valeurs >= {seuil}, avec leur somme. Affiche "
        f"« taille=<taille> retenus=<compte> somme=<somme> ».",
        f"Construis `{nom}` par ajouts successifs : i * {k} + {base} "
        f"pour i de 1 à {count}. Puis filtre les valeurs qui "
        f"atteignent {seuil} et rapporte « taille=<taille> "
        f"retenus=<compte> somme=<somme> ».",
    ])
    return [_cand(
        "composed_instruction", "array_build_then_filter", style,
        body, code,
        [f"taille={count} retenus={len(retenus)} "
         f"somme={sum(retenus)}"],
        skeleton="composed_build_filter",
        variant_params={"array": nom, "count": count, "k": k,
                        "base": base, "threshold": seuil},
        copied_values=[nom, str(count), str(k), str(base),
                       str(seuil)])]


# ---------------------------------------------------------------------------
# diagnostics_repair : part volontairement faible (5 %). Même format de
# réponse : intro courte qui nomme l'erreur + programme complet corrigé.
# ---------------------------------------------------------------------------

def _repair(style, subcategory, spec, broken, fixed, expected, intro,
            **kwargs):
    body = (f"{spec} Voici le programme fautif :\n{_block(broken)}\n"
            f"Trouve l'erreur et renvoie le programme complet corrigé.")
    return [_cand("diagnostics_repair", subcategory, style, body, fixed,
                  expected, intro=intro, broken_code=broken, **kwargs)]


def _repair_wrong_call_name(rng):
    style = _style(rng)
    fn = _fn_name(rng)
    # Nom fautif : autre suffixe, donc fonction inconnue à l'exécution.
    while True:
        wrong = _fn_name(rng)
        if wrong != fn and wrong not in fn and fn not in wrong:
            break
    k, c, arg = rng.randint(2, 14), rng.randint(1, 60), rng.randint(2, 70)
    broken = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {wrong}({arg}) -> r\n"
        f'! "{fn}({arg})={{r}}"')
    fixed = _prog(
        f"DEF {fn}(n) ->\n    _retour = n * {k} + {c}\n"
        f"CALL {fn}({arg}) -> r\n"
        f'! "{fn}({arg})={{r}}"')
    spec = rng.choice([
        f"Objectif : définir `{fn}` (n * {k} + {c}), l'appeler avec "
        f"{arg} et afficher « {fn}({arg})=<résultat> ». Le programme "
        f"ci-dessous plante.",
        f"Ce programme devrait appeler `{fn}` avec {arg} et afficher "
        f"« {fn}({arg})=<résultat> », mais il échoue dès l'appel.",
    ])
    return _repair(
        style, "wrong_call_name", spec, broken, fixed,
        [f"{fn}({arg})={arg * k + c}"],
        f"L'appel vise `{wrong}`, qui n'existe pas : la fonction "
        f"définie s'appelle `{fn}`. Voici le programme corrigé :",
        skeleton="repair_call_name",
        variant_params={"function": fn, "wrong_name": wrong,
                        "k": k, "c": c, "arg": arg},
        copied_values=[fn, str(k), str(c), str(arg)],
        forbidden_values=[wrong])


def _repair_wrong_value(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    correct = rng.randint(5, 250)
    wrong = rng.randint(500, 999)
    pas, count = rng.randint(2, 20), rng.randint(3, 8)
    broken = _prog(
        f"{var} = {wrong}\n% {count} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'! "{var} final={{{var}}}"')
    fixed = _prog(
        f"{var} = {correct}\n% {count} ->\n"
        f"    {var} = {var} + {pas}\n"
        f'! "{var} final={{{var}}}"')
    spec = rng.choice([
        f"Objectif : `{var}` démarre à {correct} (pas {wrong}), on "
        f"lui ajoute {pas} pendant {count} tours, puis on affiche "
        f"« {var} final=<{var}> ». La sortie actuelle est fausse.",
        f"La valeur de départ imposée pour `{var}` est {correct} ; "
        f"ensuite +{pas}, {count} fois, et « {var} final=<valeur> ». "
        f"Le programme ci-dessous part d'une autre valeur.",
    ])
    return _repair(
        style, "wrong_copied_value", spec, broken, fixed,
        [f"{var} final={correct + pas * count}"],
        f"La valeur de départ était {wrong} au lieu de {correct}. "
        f"Voici le programme corrigé :",
        skeleton="repair_wrong_value",
        variant_params={"var": var, "correct": correct, "wrong": wrong,
                        "step": pas, "count": count},
        copied_values=[var, str(correct), str(pas), str(count)],
        forbidden_values=[str(wrong)])


def _repair_clobbered_state(rng):
    style = _style(rng)
    names = rng.sample(_VARS, 3)
    values = [rng.randint(5, 350) for _ in names]
    idx = rng.randrange(3)
    target = names[idx]
    clobbered = names[(idx + 1) % 3]
    delta = rng.randint(2, 70)
    initial = [f"{n} = {v}" for n, v in zip(names, values)]
    final = list(values)
    final[idx] += delta
    broken = _prog("\n".join(
        initial + [f"{target} = {target} + {delta}",
                   f"{clobbered} = 0",
                   _print_vars(names)]))
    fixed = _prog("\n".join(
        initial + [f"{target} = {target} + {delta}",
                   _print_vars(names)]))
    spec = rng.choice([
        f"État de départ : {', '.join('%s = %d' % p for p in zip(names, values))}. "
        f"Il faut ajouter {delta} à `{target}` seulement et afficher "
        f"`{' '.join('%s=<%s>' % (n, n) for n in names)}`. Le "
        f"programme ci-dessous écrase une variable qui devait rester "
        f"intacte.",
        f"On part de {', '.join('%s = %d' % p for p in zip(names, values))} ; "
        f"seul `{target}` augmente de {delta}, puis on affiche "
        f"`{' '.join('%s=<%s>' % (n, n) for n in names)}`. "
        f"Quelque chose cloche dans la version ci-dessous.",
    ])
    return _repair(
        style, "clobbered_state", spec, broken, fixed,
        [" ".join("%s=%d" % pair for pair in zip(names, final))],
        f"Le programme remettait `{clobbered}` à zéro alors qu'il "
        f"devait rester intact. Voici le programme corrigé :",
        skeleton="repair_clobbered_state",
        variant_params={"names": names, "initial": values,
                        "target": target, "clobbered": clobbered,
                        "delta": delta},
        copied_values=names + [str(v) for v in values] + [str(delta)],
        untouched_names=[n for n in names if n != target],
        preserve_lines=initial)


def _repair_swapped_labels(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    seuil = rng.randint(50, 450)
    value = seuil + rng.choice([-1, 1]) * rng.randint(0, 110)
    oui, non = rng.choice(_LABEL_PAIRS)
    broken = _prog(
        f"{var} = {value}\n"
        f"~ {var} >= {seuil} ->\n"
        f'    ! "{non} : {{{var}}}"\n'
        "|| ->\n"
        f'    ! "{oui} : {{{var}}}"')
    fixed = _prog(
        f"{var} = {value}\n"
        f"~ {var} >= {seuil} ->\n"
        f'    ! "{oui} : {{{var}}}"\n'
        "|| ->\n"
        f'    ! "{non} : {{{var}}}"')
    verdict = oui if value >= seuil else non
    spec = rng.choice([
        f"Objectif : `{var}` vaut {value} ; si `{var}` atteint au "
        f"moins {seuil}, afficher « {oui} : <{var}> », sinon "
        f"« {non} : <{var}> ». Le programme ci-dessous affiche le "
        f"mauvais message.",
        f"Messages imposés : « {oui} : <{var}> » quand `{var}` "
        f"({value}) atteint {seuil}, « {non} : <{var}> » sinon. "
        f"La version ci-dessous les a intervertis.",
    ])
    return _repair(
        style, "swapped_branch_labels", spec, broken, fixed,
        [f"{verdict} : {value}"],
        "Les étiquettes des deux branches étaient échangées. Voici "
        "le programme corrigé :",
        skeleton="repair_swapped_labels",
        variant_params={"var": var, "value": value, "threshold": seuil,
                        "label_oui": oui, "label_non": non},
        copied_values=[var, str(value), str(seuil), oui, non])


def _repair_off_by_one(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    depart = rng.randint(0, 150)
    pas = rng.randint(2, 20)
    count = rng.randint(3, 9)
    def body(n):
        return (f"{var} = {depart}\n% {n} ->\n"
                f"    {var} = {var} + {pas}\n"
                f'    ! "{var}={{{var}}}"')
    broken = _prog(body(count - 1))
    fixed = _prog(body(count))
    trace = [f"{var}={depart + pas * i}" for i in range(1, count + 1)]
    spec = rng.choice([
        f"Objectif : `{var}` démarre à {depart}, on ajoute {pas} à "
        f"chaque tour pendant {count} tours en affichant "
        f"« {var}=<{var}> » à chaque tour. Il manque une ligne à la "
        f"sortie du programme ci-dessous.",
        f"Il faut {count} tours (+{pas} par tour, départ {depart} "
        f"dans `{var}`), une ligne « {var}=<valeur> » par tour. "
        f"Le programme ci-dessous s'arrête trop tôt.",
    ])
    return _repair(
        style, "off_by_one_loop", spec, broken, fixed, trace,
        f"La boucle tournait {count - 1} fois au lieu de {count}. "
        f"Voici le programme corrigé :",
        skeleton="repair_off_by_one",
        variant_params={"var": var, "start": depart, "step": pas,
                        "count": count},
        copied_values=[var, str(depart), str(pas), str(count)])


def _repair_missing_indent(rng):
    style = _style(rng)
    var = rng.choice(_VARS)
    seuil = rng.randint(50, 400)
    value = seuil + rng.randint(0, 120)
    oui, _non = rng.choice(_LABEL_PAIRS)
    broken = _prog(
        f"{var} = {value}\n"
        f"~ {var} >= {seuil} ->\n"
        f'! "{oui} : {{{var}}}"')
    fixed = _prog(
        f"{var} = {value}\n"
        f"~ {var} >= {seuil} ->\n"
        f'    ! "{oui} : {{{var}}}"')
    spec = rng.choice([
        f"Objectif : afficher « {oui} : <{var}> » quand `{var}` "
        f"({value}) atteint au moins {seuil}. Le programme "
        f"ci-dessous ne démarre même pas.",
        f"`{var}` vaut {value}, seuil {seuil} : le message "
        f"« {oui} : <{var}> » doit s'afficher dans le bloc du test. "
        f"La version ci-dessous est rejetée par le moteur.",
    ])
    return _repair(
        style, "repair_indent_missing_v3", spec, broken, fixed,
        [f"{oui} : {value}"],
        "La ligne d'affichage n'était pas indentée dans le bloc du "
        "test. Voici le programme corrigé :",
        skeleton="repair_missing_indent",
        variant_params={"var": var, "value": value, "threshold": seuil,
                        "label": oui},
        copied_values=[var, str(value), str(seuil), oui])


# ---------------------------------------------------------------------------
# Registre, quotas, génération atomique par groupe, split par groupe.
# ---------------------------------------------------------------------------

_BUILDERS: Dict[str, List[Callable]] = {
    "contrastive": [
        _contrast_threshold_value, _contrast_label_swap,
        _contrast_function_name, _contrast_loop_step_or_count,
        _contrast_array_values, _contrast_word_person,
        _contrast_operator, _contrast_update_target],
    "value_copying": [
        _copy_numbers_distractors, _copy_name_label_exact,
        _copy_word_distractor, _copy_array_order, _copy_override_value,
        _copy_function_name_args, _copy_threshold_bonus,
        _copy_separator_join],
    "def_call_consistency": [
        _defcall_ordered_calls, _defcall_two_args_order,
        _defcall_recursive, _defcall_name_not_distractor,
        _defcall_function_in_loop, _defcall_guard_calls,
        _defcall_string_function, _defcall_two_functions],
    "state_preservation_drills": [
        _state_update_one, _state_append_array, _state_string_append,
        _state_table_set_one, _state_untouched_word_numbers,
        _state_conditional_update, _state_loop_one_counter,
        _state_function_preserves],
    "composed_instruction": [
        _composed_loop_filter_report, _composed_function_loop_filter,
        _composed_array_condition_report, _composed_sequential_trace,
        _composed_string_scan_report, _composed_nested_grid,
        _composed_while_function, _composed_array_build_filter],
    "diagnostics_repair": [
        _repair_wrong_call_name, _repair_wrong_value,
        _repair_clobbered_state, _repair_swapped_labels,
        _repair_off_by_one, _repair_missing_indent],
}


def scaled_quotas(total: int) -> Dict[str, int]:
    """Quotas proportionnels aux quotas par défaut, somme exacte.

    Répartition déterministe au plus fort reste, comme en v2. Les
    quotas de ``contrastive`` comptent des exemples, pas des groupes ;
    la génération tronque le dernier groupe si nécessaire pour
    respecter le compte exact."""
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


def _record(cand: CandidateV3, p_hash: str, c_hash: str,
            o_hash: str) -> dict:
    return {
        "id": "",  # attribué après mélange déterministe des groupes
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
        "generator_family": "train-v3/%s/%s" % (
            cand.category, cand.subcategory),
        "source": "synthetic:shion_data/synthetic_v3.py templates "
                  "(generator v3), execution-verified "
                  "(tree-walker + VM)",
        "license": "GPL-3.0 (repo license); synthetic template output",
        # Métadonnées de conditionnement / contraste.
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
                     ) -> Tuple[List[dict], dict]:
    """Génère le jeu v3 vérifié. Déterministe à graine donnée.

    Retourne (enregistrements JSONL, statistiques). Disjonction par
    empreintes vis-à-vis de l'évaluation PR #3 : tout candidat dont
    l'empreinte de consigne ou de trace attendue est dans le jeu
    public est rejeté, et son groupe contrastif entier avec lui.
    Les groupes acceptés sont mélangés atomiquement (les variantes
    restent voisines dans le fichier, et ``contrast_group`` permet
    un split qui ne les sépare jamais)."""
    quotas = dict(QUOTAS if quotas is None else quotas)
    unknown = set(quotas) - set(_BUILDERS)
    if unknown:
        raise ValueError("catégories inconnues : %s" % sorted(unknown))
    if any(q < 0 for q in quotas.values()):
        raise ValueError("quotas négatifs interdits")
    eval_prompt_hashes = eval_prompt_hashes or set()
    eval_output_hashes = eval_output_hashes or set()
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
        "rejected_groups": 0, "contrast_groups": 0,
        "group_sizes": {},
        "by_category": {}, "by_subcategory": {},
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
            elif (len({p for p, _c, _o in hashes}) != len(group)
                    or len({c for _p, c, _o in hashes}) != len(group)
                    or any(p in seen_prompts or c in seen_codes
                           for p, c, _o in hashes)):
                reason = "duplicates_removed"
            if reason is not None:
                stats[reason] += len(group)
                stats["rejected_groups"] += 1
                continue
            failed = [c for c in group if not _candidate_ok(c)]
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
                group_id = "cg-%06d" % group_counter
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
            size_key = str(len(group))
            stats["group_sizes"][size_key] = \
                stats["group_sizes"].get(size_key, 0) + 1
            units.append(unit)
            accepted += len(group)
            stats["accepted"] += len(group)
    rng.shuffle(units)
    records = [record for unit in units for record in unit]
    for index, record in enumerate(records, start=1):
        record["id"] = "uvi-train-v7-v3-%05d" % index
    return records, stats


def group_aware_split(records: List[dict], val_fraction: float = 0.1,
                      seed: int = DEFAULT_SEED
                      ) -> Tuple[List[dict], List[dict]]:
    """Split train/val déterministe qui ne sépare jamais un groupe.

    Les enregistrements sans ``contrast_group`` forment chacun leur
    propre groupe. La taille de validation vise
    ``round(len(records) * val_fraction)`` et peut la dépasser de
    ``group_size - 1`` au plus, puisque les groupes sont entiers."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction doit être dans [0, 1)")
    groups: Dict[str, List[dict]] = {}
    for record in records:
        key = record.get("contrast_group") or record["id"]
        groups.setdefault(key, []).append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = round(len(records) * val_fraction)
    val_keys: Set[str] = set()
    val_count = 0
    for key in keys:
        if val_count >= target:
            break
        val_keys.add(key)
        val_count += len(groups[key])
    train = [r for r in records
             if (r.get("contrast_group") or r["id"]) not in val_keys]
    val = [r for r in records
           if (r.get("contrast_group") or r["id"]) in val_keys]
    return train, val


def build_manifest(stats: dict, seed: int, file_sha256: str,
                   eval_info: Optional[dict],
                   extra: Optional[dict] = None) -> dict:
    manifest = {
        "dataset": "shion_data/data/train_v7_v3.jsonl",
        "training_only": True,
        "not_for_evaluation": True,
        "grammar": "uvi-v7-indent",
        "generator": "shion_data/synthetic_v3.py",
        "generator_version": GENERATOR_VERSION,
        "subcategory_count": len(stats["by_subcategory"]),
        "seed": seed,
        "example_count": stats["accepted"],
        "default_quotas": QUOTAS,
        "category_rationale": CATEGORY_RATIONALE,
        "by_category": stats["by_category"],
        "by_subcategory": stats["by_subcategory"],
        "contrast_groups": stats["contrast_groups"],
        "group_sizes": stats["group_sizes"],
        "generator_family_separation": {
            "train_families": list(TRAIN_GENERATOR_FAMILIES),
            "eval_families_excluded": list(
                EVAL_GENERATOR_FAMILIES_EXCLUDED),
            "statement": (
                "train generator families (synthetic_v3 templates/"
                "skeletons) are disjoint from eval generator families "
                "(PR #3): no shared category/subcategory names, "
                "skeletons or phrasings; skills overlap by design, "
                "templates do not. Eval public file used only for "
                "prompt/output digest rejection, in addition to this "
                "family separation."),
        },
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
            "broken/original code fails or differs where present"),
        "deduplication": "by prompt_sha256 and code_sha256; contrast "
                         "groups accepted/rejected atomically",
        "provenance": (
            "100% synthetic templates in synthetic_v3.py; no external "
            "data, no historical corpus read or trained on, eval set "
            "used only for prompt/output digest rejection"),
        "file_sha256": file_sha256,
    }
    if extra:
        manifest.update(extra)
    if eval_info is not None:
        manifest["eval_disjointness"] = eval_info
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère les données synthétiques UVI v7 v3 "
                    "(conditionnement ; TRAINING-ONLY).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="graine déterministe (défaut v3 : %d)"
                             % DEFAULT_SEED)
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help="nombre total d'exemples ; quotas mis à l'échelle "
             "proportionnellement (défaut : %d)" % DEFAULT_COUNT)
    parser.add_argument(
        "--eval-tasks", default="",
        help="chemin vers eval_v7/tasks_public.jsonl (PR #3, jeu figé "
             "épinglé uniquement) ; seules ses empreintes sont lues, "
             "pour la disjonction")
    parser.add_argument(
        "--eval-digests",
        default=str(Path(__file__).resolve().parent / "data"
                    / "eval_digests.json"),
        help="empreintes publiques d'évaluation commitées (défaut: "
             "%(default)s ; ignoré si --eval-tasks est fourni)")
    parser.add_argument(
        "--out-dir", default=str(Path(__file__).resolve().parent),
        help="dossier shion_data de sortie")
    args = parser.parse_args(argv)

    # Disjonction OBLIGATOIRE contre le jeu figé PR #3 épinglé
    # (revue Ylan PR #8 : pas de génération non filtrée en silence,
    # pas d'autre jeu). Par défaut les empreintes publiques commitées.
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
    eval_prompt_hashes, eval_output_hashes, eval_count = \
        load_eval_digests(eval_source)
    eval_info = {
            "eval_tasks_file": Path(eval_source).name,
            "eval_tasks_sha256": PINNED_EVAL_TASKS_SHA256,
            "eval_source_commit": PINNED_EVAL_SOURCE_COMMIT,
            "eval_task_count": eval_count,
            "method": ("reject candidate (and its whole contrast "
                       "group) if prompt_sha256 in eval prompt hashes "
                       "or expected_output_sha256 in eval "
                       "expected-output hashes; public file used only "
                       "for digests"),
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

    out_dir = Path(args.out_dir)
    jsonl_path = out_dir / "data" / "train_v7_v3.jsonl"
    file_sha256 = write_jsonl(records, jsonl_path)
    extra = dataset_size_stats(records, jsonl_path.stat().st_size)
    manifest = build_manifest(stats, args.seed, file_sha256, eval_info,
                              extra=extra)
    manifest_path = out_dir / "data" / "train_v7_v3_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("generation_seconds=%.2f" % elapsed, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
