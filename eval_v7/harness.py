"""Harnais de notation du jeu d'évaluation UVI v7 (EVAL-ONLY).

Notation par exécution, pas par ressemblance textuelle. Réponse
acceptée : le script UVI brut, ou un bloc Markdown UVI unique (la
prose autour est tolérée dans ce cas). L'en-tête est ``@UVI`` seul —
qui sélectionne la grammaire indentée par défaut sur v7-dev — ou
``@UVI`` suivi de la directive explicite de compatibilité
``@SYNTAX INDENT``. ``@SYNTAX LEGACY`` (et toute autre directive)
est refusé, de même que plusieurs blocs de code.

Le code candidat, non fiable, n'est jamais exécuté dans ce
processus : il passe par ``eval_v7.constrained`` (allowlist AST,
sous-processus borné en temps/mémoire/sortie, effets d'hôte
interdits). La parité tree-walker/VM est rapportée comme métrique
séparée (``vm_agree``), mais le verdict de fidélité VM
(``vm_faithful``) conditionne la réussite : la VM doit terminer
sans trap, produire sa propre trace conforme à l'empreinte
attendue et, le cas échéant, l'état final attendu. Un interpréteur
vert avec une VM divergente ou en trap ne passe donc pas. La parité
des programmes de référence reste vérifiée séparément, côté
générateur.

Critères :

- sortie : empreinte SHA-256 de la trace produite comparée à
  l'empreinte attendue (engagement, pas un secret — voir README) ;
- conservation d'état : métrique séparée (``state_preserved``).
  Les valeurs ET les types des variables à préserver sont comparés
  en fin d'exécution (tree-walker et VM), pas la présence des
  lignes initiales dans le texte (rapportée à part,
  ``state_lines_present``). Le mode d'entrée fait partie du contrat
  de la tâche (``input_mode``) :
  * ``bench_provided`` — le banc injecte les entrées (valeurs de la
    tâche, puis deux variantes perturbées de même type) juste après
    l'en-tête, AVANT le code candidat, sans supprimer ni réécrire
    aucune instruction du candidat. L'état final — interpréteur ET
    VM, à chaque entrée — doit suivre l'entrée : muter, réinitialiser
    ou restaurer une constante échoue, y compris quand la première
    affectation de premier niveau est précisément la mutation
    interdite ;
  * ``standalone`` (défaut, tâches historiques sans ``input_mode``)
    — le script candidat original est noté tel quel. Sans entrées
    séparées fournies par le contrat, la couverture multi-entrées
    est non vérifiable : ``state_preserved`` = ``null``,
    ``state_verified`` faux, jamais comptée comme préservée (une
    mutation déjà visible à l'entrée nominale reste un échec
    vérifié).
  ``state_inputs_checked`` compte les entrées effectivement
  vérifiées. Pour les tâches qui exigent une couverture d'état, la
  couverture complète (3 entrées vérifiées) conditionne le score
  de fidélité : couverture incomplète ⇒ ``vm_faithful`` faux et
  tâche non réussie, même si la trace nominale est conforme.
  En mode ``bench_provided``, l'état final COMPLET des variables du
  contrat est en outre engagé par empreinte, par variante
  (``expected_final_state_variant_sha256``), et comparé — type,
  contenu et longueur, interpréteur ET VM — à chaque entrée :
  vérifier seulement le préfixe préservé d'un tableau laissait
  passer un programme qui n'ajoute rien en affichant ``n=4`` en dur
  (rejeu Ylan, issue #1, 18 déc. 2026). Sans ces empreintes,
  l'état final est non vérifié et la fidélité n'est pas accordée.
  Aucune instruction particulière n'est imposée : seul l'état
  final compte, quelle que soit la voie autorisée par la consigne ;
- diagnostics : la réparation (code corrigé qui s'exécute et
  produit la trace attendue, ``repair_passed``) est distinguée de
  l'identification du diagnostic (type + ligne,
  ``diagnostic_check``). Sans le fichier privé des réponses, ce
  dernier critère est ``null`` / non vérifié et n'est jamais compté
  comme vérifié ; ``fully_verified`` ne vaut vrai que si tous les
  critères applicables ont été vérifiés.

- conformité structurelle : indicateur SÉPARÉ
  (``structural_compliance``), ajouté après la revue Ylan de la
  PR #3 (18 déc. 2026, contrôle de portée : 10 scripts sans la
  fonction demandée et 10 sans la boucle demandée passaient
  ``vm_faithful``/``fully_verified`` avec les mêmes sorties et
  états que les 20 conformes). ``vm_faithful`` et
  ``fully_verified`` décrivent le comportement exécuté vérifié
  (sorties, état, diagnostic le cas échéant), PAS le respect de
  toutes les consignes : un programme déroulé à la main avec la
  bonne trace reste fidèle au sens VM, et les anciens scores ne
  doivent pas être relus comme des scores de conformité aux
  consignes. Les constructions requises viennent du champ
  explicite optionnel ``required_constructs`` de la tâche quand
  il est présent (jeux futurs/privés), sinon elles sont dérivées
  de la sous-catégorie et de la consigne publiques (tâches et
  empreintes figées inchangées) : ``loop``, ``while_loop``,
  ``nested_loops``, ``function`` (définition ET appel, du nom
  imposé quand la consigne le nomme). Détection sur l'AST dans le
  worker contraint (les entrées injectées par le banc ne
  contiennent ni boucle ni fonction). ``structural_compliance``
  vaut ``null`` (non applicable) quand aucune construction n'est
  imposée, ``false`` quand elle est imposée mais absente — y
  compris code absent ou non parsable, compté au dénominateur.
  Il ne conditionne ni ``vm_faithful``, ni ``passed``, ni
  ``fully_verified``, dont les définitions sont inchangées. Sa
  limite propre : il atteste la présence des nœuds, pas leur
  usage sémantique (une fonction définie et appelée dont le
  résultat est ignoré reste « présente »).

Backend attendu : tout objet exposant `complete(prompt,
remember=False) -> str`. Backends intégrés : `stub` (réponse vide,
sanity check) et `shion-nano` (modèle local livré dans le dépôt, si
NumPy est présent).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import time
from typing import Dict, List, Optional, Tuple

from eval_v7.constrained import encode_value, run_constrained
from eval_v7.generator import output_digest, read_jsonl, state_digest

_FENCE = re.compile(r"^```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)^```[ \t]*$",
                    re.MULTILINE | re.DOTALL)
_PRESERVE_SCALAR = re.compile(
    r"^((?:[^\W\d]|_)\w*)\s*=\s*(.+)$", re.UNICODE)
_PRESERVE_TAB = re.compile(
    r"^TAB\s+((?:[^\W\d]|_)\w*)\s*=\s*(.+)$", re.UNICODE)


def _header_error(code: str) -> str:
    lines = code.splitlines()
    if not lines or lines[0] != "@UVI":
        return "en-tête @UVI attendu en première ligne"
    if len(lines) > 1 and lines[1].startswith("@SYNTAX"):
        if lines[1] == "@SYNTAX LEGACY":
            return "@SYNTAX LEGACY refusé : grammaire indentée v7 requise"
        if lines[1] != "@SYNTAX INDENT":
            return "directive @SYNTAX inconnue refusée"
    return ""


def extract_code(response: str) -> Optional[str]:
    """Script brut ou bloc UVI unique ; None si absent/ambigu/refusé."""
    code, _error = _extract(response or "")
    return code


def _extract(response: str) -> Tuple[Optional[str], str]:
    blocks = _FENCE.findall(response)
    if blocks:
        if len(blocks) > 1:
            return None, "plusieurs blocs de code : un bloc UVI unique requis"
        language, body = blocks[0]
        if language.lower() not in ("", "uvi"):
            return None, "bloc de code non-UVI refusé"
        code = body.strip("\n") + "\n"
    else:
        if "```" in response:
            return None, "bloc de code mal formé"
        code = response.strip("\n").strip() + "\n" if response.strip() \
            else ""
        if not code:
            return None, "réponse vide : aucun programme UVI"
    error = _header_error(code)
    if error:
        return None, error
    return code, ""


# ---------------------------------------------------------------------------
# Conservation d'état : valeurs + types en fin d'exécution, entrées multiples.
# ---------------------------------------------------------------------------

def _literal(text: str):
    return ast.literal_eval(text.strip())


def _preserve_spec(task: dict) -> List[dict]:
    """Variables à préserver, dérivées des lignes publiques de la tâche.

    Chaque entrée : nom, valeur initiale attendue, préfixe seulement
    (tableau initial d'une tâche d'ajout : les éléments existants
    doivent survivre, la taille peut croître)."""
    spec = []
    for line in task.get("must_preserve_lines") or []:
        tab = _PRESERVE_TAB.match(line.strip())
        scalar = _PRESERVE_SCALAR.match(line.strip())
        try:
            if tab:
                spec.append({"name": tab.group(1), "prefix": False,
                             "value": [_literal(part) for part in
                                       _split_top(tab.group(2))]})
            elif scalar:
                spec.append({"name": scalar.group(1), "prefix": False,
                             "value": _literal(scalar.group(2))})
        except (ValueError, SyntaxError):
            continue
    if task.get("category") == "state_conservation":
        known = {entry["name"] for entry in spec}
        for line in (task.get("context_code") or "").splitlines():
            tab = _PRESERVE_TAB.match(line.strip())
            if tab and tab.group(1) not in known:
                try:
                    spec.append({"name": tab.group(1), "prefix": True,
                                 "value": [_literal(part) for part in
                                           _split_top(tab.group(2))]})
                except (ValueError, SyntaxError):
                    continue
    return spec


def _split_top(text: str) -> List[str]:
    parts, depth, quote, start = [], 0, "", 0
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _typed_equal(actual, expected) -> bool:
    """Comparaison valeur + type sur l'encodage de constrained."""
    return actual == encode_value(expected)


def _state_matches(variables: dict, spec: List[dict]) -> bool:
    for entry in spec:
        actual = variables.get(entry["name"])
        if actual is None:
            return False
        if entry["prefix"]:
            if actual.get("type") != "list":
                return False
            prefix = encode_value(entry["value"])["value"]
            if actual["value"][:len(prefix)] != prefix:
                return False
        elif not _typed_equal(actual, entry["value"]):
            return False
    return True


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


def _input_mode(task: dict) -> str:
    """Mode d'entrée du contrat ; historique sans champ = standalone."""
    return task.get("input_mode") or "standalone"


def _context_inputs(task: dict, spec: List[dict]) -> List[dict]:
    """Entrées séparées du contrat (context_code), à injecter telles
    quelles. Les variables à préserver sont marquées : elles seules
    sont perturbées aux variantes 1 et 2."""
    preserved = {entry["name"]: entry for entry in spec}
    inputs = []
    seen = set()
    for line in (task.get("context_code") or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("@"):
            continue
        tab = _PRESERVE_TAB.match(stripped)
        scalar = _PRESERVE_SCALAR.match(stripped)
        try:
            if tab:
                name = tab.group(1)
                value = [_literal(part)
                         for part in _split_top(tab.group(2))]
                is_tab = True
            elif scalar:
                name = scalar.group(1)
                value = _literal(scalar.group(2))
                is_tab = False
            else:
                continue
        except (ValueError, SyntaxError):
            continue
        if name in seen:
            continue
        seen.add(name)
        inputs.append({"name": name, "value": value, "tab": is_tab,
                       "preserve": name in preserved,
                       "prefix": bool(preserved.get(name, {})
                                      .get("prefix"))})
    for entry in spec:
        if entry["name"] not in seen:
            inputs.append({"name": entry["name"], "value": entry["value"],
                           "tab": isinstance(entry["value"], list),
                           "preserve": True, "prefix": entry["prefix"]})
    return inputs


def _bench_inputs(task: dict, code: str, spec: List[dict],
                  variant: int) -> Tuple[str, List[dict]]:
    """Injecte les entrées du banc avant le candidat, sans rien
    supprimer : chaque instruction du candidat reste en place, y
    compris une première affectation qui serait précisément la
    mutation interdite (régression Ylan, issue #1 : `stock =
    stock + 5` doit sortir 17/24/30 pour les entrées 12/19/25,
    jamais être effacée par la transformation)."""
    lines = code.splitlines()
    header = 2 if len(lines) > 1 and lines[1] == "@SYNTAX INDENT" else 1
    injected = []
    new_spec = []
    for entry in _context_inputs(task, spec):
        value = entry["value"]
        if entry["preserve"] and variant:
            value = _perturbed(value, variant)
        if entry["tab"]:
            injected.append("TAB %s = %s" % (
                entry["name"],
                ", ".join(_uvi_literal(v) for v in value)))
        else:
            injected.append("%s = %s" % (entry["name"],
                                         _uvi_literal(value)))
        if entry["preserve"]:
            new_spec.append({"name": entry["name"],
                             "prefix": entry["prefix"], "value": value})
    return ("\n".join(lines[:header] + injected + lines[header:]) + "\n",
            new_spec)


def _final_state_matches(run: dict, spec: List[dict],
                         expected_digest: str) -> Tuple[bool, bool]:
    """État final COMPLET des variables du contrat vs empreinte
    engagée, interpréteur et VM séparément. L'encodage typé rend la
    comparaison exacte : type, contenu et longueur des tableaux
    (un ajout manquant, en trop ou de mauvaise valeur/type échoue,
    même si le préfixe préservé et la trace sont conformes)."""
    names = [entry["name"] for entry in spec]

    def _digest(variables):
        if any(name not in variables for name in names):
            return None
        return state_digest({name: variables[name] for name in names})

    interp = _digest(run.get("variables") or {}) == expected_digest
    vm = bool(run.get("vm_completed") is True
              and run.get("vm_trapped") is None
              and _digest(run.get("vm_variables") or {})
              == expected_digest)
    return interp, vm


def _check_state(task: dict, code: str, first_run: dict,
                 mode: str) -> dict:
    spec = _preserve_spec(task)
    if not spec:
        return {"state_preserved": None, "state_verified": False,
                "state_lines_present": None, "state_inputs_checked": 0,
                "vm_state_preserved": None,
                "variant_output_checked": 0,
                "variant_output_match": None,
                "final_state_checked": 0, "final_state_match": None}
    preserve = task.get("must_preserve_lines") or []
    lines_present = all(line in code for line in preserve) \
        if preserve else None

    def _both(run, expected):
        interp = _state_matches(run.get("variables") or {}, expected)
        vm = bool(run.get("vm_completed") is True
                  and run.get("vm_trapped") is None
                  and _state_matches(run.get("vm_variables") or {},
                                     expected))
        return interp, vm

    interp_ok, vm_ok = _both(first_run, spec)
    # État final complet engagé par variante (rejeu Ylan 18 déc.) :
    # le seul préfixe préservé laissait passer « aucun ajout, n=4 en
    # dur » sur append_preserve_existing. Comparé dès l'entrée
    # nominale, puis à chaque variante, dans les deux moteurs.
    final_hashes = task.get("expected_final_state_variant_sha256") \
        or []
    final_checked = 0
    final_match = True if len(final_hashes) >= 3 else None
    if mode == "bench_provided" and final_match is not None:
        final_checked = 1
        f_interp, f_vm = _final_state_matches(
            first_run, spec, final_hashes[0])
        interp_ok = interp_ok and f_interp
        vm_ok = vm_ok and f_vm
        final_match = bool(f_interp and f_vm)
    ok = interp_ok and vm_ok
    checked = 1
    if mode != "bench_provided":
        # Script standalone noté tel quel : une seule entrée possible.
        # Un échec sur l'original est un échec vérifié ; un succès
        # reste non vérifié en multi-entrée (couverture incomplète),
        # jamais rapporté comme préservé.
        if not ok:
            return {"state_preserved": False, "state_verified": True,
                    "state_lines_present": lines_present,
                    "state_inputs_checked": checked,
                    "vm_state_preserved": vm_ok,
                    "variant_output_checked": 0,
                    "variant_output_match": None,
                    "final_state_checked": 0,
                    "final_state_match": None}
        return {"state_preserved": None, "state_verified": False,
                "state_lines_present": lines_present,
                "state_inputs_checked": checked,
                "vm_state_preserved": None,
                "variant_output_checked": 0,
                "variant_output_match": None,
                "final_state_checked": 0,
                "final_state_match": None}
    # Sorties par variante (rejeu Ylan 18 déc.) : comparer seulement
    # la sortie nominale laisse passer `! 12` pour « afficher le
    # stock fourni » (12/12/12 au lieu de 12/19/25). Les empreintes
    # de sortie des deux variantes font partie du contrat ; sans
    # elles, la sortie n'est vérifiée qu'au nominal et la fidélité
    # complète n'est pas accordée.
    variant_hashes = task.get("expected_output_variant_sha256") or []
    variant_checked = 0
    variant_match = True if len(variant_hashes) >= 3 else None
    if ok:
        for variant in (1, 2):
            variant_code, variant_spec = _bench_inputs(
                task, code, spec, variant)
            run = run_constrained(variant_code)
            checked += 1
            if not run["run"]:
                ok = False
                vm_ok = False
                if variant_match is not None:
                    variant_match = False
                if final_match is not None:
                    final_match = False
                break
            interp_ok, variant_vm_ok = _both(run, variant_spec)
            if final_match is not None:
                final_checked += 1
                f_interp, f_vm = _final_state_matches(
                    run, spec, final_hashes[variant])
                interp_ok = interp_ok and f_interp
                variant_vm_ok = variant_vm_ok and f_vm
                final_match = bool(final_match and f_interp and f_vm)
            vm_ok = vm_ok and variant_vm_ok
            if variant_match is not None:
                variant_checked += 1
                if not (output_digest(run["output"])
                        == variant_hashes[variant]
                        and run.get("vm_completed") is True
                        and run["vm_trapped"] is None
                        and output_digest(run["vm_output"])
                        == variant_hashes[variant]):
                    variant_match = False
            if not (interp_ok and variant_vm_ok):
                ok = False
                break
    return {"state_preserved": ok,
            "state_verified": checked == 3 or not ok,
            "state_lines_present": lines_present,
            "state_inputs_checked": checked,
            "vm_state_preserved": vm_ok,
            "variant_output_checked": variant_checked,
            "variant_output_match": variant_match,
            "final_state_checked": final_checked,
            "final_state_match": final_match}


# ---------------------------------------------------------------------------
# Conformité structurelle (indicateur séparé, revue Ylan PR #3).
# ---------------------------------------------------------------------------

# Constructions imposées par sous-catégorie du jeu figé. Dérivées
# des consignes publiques, sans modifier tâches ni empreintes.
_REQUIRED_BY_SUBCATEGORY = {
    "function_loop_accumulate": ("function", "loop"),
    "loop_filter_count": ("loop",),
    "decrement_preserve_identity": ("loop",),
    "function_reads_state": ("function",),
    "nested_loops_pairs": ("nested_loops",),
    "sequential_calls": ("function",),
    "while_threshold_labels": ("while_loop",),
    "duplicate_parameter": ("function",),
    "write_function": ("function",),
    "complete_function": ("function",),
}
_FUNCTION_NAME = re.compile(
    r"fonction\s+`((?:[^\W\d]|_)\w*)`", re.UNICODE)
_KNOWN_CONSTRUCTS = ("loop", "while_loop", "nested_loops", "function")


def _required_constructs(task: dict) -> List[str]:
    # Champ explicite optionnel (jeux futurs/privés) : prioritaire,
    # y compris vide (= rien d'imposé). Le jeu figé publié n'en
    # porte pas : on dérive alors de la sous-catégorie/consigne.
    explicit = task.get("required_constructs")
    if isinstance(explicit, (list, tuple)):
        return [name for name in explicit
                if name in _KNOWN_CONSTRUCTS]
    required = list(_REQUIRED_BY_SUBCATEGORY.get(
        task.get("subcategory", ""), ()))
    instruction = task.get("instruction") or ""
    # Repli sur la consigne pour les tâches hors table (mêmes
    # formulations que le jeu figé).
    if "boucles imbriquées" in instruction \
            and "nested_loops" not in required:
        required.append("nested_loops")
    if "boucle WHILE" in instruction and "while_loop" not in required:
        required.append("while_loop")
    if ("une fonction" in instruction
            or "la fonction" in instruction
            or "Définis une fonction" in instruction) \
            and "function" not in required:
        required.append("function")
    return required


def _structural(task: dict, run: dict) -> dict:
    required = _required_constructs(task)
    constructs = run.get("constructs") or {}
    present = {
        "loop": bool(constructs.get("loop")),
        "while_loop": bool(constructs.get("while_loop")),
        "nested_loops": bool(constructs.get("nested_loops")),
    }
    defs = constructs.get("function_defs") or []
    calls = constructs.get("function_calls") or []
    named = _FUNCTION_NAME.search(task.get("instruction") or "")
    if named:
        present["function"] = named.group(1) in defs \
            and named.group(1) in calls
    else:
        present["function"] = bool(set(defs) & set(calls))
    # Null seulement si rien n'est imposé (non applicable). Si une
    # construction est imposée, un code absent ou non parsable ne
    # l'utilise pas : false, compté au dénominateur du rapport.
    compliance = None if not required else all(
        present[name] for name in required)
    return {"required_constructs": required,
            "constructs_present": present,
            "structural_compliance": compliance,
            "required_construct_used": compliance}


# ---------------------------------------------------------------------------
# Notation d'une réponse.
# ---------------------------------------------------------------------------

def score_response(task: dict, response: str,
                   answer: Optional[dict] = None) -> dict:
    result = {
        "id": task["id"], "category": task["category"],
        "subcategory": task.get("subcategory", ""),
        "has_code": False, "v7_header": False, "parse": False,
        "allowlisted": False, "constrained": True, "run": False,
        "vm_agree": False, "output_match": False,
        "vm_output_match": False, "vm_completed": False,
        "vm_faithful": False,
        "state_preserved": None, "state_verified": False,
        "vm_state_preserved": None, "state_lines_present": None,
        "state_inputs_checked": 0,
        "variant_output_checked": 0, "variant_output_match": None,
        "final_state_checked": 0, "final_state_match": None,
        "input_mode": _input_mode(task),
        "required_constructs": _required_constructs(task),
        "constructs_present": {name: False
                               for name in _KNOWN_CONSTRUCTS},
        # Sans code exploitable : false si une construction est
        # imposée, null (non applicable) sinon.
        "structural_compliance": (
            False if _required_constructs(task) else None),
        "required_construct_used": (
            False if _required_constructs(task) else None),
        "repair_passed": None, "diagnostic_check": None,
        "diagnostic_verified": False, "fully_verified": False,
        "passed": False, "error": "",
    }
    code, error = _extract(response or "")
    if code is None:
        result["error"] = error
        if task["category"] == "diagnostics":
            result["repair_passed"] = False
        return result
    result["has_code"] = True
    result["v7_header"] = True  # _extract a validé @UVI (+ INDENT optionnel)

    # Mode bench_provided : entrées du banc injectées avant le
    # candidat intact dès l'exécution principale (variante 0 =
    # valeurs de la tâche). Mode standalone : le script original
    # est noté tel quel, sans transformation.
    spec = _preserve_spec(task)
    if spec and _input_mode(task) == "bench_provided":
        run = run_constrained(_bench_inputs(task, code, spec, 0)[0])
    else:
        run = run_constrained(code)
    result.update(_structural(task, run))
    result["parse"] = bool(run["parse"])
    result["allowlisted"] = bool(run["allowlisted"])
    result["run"] = bool(run["run"])
    result["vm_completed"] = bool(run.get("vm_completed") is True
                                  and run["vm_trapped"] is None)
    result["vm_agree"] = bool(
        result["vm_completed"]
        and run["vm_output"] == run["output"])
    result["output_match"] = bool(
        run["run"]
        and output_digest(run["output"]) == task["expected_output_sha256"])
    # Verdict de fidélité VM : sa propre trace, terminée sans trap.
    # L'état VM est ajouté après le contrôle de conservation.
    # Sans preuve de fin d'exécution VM (et parse/run), une trace
    # VM vide par défaut ne vaut pas trace conforme : 0148.
    result["vm_output_match"] = bool(
        result["parse"] and result["allowlisted"] and result["run"]
        and result["vm_completed"]
        and output_digest(run["vm_output"])
        == task["expected_output_sha256"])
    if run["error"]:
        result["error"] = str(run["error"])[:200]
    elif run["diagnostics"]:
        result["error"] = str(run["diagnostics"][0]["message"])[:200]

    if run["run"]:
        result.update(_check_state(task, code, run, _input_mode(task)))
    elif _preserve_spec(task):
        result["state_preserved"] = False
        result["state_verified"] = True
        result["vm_state_preserved"] = False
        if _input_mode(task) == "bench_provided":
            result["final_state_match"] = False
    # Couverture complète exigée pour la fidélité des tâches qui
    # demandent une conservation d'état : non vérifiée != fidèle.
    # Inclut l'état final complet engagé par variante (3 entrées,
    # deux moteurs) : sans empreintes, pas de fidélité.
    coverage_ok = (not spec
                   or (result["state_verified"]
                       and result["state_inputs_checked"] == 3
                       and result["vm_state_preserved"] is True
                       and result["variant_output_checked"] == 2
                       and result["variant_output_match"] is True
                       and result["final_state_checked"] == 3
                       and result["final_state_match"] is True))
    result["vm_faithful"] = bool(
        result["parse"] and result["run"] and result["vm_completed"]
        and result["vm_output_match"] and coverage_ok
        and result["vm_state_preserved"] is not False)

    code_ok = bool(result["parse"] and result["allowlisted"]
                   and result["run"] and result["output_match"]
                   and result["vm_faithful"] and coverage_ok
                   and result["state_preserved"] is not False)
    if task["category"] == "diagnostics":
        result["repair_passed"] = code_ok
        if answer is not None and answer.get("diagnostic"):
            diag = answer["diagnostic"]
            text = response or ""
            result["diagnostic_check"] = bool(
                diag["kind"] in text
                and re.search(r"ligne\s*%d\b" % diag["line"], text,
                              re.IGNORECASE))
            result["diagnostic_verified"] = True
    result["passed"] = code_ok and result["diagnostic_check"] is not False
    result["fully_verified"] = bool(
        result["passed"]
        and (not _preserve_spec(task) or result["state_verified"])
        and (task["category"] != "diagnostics"
             or result["diagnostic_verified"]))
    return result


class StubBackend:
    nom_affichage = "stub"

    def complete(self, prompt, remember=False):
        return ""


class ShionNanoBackend:
    nom_affichage = "shion-nano"

    def __init__(self):
        from pathlib import Path
        from shion.engine import ShionEngine
        weights = (Path(__file__).resolve().parent.parent
                   / "shion" / "weights" / "shion-nano")
        self._engine = ShionEngine.from_preset(str(weights),
                                               "shion-nano")

    def complete(self, prompt, remember=False):
        return self._engine.chat([], prompt, max_new_tokens=200)


def run_eval(backend, tasks: List[dict],
             answers: Optional[Dict[str, dict]] = None) -> dict:
    answers = answers or {}
    started = time.time()
    results = []
    for task in tasks:
        try:
            response = backend.complete(task["instruction"],
                                        remember=False)
        except Exception as exc:
            scored = score_response(task, "", answers.get(task["id"]))
            scored["error"] = "backend: %s" % exc
            results.append(scored)
            continue
        results.append(score_response(task, response,
                                      answers.get(task["id"])))
    by_category: Dict[str, dict] = {}
    for r in results:
        bucket = by_category.setdefault(r["category"], {
            "total": 0, "passed": 0, "fully_verified": 0, "parse": 0,
            "allowlisted": 0, "run": 0, "output_match": 0,
            "vm_agree": 0, "vm_faithful": 0,
            "state_checked": 0, "state_preserved": 0,
            "state_unverified": 0,
            "repair_passed": 0, "diagnostic_checked": 0,
            "diagnostic_passed": 0, "diagnostic_unverified": 0,
            "structural_required": 0, "structural_compliant": 0})
        bucket["total"] += 1
        for key in ("passed", "fully_verified", "parse", "allowlisted",
                    "run", "output_match", "vm_agree", "vm_faithful"):
            bucket[key] += 1 if r[key] else 0
        if r["state_preserved"] is not None:
            bucket["state_checked"] += 1
            bucket["state_preserved"] += 1 if r["state_preserved"] else 0
        elif r["state_inputs_checked"]:
            bucket["state_unverified"] += 1
        if r.get("structural_compliance") is not None:
            bucket["structural_required"] += 1
            bucket["structural_compliant"] += \
                1 if r["structural_compliance"] else 0
        if r["category"] == "diagnostics":
            bucket["repair_passed"] += 1 if r["repair_passed"] else 0
            if r["diagnostic_verified"]:
                bucket["diagnostic_checked"] += 1
                bucket["diagnostic_passed"] += \
                    1 if r["diagnostic_check"] else 0
            else:
                bucket["diagnostic_unverified"] += 1
    for bucket in by_category.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["total"]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    return {
        "backend": getattr(backend, "nom_affichage",
                           type(backend).__name__),
        "total": total, "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "fully_verified": sum(1 for r in results if r["fully_verified"]),
        "by_category": by_category,
        "duration_s": round(time.time() - started, 2),
        "results": results,
    }


def format_report(report: dict) -> str:
    lines = ["Éval UVI v7 — backend : %s" % report["backend"],
             "Global : %d/%d réussies (%.1f %%) en %.2f s — "
             "%d entièrement vérifiées"
             % (report["passed"], report["total"],
                100 * report["pass_rate"], report["duration_s"],
                report.get("fully_verified", report["passed"]))]
    for cat in sorted(report["by_category"]):
        b = report["by_category"][cat]
        lines.append("  %-24s %3d/%3d  (%.1f %%)  parse=%d run=%d "
                     "sortie=%d parité_VM=%d fidélité_VM=%d"
                     % (cat, b["passed"], b["total"],
                        100 * b["pass_rate"], b["parse"], b["run"],
                        b["output_match"], b["vm_agree"],
                        b.get("vm_faithful", 0)))
        if b.get("state_checked") or b.get("state_unverified"):
            lines.append("      conservation d'état (valeurs+types, "
                         "entrées du banc, interpréteur+VM) : %d/%d "
                         "vérifiées, %d non vérifiées"
                         % (b["state_preserved"], b["state_checked"],
                            b.get("state_unverified", 0)))
        if b.get("structural_required"):
            lines.append("      conformité structurelle (indicateur "
                         "séparé, hors vm_faithful) : %d/%d"
                         % (b["structural_compliant"],
                            b["structural_required"]))
        if cat == "diagnostics":
            lines.append("      réparation : %d/%d ; diagnostic "
                         "(type+ligne) : %d/%d vérifiés, %d non vérifiés"
                         % (b["repair_passed"], b["total"],
                            b["diagnostic_passed"],
                            b["diagnostic_checked"],
                            b["diagnostic_unverified"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Note un backend sur le jeu d'évaluation UVI v7.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--answers", default="",
                        help="fichier privé des réponses (optionnel)")
    parser.add_argument("--backend", choices=["stub", "shion-nano"],
                        default="stub")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    tasks = read_jsonl(args.tasks)
    if args.limit:
        tasks = tasks[:args.limit]
    answers = {}
    if args.answers:
        answers = {a["id"]: a for a in read_jsonl(args.answers)}
    backend = StubBackend() if args.backend == "stub" \
        else ShionNanoBackend()
    report = run_eval(backend, tasks, answers)
    print(format_report(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
