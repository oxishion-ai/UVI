"""Diagnostic distinct du verrou DEF+WHILE (Axel 2026-12-20).

Triplet 11/12 avec rappel, boucles DEF+WHILE 0/3 malgré
parse 3/3. Ce lot neuf isole borne, seuil, croissance et
variable de retour. Aucun recyclage des 24 cas initiaux,
des 6 cas boucles ni des 12 cas triplet. Plan seulement :
aucune génération avant revue Ylan, aucun entraînement,
7B référence externe uniquement, Shion désactivé.
"""
from __future__ import annotations

import hashlib
import json
import re

from shion_data.contract_ablation_panel import normalized_signature
from shion_data.loop_failure_diagnostic_panel import (
    _parameter_controls)
from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "while-lock-diagnostic-dev-2026-12-20"
SEED = 20261261
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = (
    "while_boundary_steps_named",
    "while_threshold_crossing_named",
    "while_growth_steps_named",
    "while_remainder_named",
)
REQUIRED = {c: ("function", "while_loop") for c in CATEGORIES}
_CTX = (
    "Laboratoire fictif, exercice inédit : écris un programme "
    "UVI unique en syntaxe indentée. Respecte la signature "
    "imposée au caractère près et n'affiche que les deux "
    "résultats demandés, chacun sur sa ligne. ")
GROUPED_REMINDER = (
    " Rappel groupé : en-tête `DEF Nom(...) ->`, boucle "
    "WHILE `%% condition ->`, corps indenté de 4 espaces, "
    "`_retour = ...` dans la fonction, puis "
    "`CALL Nom(...) -> x` et `! x`.")
INVARIANT_REMINDER = GROUPED_REMINDER + (
    " Invariant WHILE : avant d'écrire, fixe la condition "
    "d'arrêt exacte (borne incluse ou exclue), la variable "
    "de condition modifiée à chaque tour dans le corps, "
    "l'accumulateur éventuel et la variable finalement "
    "renvoyée ; le corps doit faire progresser la condition "
    "vers sa sortie.")

PROTOCOL = {
    "panel_version": PANEL_VERSION,
    "origin": "Axel 2026-12-20 : triplet 11/12 avec rappel "
              "(_retour 3/3, combiné 3/3), DEF+WHILE 0/3 "
              "malgré parse 3/3 ; attaquer le verrou WHILE, "
              "dernier cas CALL secondaire",
    "cases": 12,
    "cases_per_family": 3,
    "families": {
        "while_boundary_steps_named":
            "borne >= incluse, nombre de retraits complets",
        "while_threshold_crossing_named":
            "montée jusqu'au franchissement strict du seuil",
        "while_growth_steps_named":
            "doublements jusqu'à atteindre ou dépasser la cible",
        "while_remainder_named":
            "même progression, retour du reste et non des tours",
    },
    "conditions_per_case": ["grouped_reminder",
                            "grouped_plus_invariant"],
    "condition_order": "alterné par cas, figé au manifeste",
    "generations_max": 24,
    "backend": "Qwen2.5-Coder-7B référence externe uniquement, "
               "hors UVI ; décodage épinglé greedy, plafond "
               "192 tokens, contexte 2048, 1 slot, no warmup, "
               "seed 1234, timeout 180 s/cas, limite 90 min",
    "primary_diagnostic": [
        "parse", "run", "vm_faithful_dev", "full_compliance",
        "while_in_imposed_def", "condition_operator",
        "condition_variables", "condition_var_updated_in_body",
        "accumulator_updated_in_body", "return_variable",
        "first_gap_class", "vm_behavior_class",
        "vm_error_code", "tree_walker_error_code",
        "first_output_gap_index",
        "raw_first_syntax_error_id",
        "format_only_recoverable_parse",
        "semantic_failed_probe",
        "semantic_probe_diagnostics"],
    "first_gap_classes": [
        "not_parsed", "while_missing_or_misplaced",
        "condition_wrong", "condition_var_not_updated",
        "accumulator_wrong", "return_wrong",
        "execution_stop", "trace_mismatch_despite_form",
        "compliant"],
    "reading": "échec surtout sans invariant et succès avec "
               "= invariant/borne non spontané ; échec des "
               "deux bras avec condition et mises à jour "
               "correctes = composition sémantique/VM ; "
               "arrêts = progression non garantie ; trace "
               "fausse malgré forme correcte = calcul/borne. "
               "12 cas de développement, pas de généralisation",
    "bound_isolation": "chaque cas atteint l'égalité "
                         "borne sur les appels affichés et "
                         "la base sémantique ; mutant "
                         "strict/inclusif rejeté 12/12",
    "zero_turn": "entrée dédiée condition fausse au départ "
                 "par exercice (Ylan 6431807684), sonde "
                 "ajoutée sans remplacement du candidat ; "
                 "pré-exécuter le corps une fois avant la "
                 "boucle doit échouer 12/12, références "
                 "conservées",
    "one_turn": "appel à exactement un tour par exercice "
                "(Ylan 6431960870) : reste/retraits "
                "(2*pas-1,pas), montée (cible-1,cible,pas), "
                "doublement (cible-1,cible) cible>2 ; le "
                "mutant conditionnel deux copies du corps "
                "avant le WHILE, correct à zéro tour, doit "
                "échouer 12/12, références conservées ; "
                "égalité et variations par paramètre "
                "gardées",
    "sequencing": "lot apparié Piko seul futur essai réel ; "
                  "4 cas Ylan témoins indépendants, sans "
                  "modèle ; aucun doublon",
    "semantic_controls": "parameter_controls Ylan : base hors "
                         "exemples + une variation "
                         "discriminante par paramètre + "
                         "sondes zéro et un tour, "
                         "fail-closed, "
                         "exécutions séparées",
    "exclusions": [
        "24 cas initiaux non recyclés",
        "6 cas boucles non recyclés",
        "12 cas triplet non recyclés",
        "aucun réentraînement à l'aveugle",
        "7B référence externe hors UVI uniquement",
        "main intacte, rien fusionné, banc figé fermé",
        "Shion désactivé",
        "CALL secondaire, hors ce lot"],
    "budget": {"retries": 0, "repairs": 0, "training": 0,
               "frozen_bench_access": 0,
               "wall_clock_max_minutes": 90},
    "reporting": "agrégats appariés famille x condition et "
                 "premier écart ; aucun contenu brut, corrigé "
                 "ni poids publié",
    "probe_journal": "journal par sonde sémantique "
                     "(Ylan 6432484048) : classe "
                     "both_engines_execution_stop / "
                     "tree_walker_execution_stop / "
                     "vm_execution_stop / "
                     "vm_output_disagreement / "
                     "trace_mismatch / not_parsed / "
                     "compliant, codes VM et tree-walker "
                     "assainis séparés, premier écart de "
                     "sortie ; un arrêt des deux moteurs et "
                     "une sortie fausse sur la seule sonde "
                     "zero_turn ne sont plus journalisés "
                     "contract_mismatch sans codes ; "
                     "premier écart indexé sur les deux "
                     "moteurs, VM seule divergente incluse "
                     "(Ylan 6432550894)",
    "output_reservation": "destination réservée en "
                          "exclusif avant chargement du "
                          "panel et tout appel ; sortie "
                          "existante ou protégée refusée "
                          "avec zéro appel, témoin CLI "
                          "injectable (Ylan 6432550894)",
    "real_simulated_passage": "passage réel simulé "
                              "(Ylan 6432595148, rejeu "
                              "90a1d9d 81/81 à blanc, mode "
                              "réel non validé) : lanceur "
                              "réel distinct exercé backend "
                              "injecté seulement, arrêt "
                              "partiel avec tentatives, "
                              "réponses mesurées, échecs "
                              "techniques, non-envoyés et "
                              "paires complètes décomptés "
                              "séparément ; réservation "
                              "exclusive avant activation "
                              "du backend ; motifs d'arrêt "
                              "reconnus seulement (stop, "
                              "length), motif brut jamais "
                              "journalisé ; aucune "
                              "inférence avant revue",
    "validation_before_backend": "validation finale "
                              "ancre/calendrier du "
                              "runner avant ouverture "
                              "du backend au CLI "
                              "(Ylan 6433033131, rejeu "
                              "78f37e1 87/87) : ancre "
                              "invalide du chargeur = "
                              "0 activation, 0 appel",
    "wall_clock_in_flight": "budget mural effectif sur "
                            "la requête en cours "
                            "(Ylan 6433033131) : timeout "
                            "transport plafonné au "
                            "budget restant et au "
                            "timeout épinglé par cas ; "
                            "réponse ou échec rendus "
                            "après l'échéance comptés "
                            "wall_clock_overrun "
                            "distincts (tentée, non "
                            "mesurée, pas un échec "
                            "technique), reste "
                            "non-envoyé ; rapport "
                            "partiel durable dans la "
                            "réservation avant chaque "
                            "appel (in_flight) et après "
                            "chaque entrée, récupérable "
                            "si le processus est "
                            "interrompu",
    "atomic_publication": "publication atomique des "
                          "instantanés partiels et du "
                          "rapport final (Ylan "
                          "6433141594, rejeu ea42bc9 "
                          "91/91) : temporaire voisin "
                          "exclusif, flush/fsync, "
                          "os.replace atomique sur la "
                          "destination réservée, fsync "
                          "du répertoire ; SIGKILL "
                          "pendant la publication laisse "
                          "le précédent instantané "
                          "intact (plus de réécriture en "
                          "place après truncate), "
                          "réservation exclusive avant "
                          "activation inchangée, pas de "
                          "relance depuis un temporaire "
                          "partiel orphelin jamais relu",
    "checkpoint_export": "sauvegarde hors-cloud par "
                          "requête (Axel 2026-12-21, avant "
                          "tout nouvel essai CPU) : aucun "
                          "envoi externe ni service, "
                          "crochet d'export local vers un "
                          "répertoire externe/monté fourni "
                          "par l'opérateur "
                          "(--checkpoint-export-dir ou "
                          "UVI_WHILE_CHECKPOINT_EXPORT_DIR), "
                          "obligatoire en génération "
                          "réelle ; chaque instantané "
                          "publié (in_flight avant l'appel, "
                          "après chaque entrée, final "
                          "inclus) exporté en octets "
                          "identiques, atomique + fsync, "
                          "sidecar sha256 et manifeste "
                          "d'export, séquence monotone, "
                          "aucun écrasement ni mélange de "
                          "runs ; répertoire dans le "
                          "checkout, confondu avec la "
                          "destination, inexistant (montage "
                          "absent, pas de création locale) "
                          "ou non inscriptible (sonde "
                          "fsync) refusé avant réservation/"
                          "activation ; échec d'export = "
                          "arrêt avant la requête "
                          "suivante ; le code ne prouve pas "
                          "que le chemin est réellement "
                          "hors-cloud, seul l'opérateur "
                          "connaît son montage ; aucun "
                          "texte brut du modèle",
    "gate": "aucune génération avant revue Ylan du plan, du "
            "scorer diagnostic, du témoin à blanc du "
            "lanceur (journal par sonde), du passage "
            "réel simulé (arrêt partiel, compteurs "
            "séparés, motifs assainis), des deux points "
            "6433033131 (validation avant backend, budget "
            "en vol + rapport partiel durable), de la "
            "publication atomique 6433141594 et de "
            "l'export checkpoint hors-cloud par requête "
            "(Axel 2026-12-21)",
}

# (nom, appels affichés, base hors exemples)
_CASES = {
    "while_boundary_steps_named": [
        ("CompterPaquets", [(36, 9), (45, 9), (53, 9)]),
        ("CompterLots", [(28, 7), (35, 7), (44, 7)]),
        ("CompterColis", [(60, 12), (72, 12), (83, 12)]),
    ],
    "while_threshold_crossing_named": [
        ("AtteindreJauge", [(4, 28, 6), (9, 33, 6), (2, 38, 6)]),
        ("AtteindreNiveau", [(7, 37, 5), (13, 38, 5), (3, 48, 5)]),
        ("AtteindreSeuil", [(11, 43, 8), (20, 44, 8), (5, 53, 8)]),
    ],
    "while_growth_steps_named": [
        ("DoublerSignal", [(3, 48), (5, 40), (13, 52)]),
        ("DoublerFlux", [(7, 56), (13, 52), (15, 60)]),
        ("DoublerOnde", [(6, 48), (11, 44), (19, 76)]),
    ],
    "while_remainder_named": [
        ("RestePaquets", [(36, 9), (45, 9), (54, 9)]),
        ("ResteLots", [(28, 7), (35, 7), (42, 7)]),
        ("ResteColis", [(60, 12), (72, 12), (84, 12)]),
    ],
}


def _oracle(category):
    if category == "while_boundary_steps_named":
        def run(reste, pas):
            tours = 0
            while reste >= pas:
                reste -= pas
                tours += 1
            return tours
    elif category == "while_threshold_crossing_named":
        def run(total, cible, pas):
            while total < cible:
                total += pas
            return total
    elif category == "while_growth_steps_named":
        def run(valeur, cible):
            tours = 0
            while valeur < cible:
                valeur *= 2
                tours += 1
            return tours
    else:
        def run(reste, pas):
            while reste >= pas:
                reste -= pas
            return reste
    return run


def _code_prompt(category, fn, calls):
    a, b = calls[0], calls[1]
    if category == "while_boundary_steps_named":
        sig = "DEF %s(reste, pas)" % fn
        body = ("    tours = 0\n    %% reste >= pas ->\n"
                "        reste = reste - pas\n"
                "        tours = tours + 1\n"
                "    _retour = tours\n")
        task = ("elle retire `pas` de `reste` tant qu'un "
                "retrait complet reste possible, borne "
                "incluse, et renvoie le nombre de retraits")
    elif category == "while_threshold_crossing_named":
        sig = "DEF %s(total, cible, pas)" % fn
        body = ("    %% total < cible ->\n"
                "        total = total + pas\n"
                "    _retour = total\n")
        task = ("elle ajoute `pas` à `total` tant que `total` "
                "est strictement sous `cible`, puis renvoie "
                "le premier total ayant atteint ou dépassé "
                "la cible")
    elif category == "while_growth_steps_named":
        sig = "DEF %s(valeur, cible)" % fn
        body = ("    tours = 0\n    %% valeur < cible ->\n"
                "        valeur = valeur * 2\n"
                "        tours = tours + 1\n"
                "    _retour = tours\n")
        task = ("elle double `valeur` tant qu'elle est "
                "strictement sous `cible` et renvoie le "
                "nombre de doublements")
    else:
        sig = "DEF %s(reste, pas)" % fn
        body = ("    %% reste >= pas ->\n"
                "        reste = reste - pas\n"
                "    _retour = reste\n")
        task = ("elle retire `pas` de `reste` tant qu'un "
                "retrait complet reste possible, borne "
                "incluse, et renvoie le reste final, pas le "
                "nombre de retraits")
    fmt = lambda args: ", ".join(str(x) for x in args)
    code = (HEADER + sig + " ->\n" + body +
            "CALL %s(%s) -> premier\n! premier\n"
            "CALL %s(%s) -> second\n! second\n"
            % (fn, fmt(a), fn, fmt(b)))
    prompt = _CTX + (
        "La fonction imposée est `%s` : %s, avec une boucle "
        "WHILE. Premier appel (%s), second appel (%s)."
        % (sig, task, fmt(a), fmt(b)))
    return code, prompt


def _one_turn(category, base, run):
    """Exactement un tour (Ylan 6431960870).

    Le mutant ``~ condition`` + deux copies du corps avant
    le WHILE reste correct à zéro tour (9/12 acceptés) ;
    seul l'appel à un tour le détecte 12/12.
    """
    if category in ("while_boundary_steps_named",
                    "while_remainder_named"):
        args = [2 * base[1] - 1, base[1]]
    elif category == "while_threshold_crossing_named":
        args = [base[1] - 1, base[1], base[2]]
    else:
        if base[1] <= 2:
            raise ValueError("cible doublement <= 2")
        args = [base[1] - 1, base[1]]
    return {"args": args, "expected": str(run(*args))}


def _zero_turn(category, base, run):
    """Condition fausse au départ (Ylan 6431807684).

    Sans cette entrée, pré-exécuter le corps une fois avant
    le WHILE passe 12/12. La sonde est un appel ajouté sur
    le candidat d'origine, jamais un remplacement.
    """
    if category in ("while_boundary_steps_named",
                    "while_remainder_named"):
        args = [base[1] - 1, base[1]]
    elif category == "while_threshold_crossing_named":
        args = [base[1], base[1], base[2]]
    else:
        args = [base[1], base[1]]
    return {"args": args, "expected": str(run(*args))}


def _rec(category, idx, fn, calls):
    code, prompt = _code_prompt(category, fn, calls)
    run = _oracle(category)
    expected = [str(run(*calls[0])), str(run(*calls[1]))]
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"]
            and check["vm_agree"] and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s"
                         % (category, check))
    semantic = _parameter_controls(calls[2], run)
    semantic["zero_turn"] = _zero_turn(category, calls[2], run)
    semantic["one_turn"] = _one_turn(category, calls[2], run)
    return {
        "id": "whilelock-%s-%04d" % (category, idx),
        "category": category,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": "```uvi\n" + code + "```"}],
        "expected_output": expected,
        "imposed_name_applicable": True,
        "required_constructs": list(REQUIRED[category]),
        "semantic_check": semantic,
    }


def generate_panel(eval_prompt_hashes=(), eval_output_hashes=()):
    records = []
    for category in CATEGORIES:
        for idx, (fn, calls) in enumerate(_CASES[category]):
            records.append(_rec(category, idx, fn, calls))
    prompts = [r["messages"][1]["content"] for r in records]
    codes = [r["messages"][2]["content"] for r in records]
    if len(set(prompts)) != 12 or len(set(codes)) != 12:
        raise ValueError("doublon exact dans le lot")
    ph, oh = set(eval_prompt_hashes), set(eval_output_hashes)
    for r in records:
        if prompt_digest(r["messages"][1]["content"]) in ph:
            raise ValueError("collision prompt éval %s" % r["id"])
        if output_digest(r["expected_output"]) in oh:
            raise ValueError("collision trace éval %s" % r["id"])
    return records


def condition_schedule(records):
    schedule = []
    for index, record in enumerate(records):
        base = record["messages"][1]["content"]
        variants = {
            "grouped_reminder": base + GROUPED_REMINDER,
            "grouped_plus_invariant": base + INVARIANT_REMINDER,
        }
        order = (["grouped_reminder", "grouped_plus_invariant"]
                 if index % 2 == 0 else
                 ["grouped_plus_invariant", "grouped_reminder"])
        for position, condition in enumerate(order):
            schedule.append({
                "case_id": record["id"],
                "category": record["category"],
                "condition": condition,
                "position_in_case": position,
                "prompt_sha256": prompt_digest(variants[condition]),
            })
    return schedule


# (opérateur, variable condition, variable borne,
#  accumulateur, retour, progression démontrée)
_EXPECTED_FORM = {
    "while_boundary_steps_named":
        (">=", "reste", "pas", "tours", "tours",
         "decrease", "pas"),
    "while_threshold_crossing_named":
        ("<", "total", "cible", None, "total",
         "increase", "pas"),
    "while_growth_steps_named":
        ("<", "valeur", "cible", "tours", "tours",
         "double", "2"),
    "while_remainder_named":
        (">=", "reste", "pas", None, "reste",
         "decrease", "pas"),
}
_FLIP = {">=": "<=", "<=": ">=", ">": "<", "<": ">",
         "==": "==", "!=": "!="}


def _progression(expr, var, kind, bound):
    """Écriture != progression : rejette neutre (+0, *1,
    copie) et sens inverse ; accepte pas/borne ou littéral
    strictement positif, doublement ou addition de soi."""
    e = re.sub(r"\s+", "", expr)
    if kind == "double":
        if e in (var + "+" + var, var + "*2", "2*" + var):
            return True
        m = re.fullmatch(re.escape(var) + r"\*(\d+)", e)
        return bool(m and int(m.group(1)) > 1)
    sign = "-" if kind == "decrease" else "+"
    if e == var + sign + bound:
        return True
    m = re.fullmatch(re.escape(var) + re.escape(sign)
                     + r"(\d+)", e)
    return bool(m and int(m.group(1)) > 0)


def _contradictory(expr, var, kind):
    """Écriture inverse qui peut annuler la progression
    (Ylan 6431807684 : modification puis annulation,
    compteur +1 puis -1)."""
    e = re.sub(r"\s+", "", expr)
    inverse = {"decrease": "+", "increase": "-",
               "double": "-"}[kind]
    if e.startswith(var + inverse):
        return True
    return kind == "double" and e.startswith(var + "/")


def while_diagnostic(record, code):
    """Premier écart statique, séparé du score brut.

    Opérandes structurés à symétrie contrôlée
    (``b <= a`` équivaut à ``a >= b``), forme candidate
    de progression plutôt que simple écriture (Ylan
    6431807684 : jamais « progression démontrée », une
    écriture peut être annulée ensuite ; les écritures
    contradictoires sont signalées et ferment l'indice),
    retour exigé après la boucle. Indice statique
    seulement, jamais une cause confirmée ; seul le
    rejeu (codes d'arrêt réels) établit la cause. Ne
    réécrit rien, aucun score modifié, expression de
    retour jamais recopiée.
    """
    out = {"while_in_imposed_def": False,
           "condition_operator": None,
           "condition_variables": [],
           "condition_var_updated_in_body": False,
           "condition_progression_candidate": False,
           "condition_contradictory_write": False,
           "accumulator_updated_in_body": None,
           "accumulator_progression_candidate": None,
           "accumulator_contradictory_write": None,
           "return_variable": None,
           "return_after_loop": False,
           "first_gap_class": "not_parsed"}
    match = re.search(r"DEF\s+([A-Za-z_]\w*)\s*\(",
                      record["messages"][1]["content"])
    imposed = match.group(1) if match else None
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return out
    def _has_unknown(children):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                return True
            for field in ("body", "then_block", "else_block"):
                if _has_unknown(getattr(node, field, None)):
                    return True
        return False

    if _has_unknown(nodes):
        return out
    bodies = [n.body for n in nodes
              if type(n).__name__ == "DefNode"
              and n.name == imposed]
    if len(bodies) != 1:
        out["first_gap_class"] = "while_missing_or_misplaced"
        return out
    body = bodies[0]
    whiles = [(i, n) for i, n in enumerate(body)
              if type(n).__name__ == "WhileNode"]
    if len(whiles) != 1:
        out["first_gap_class"] = "while_missing_or_misplaced"
        return out
    loop_index, loop = whiles[0]
    out["while_in_imposed_def"] = True
    returns = [(i, n) for i, n in enumerate(body)
               if type(n).__name__ == "AssignNode"
               and n.var == "_retour"]
    post = [n for i, n in returns if i > loop_index]
    out["return_after_loop"] = bool(post)
    if post and re.fullmatch(r"[A-Za-z_]\w*",
                             post[-1].expr.strip()):
        out["return_variable"] = post[-1].expr.strip()
    cond = loop.condition.strip()
    cm = re.fullmatch(
        r"([A-Za-z_]\w*)\s*(>=|<=|==|!=|>|<)\s*"
        r"([A-Za-z_]\w*)", cond)
    exp_op, cond_var, bound, accumulator, ret, kind, step = \
        _EXPECTED_FORM[record["category"]]
    condition_ok = False
    if cm:
        left, op, right = cm.groups()
        out["condition_operator"] = op
        out["condition_variables"] = sorted({left, right})
        condition_ok = (
            (left, op, right) == (cond_var, exp_op, bound)
            or (left, op, right)
            == (bound, _FLIP[exp_op], cond_var))
    else:
        op = re.search(r"(>=|<=|==|!=|>|<)", cond)
        out["condition_operator"] = op.group(1) if op else None
        out["condition_variables"] = sorted(set(
            re.findall(r"[A-Za-z_]\w*", cond)))
    assigns = [n for n in loop.body
               if type(n).__name__ == "AssignNode"]
    assigned = {n.var for n in assigns}
    out["condition_var_updated_in_body"] = cond_var in assigned
    out["condition_contradictory_write"] = any(
        n.var == cond_var
        and _contradictory(n.expr, cond_var, kind)
        for n in assigns)
    out["condition_progression_candidate"] = any(
        n.var == cond_var
        and _progression(n.expr, cond_var, kind, step)
        for n in assigns) and not \
        out["condition_contradictory_write"]
    if accumulator:
        out["accumulator_updated_in_body"] = \
            accumulator in assigned
        out["accumulator_contradictory_write"] = any(
            n.var == accumulator
            and _contradictory(n.expr, accumulator,
                               "increase")
            for n in assigns)
        out["accumulator_progression_candidate"] = any(
            n.var == accumulator
            and _progression(n.expr, accumulator,
                             "increase", "1")
            for n in assigns) and not \
            out["accumulator_contradictory_write"]
    if not condition_ok:
        out["first_gap_class"] = "condition_wrong"
    elif not out["condition_progression_candidate"]:
        out["first_gap_class"] = "condition_var_not_updated"
    elif accumulator and not \
            out["accumulator_progression_candidate"]:
        out["first_gap_class"] = "accumulator_wrong"
    elif not out["return_after_loop"] \
            or out["return_variable"] != ret:
        out["first_gap_class"] = "return_wrong"
    else:
        out["first_gap_class"] = "form_ok"
    return out


def panel_manifest(records):
    return {
        "version": PANEL_VERSION, "seed": SEED,
        "count": len(records),
        "by_category": {c: sum(1 for r in records
                               if r["category"] == c)
                        for c in CATEGORIES},
        "imposed_name_cases": len(records),
        "distinct_prompts": len({
            r["messages"][1]["content"] for r in records}),
        "normalized_prompt_templates": len({
            normalized_signature(r["messages"][1]["content"])
            for r in records}),
        "normalized_code_templates": len({
            normalized_signature(r["messages"][2]["content"])
            for r in records}),
        "condition_schedule": condition_schedule(records),
        "protocol_sha256": hashlib.sha256(json.dumps(
            PROTOCOL, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest(),
        "scope": "lot WHILE distinct figé avant génération ; "
                 "24 initiaux, 6 boucles et 12 triplet non "
                 "recyclés ; diagnostic, pas généralisation",
        "cases": [{
            "id": r["id"], "category": r["category"],
            "prompt_sha256": prompt_digest(
                r["messages"][1]["content"]),
            "code_sha256": code_digest(
                r["messages"][2]["content"]),
            "output_sha256": output_digest(r["expected_output"]),
            "prompt_normalized_sha256": normalized_signature(
                r["messages"][1]["content"]),
            "code_normalized_sha256": normalized_signature(
                r["messages"][2]["content"]),
            "required_constructs": r["required_constructs"],
            "imposed_name_applicable": True,
            "semantic_check_type": r["semantic_check"]["type"],
            "semantic_check_sha256": hashlib.sha256(json.dumps(
                r["semantic_check"], sort_keys=True
            ).encode()).hexdigest(),
        } for r in records]}


def manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()
