"""Lot diagnostic distinct : triplet assignation/_retour/CALL.

Recommandation Ylan 7875269154 après le diagnostic 3+3 :
le rappel syntaxe aide (parse 0/6 -> 3/6) mais les deux
WHILE valides échouent sur le triplet — affichage à la
place de `_retour`, appel en expression plutôt que `CALL`.
Isoler assignation / `_retour` / `CALL` dans un prochain
test de développement, avant d'envisager un entraînement.

Plan seulement : lot neuf figé avant génération, aucun
modèle chargé, aucune inférence ni entraînement avant la
revue de Ylan. 7B référence externe uniquement, cas du
comparatif 24 et du diagnostic 3+3 non recyclés, Shion
désactivé, banc figé fermé.
"""
from __future__ import annotations

import hashlib
import json
import random

from shion_data.contract_ablation_panel import normalized_signature
from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "triplet-diagnostic-dev-2026-12-19"
SEED = 20261261
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("assignment_only", "retour_only", "call_only",
              "triplet_combined")
PER_CATEGORY = 3
REQUIRED = {
    "assignment_only": (),
    "retour_only": ("function",),
    "call_only": ("function",),
    "triplet_combined": ("function",),
}
_NAMES = [
    "PeserColis", "TarerBalance", "JaugerReservoir",
    "MesurerDebit", "CompterJetons", "EvaluerCharge",
    "EstimerVolume", "CalibrerCapteur", "IndexerPaquets",
]
_CTX = (
    "Banc d'essai fictif, exercice inédit : écris un "
    "programme UVI unique en syntaxe indentée, sans boucle "
    "ni condition. ")

PROTOCOL = {
    "panel_version": PANEL_VERSION,
    "origin": "recommandation Ylan 7875269154 : isoler le "
              "triplet assignation / _retour / CALL avant "
              "d'envisager un entraînement",
    "cases": 12,
    "cases_per_family": 3,
    "families": {
        "assignment_only": "assignations au niveau supérieur "
                           "puis affichage ; ni DEF, ni CALL, "
                           "ni _retour",
        "retour_only": "DEF imposée simple, résultat renseigné "
                       "dans _retour, aucun affichage dans la "
                       "fonction",
        "call_only": "DEF identité imposée ; l'enjeu est "
                     "CALL Nom(...) -> destination puis "
                     "affichage de la destination",
        "triplet_combined": "assignation dans la DEF, _retour, "
                            "CALL -> destination, affichage ; "
                            "sans boucle ni condition",
    },
    "conditions_per_case": ["syntax_reminder", "no_reminder"],
    "condition_order": "alterné par cas (index global pair : "
                       "rappel d'abord ; impair : sans rappel "
                       "d'abord), figé au manifeste",
    "generations_per_backend": 24,
    "total_generations_max": 24,
    "backends": {
        "qwen2_5_coder_7b": "même 7B, référence externe "
                             "uniquement, pas une dépendance "
                             "du runtime UVI ; même décodage "
                             "épinglé (greedy, plafond 192 "
                             "tokens, contexte 2048, 1 slot, "
                             "no warmup)",
    },
    "micro": "hors protocole (diagnostic 7B d'abord) ; aucun "
             "run Micro décidé ici",
    "primary_criteria": ["parse", "component_diagnostic"],
    "component_diagnostics": {
        "assignment_form": "assignation(s) au niveau "
                           "supérieur présente(s) ; "
                           "l'affichage ne remplace pas "
                           "l'assignation",
        "retour_form": "_retour assigné dans le corps de la "
                       "DEF imposée ; aucun affichage dans "
                       "la fonction",
        "call_form": "CALL Nom(...) -> destination au niveau "
                     "supérieur, destination affichée ; "
                     "aucun appel en expression",
    },
    "separate_diagnostics": ["stop_reason", "tokens",
                             "parser_errors",
                             "extraction_only"],
    "secondary_metrics": ["run", "vm_faithful_dev",
                          "imposed_name_compliance",
                          "signature_compliance",
                          "semantic_check_passed",
                          "full_compliance"],
    "full_compliance": "vm_faithful_dev AND "
                       "imposed_name_compliance AND "
                       "signature_compliance (same case, "
                       "familles avec DEF uniquement)",
    "reading_preregistered": "par famille et condition "
        "appariée : parse puis diagnostic du composant isolé ; "
        "un échec combiné avec composants isolés réussis "
        "indique un problème de composition, un échec isolé "
        "indique le composant à travailler ; pas de "
        "généralisation à partir de 12 cas",
    "exclusions": [
        "les 24 cas du comparatif et les 6 du diagnostic 3+3 "
        "ne sont ni recyclés ni réutilisés comme "
        "entraînement",
        "aucun entraînement avant analyse et nouveau plan "
        "relu par Ylan",
        "Shion reste désactivé par défaut",
        "banc figé fermé",
    ],
    "budget": {"retries": 0, "repairs": 0, "training": 0,
               "frozen_bench_access": 0,
               "wall_clock_max_minutes_per_execution": 90},
    "reporting": "agrégats appariés par famille et "
                 "condition ; aucun contenu brut, corrigé, "
                 "poids ou sortie brute publié",
    "gate": "aucune inférence ni entraînement avant revue "
            "Ylan de ce plan et preuve du lanceur à blanc",
}


def _rec(cat, idx, prompt, code, expected, semantic=None,
         imposed=True):
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"] and check["vm_agree"]
            and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s"
                         % (cat, check))
    return {
        "id": "triplet-%s-%04d" % (cat, idx), "category": cat,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": "```uvi\n" + code + "```"}],
        "expected_output": expected,
        "imposed_name_applicable": imposed,
        "required_constructs": list(REQUIRED[cat]),
        "semantic_check": semantic}


def generate_panel(eval_prompt_hashes=(), eval_output_hashes=()):
    rng = random.Random(SEED)
    records = []
    names = iter(_NAMES)

    for i in range(PER_CATEGORY):
        a, b, c = rng.randint(3, 19), rng.randint(2, 9), \
            rng.randint(2, 5)
        code = (HEADER + "reserve = %d\nreserve = reserve + %d\n"
                "! reserve\nreserve = reserve * %d\n! reserve\n"
                % (a, b, c))
        prompt = _CTX + (
            "Sans fonction : pars d'une réserve de %d, ajoute "
            "%d et affiche-la, puis multiplie le résultat "
            "par %d, en renseignant la variable à chaque "
            "étape, et affiche la réserve finale."
            % (a, b, c))
        records.append(_rec(
            "assignment_only", i, prompt, code,
            [str(a + b), str((a + b) * c)], imposed=False))

    for i in range(PER_CATEGORY):
        fn = next(names)
        k, x, y = rng.randint(3, 17), rng.randint(4, 30), \
            rng.randint(31, 60)
        code = (HEADER + "DEF %s(entree) ->\n"
                "    resultat = entree + %d\n"
                "    _retour = resultat\n"
                "CALL %s(%d) -> premier\n! premier\n"
                "CALL %s(%d) -> second\n! second\n"
                % (fn, k, fn, x, fn, y))
        prompt = _CTX + (
            "La fonction imposée est `DEF %s(entree)` : elle "
            "ajoute %d à son entrée et renvoie ce résultat "
            "sans rien afficher elle-même. Affiche ensuite "
            "les résultats pour %d puis %d."
            % (fn, k, x, y))
        extra = y + rng.randint(5, 15)
        records.append(_rec(
            "retour_only", i, prompt, code,
            [str(x + k), str(y + k)],
            {"type": "extra_call", "args": [extra],
             "expected_extra": str(extra + k)}))

    for i in range(PER_CATEGORY):
        fn = next(names)
        x, y = rng.randint(5, 40), rng.randint(41, 90)
        code = (HEADER + "DEF %s(valeur) ->\n"
                "    _retour = valeur\n"
                "CALL %s(%d) -> recu\n! recu\n"
                "CALL %s(%d) -> recu\n! recu\n"
                % (fn, fn, x, fn, y))
        prompt = _CTX + (
            "Signature imposée : `DEF %s(valeur)`, qui renvoie "
            "sa valeur inchangée. Appelle-la avec %d, range "
            "le résultat dans une variable et affiche-la ; "
            "recommence avec %d." % (fn, x, y))
        extra = y + rng.randint(3, 12)
        records.append(_rec(
            "call_only", i, prompt, code, [str(x), str(y)],
            {"type": "extra_call", "args": [extra],
             "expected_extra": str(extra)}))

    for i in range(PER_CATEGORY):
        fn = next(names)
        k = rng.randint(2, 11)
        x, y = rng.randint(3, 12), rng.randint(2, 9)
        x2, y2 = x + rng.randint(2, 6), y + rng.randint(1, 5)

        def run(a, b):
            return a * b + k

        code = (HEADER + "DEF %s(largeur, hauteur) ->\n"
                "    surface = largeur * hauteur\n"
                "    surface = surface + %d\n"
                "    _retour = surface\n"
                "CALL %s(%d, %d) -> aire\n! aire\n"
                "CALL %s(%d, %d) -> aire\n! aire\n"
                % (fn, k, fn, x, y, fn, x2, y2))
        prompt = _CTX + (
            "La fonction imposée est `DEF %s(largeur, "
            "hauteur)` : calcule le produit des deux côtés, "
            "ajoute %d de marge, et renvoie le total. Affiche "
            "les résultats pour (%d, %d) puis (%d, %d)."
            % (fn, k, x, y, x2, y2))
        extra = (x2 + 3, y2 + 2)
        records.append(_rec(
            "triplet_combined", i, prompt, code,
            [str(run(x, y)), str(run(x2, y2))],
            {"type": "extra_call", "args": list(extra),
             "expected_extra": str(run(*extra))}))

    prompts = [r["messages"][1]["content"] for r in records]
    codes = [r["messages"][2]["content"] for r in records]
    if len(set(prompts)) != len(prompts) or \
            len(set(codes)) != len(codes):
        raise ValueError("doublon exact dans le lot")
    ph, oh = set(eval_prompt_hashes), set(eval_output_hashes)
    for r in records:
        if prompt_digest(r["messages"][1]["content"]) in ph:
            raise ValueError("collision prompt éval %s" % r["id"])
        if output_digest(r["expected_output"]) in oh:
            raise ValueError("collision trace éval %s" % r["id"])
    return records


SYNTAX_REMINDERS = {
    "assignment_only": (
        " Rappel ciblé de syntaxe : assignation "
        "`variable = expression`, réassignation "
        "`variable = variable + n`, affichage `! variable`."),
    "retour_only": (
        " Rappel ciblé de syntaxe : en-tête "
        "`DEF Nom(x) ->`, corps indenté de 4 espaces, "
        "`_retour = resultat` dans la fonction, puis "
        "`CALL Nom(...) -> y` et `! y`."),
    "call_only": (
        " Rappel ciblé de syntaxe : appel "
        "`CALL Nom(valeur) -> destination`, puis affichage "
        "`! destination` ; un appel ne s'écrit pas comme "
        "une expression."),
    "triplet_combined": (
        " Rappel ciblé de syntaxe : `DEF Nom(a, b) ->`, "
        "assignations indentées, `_retour = total`, puis "
        "`CALL Nom(...) -> aire` et `! aire`."),
}


def condition_schedule(records):
    schedule = []
    for index, record in enumerate(records):
        base = record["messages"][1]["content"]
        variants = {
            "no_reminder": base,
            "syntax_reminder": base + SYNTAX_REMINDERS[
                record["category"]],
        }
        order = (["syntax_reminder", "no_reminder"]
                 if index % 2 == 0
                 else ["no_reminder", "syntax_reminder"])
        for position, condition in enumerate(order):
            schedule.append({
                "case_id": record["id"],
                "category": record["category"],
                "condition": condition,
                "position_in_case": position,
                "prompt_sha256": prompt_digest(
                    variants[condition]),
            })
    return schedule


def panel_manifest(records):
    return {
        "version": PANEL_VERSION, "seed": SEED,
        "count": len(records),
        "by_category": {c: sum(1 for r in records
                               if r["category"] == c)
                        for c in CATEGORIES},
        "imposed_name_cases": sum(
            1 for r in records if r["imposed_name_applicable"]),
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
        "scope": "lot diagnostic distinct figé avant "
                 "génération ; cas du comparatif et du 3+3 "
                 "non recyclés ; mesure ciblée, pas de "
                 "généralisation",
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
            "imposed_name_applicable":
                r["imposed_name_applicable"],
            "semantic_check_type": (r["semantic_check"]["type"]
                                    if r["semantic_check"]
                                    else None),
            "semantic_check_sha256": hashlib.sha256(json.dumps(
                r["semantic_check"], sort_keys=True
            ).encode()).hexdigest(),
        } for r in records]}


def manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()
