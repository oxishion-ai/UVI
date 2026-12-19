"""Lot diagnostic distinct DEF+WHILE / DEF+condition-boucle.

Feu vert Axel 2026-12-19, suite au comparatif Qwen/Micro
(agrégé Ylan, PR #13) : le 7B reste une référence externe,
les 24 cas du comparatif ne sont pas recyclés, aucun nouvel
entraînement avant analyse des échecs sur les deux familles
non parsées côté Qwen (DEF+WHILE, DEF+condition-boucle),
Shion reste désactivé.

Plan seulement : ce module génère et fige un petit lot neuf
(16 cas, gabarits structurellement différents des 24), il ne
charge aucun modèle et ne lance ni inférence ni entraînement
avant la revue de Ylan.
"""
from __future__ import annotations

import hashlib
import json
import random

from shion_data.contract_ablation_panel import normalized_signature
from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "loop-failure-diagnostic-dev-2026-12-19"
SEED = 20261251
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("def_while_countdown_named",
              "def_condition_loop_cap_named")
PER_CATEGORY = 8
REQUIRED = {
    "def_while_countdown_named": ("function", "while_loop"),
    "def_condition_loop_cap_named": (
        "function", "loop", "condition_in_loop"),
}
_NAMES = [
    "ViderBac", "EpuiserStock", "ReduireReserve", "AbaisserNiveau",
    "SolderCompte", "DrainerCuve", "AllegerCharge", "FermerRobinet",
    "PlafonnerJauge", "BornerFlux", "CalibrerSeuil", "RegulerDebit",
    "LimiterMontee", "ContenirPression", "FreinerCadence",
    "StabiliserRegime",
]
_CTX = (
    "Atelier de contrôle fictif, exercice neuf : produis un "
    "programme UVI unique en syntaxe indentée. Signature "
    "imposée au caractère près. N'affiche que les deux "
    "résultats demandés, chacun sur sa ligne. ")

# Protocole figé avant toute génération. Diagnostic local des
# échecs d'abord (parse, en-tête DEF, en-tête de boucle,
# imbrication de la condition, nom/signature), score ensuite.
# Aucun réessai, aucune réparation, aucun scaffold, aucun
# entraînement, aucun accès au banc figé. Les 24 cas du
# comparatif Qwen/Micro sont exclus du lot et de l'analyse.
PROTOCOL = {
    "panel_version": PANEL_VERSION,
    "cases": 16,
    "generations_per_backend": 16,
    "total_generations_max": 32,
    "backends": {
        "micro_v5": "baseline locale, mêmes réglages épinglés "
                    "que le comparatif (T=0,2/top_p=0,9/rep=1/"
                    "160 tokens/graine 1234, consigne seule)",
        "qwen2_5_coder_7b": "référence externe uniquement, "
                             "pas une dépendance du runtime "
                             "UVI ; mêmes réglages épinglés "
                             "que le comparatif (greedy, "
                             "192 tokens, contexte 2048, "
                             "1 slot, no warmup)",
    },
    "primary_diagnostic": "premier écart par étape : parse -> "
                          "en-tête DEF -> en-tête de boucle -> "
                          "condition imbriquée -> nom/"
                          "signature -> exécution VM -> trace",
    "secondary_metrics": ["parse", "run", "vm_faithful_dev",
                          "structural_compliance",
                          "structural_scoped_imposed",
                          "imposed_name_compliance",
                          "signature_compliance",
                          "semantic_check_passed",
                          "full_compliance"],
    "full_compliance": "vm_faithful_dev AND "
                       "structural_scoped_imposed AND "
                       "imposed_name_compliance AND "
                       "signature_compliance (same case)",
    "exclusions": [
        "les 24 cas du comparatif Qwen/Micro ne sont ni "
        "recyclés ni réutilisés comme entraînement",
        "aucun entraînement avant analyse des échecs et "
        "nouveau plan relu par Ylan",
        "Shion reste désactivé par défaut",
        "banc figé fermé",
    ],
    "budget": {"retries": 0, "repairs": 0, "training": 0,
               "frozen_bench_access": 0,
               "wall_clock_max_minutes_per_execution": 90},
    "reporting": "agrégats appariés par famille et premier "
                 "écart par étape ; aucun prompt, corrigé, "
                 "poids ou sortie brute publié",
    "gate": "aucune inférence ni entraînement avant revue "
            "Ylan de ce plan et du lanceur à blanc",
}


def _rec(cat, idx, prompt, code, expected, semantic):
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"] and check["vm_agree"]
            and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s"
                         % (cat, check))
    return {
        "id": "loopdiag-%s-%04d" % (cat, idx), "category": cat,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": "```uvi\n" + code + "```"}],
        "expected_output": expected,
        "imposed_name_applicable": True,
        "required_constructs": list(REQUIRED[cat]),
        "semantic_check": semantic}


def generate_panel(eval_prompt_hashes=(), eval_output_hashes=()):
    rng = random.Random(SEED)
    records = []
    names = iter(_NAMES)

    # Famille A : compte à rebours WHILE, retour = nombre de
    # tours (structure différente du comparatif : décrément
    # jusqu'à zéro, compteur de tours, deux paramètres).
    for i in range(PER_CATEGORY):
        fn = next(names)
        stock, retrait = rng.randint(11, 40), rng.randint(2, 6)
        stock2 = stock + rng.randint(5, 13)

        def run(a, r):
            tours = 0
            while a > 0:
                a -= r
                tours += 1
            return tours

        code = (HEADER + "DEF %s(restant, retrait) ->\n"
                "    tours = 0\n"
                "    %%%% restant > 0 ->\n"
                "        restant = restant - retrait\n"
                "        tours = tours + 1\n"
                "    _retour = tours\n"
                "CALL %s(%d, %d) -> premier\n! premier\n"
                "CALL %s(%d, %d) -> second\n! second\n"
                % (fn, fn, stock, retrait, fn, stock2, retrait))
        prompt = _CTX + (
            "La fonction imposée est `DEF %s(restant, retrait)`"
            " : elle compte combien de retraits il faut pour "
            "vider `restant`, en retirant `retrait` à chaque "
            "tour d'une boucle WHILE (`%%%% restant > 0`), et "
            "renvoie ce nombre de tours. Premier appel "
            "(%d, %d), second appel (%d, %d)."
            % (fn, stock, retrait, stock2, retrait))
        extra = (stock2 + retrait, retrait)
        records.append(_rec(
            "def_while_countdown_named", i, prompt, code,
            [str(run(stock, retrait)), str(run(stock2, retrait))],
            {"type": "extra_call", "args": list(extra),
             "expected_extra": str(run(*extra))}))

    # Famille B : condition dans la répétition avec plafond,
    # branche descendante (différente du comparatif : seuil
    # haut, soustraction au-delà, trois paramètres nommés
    # autrement).
    for i in range(PER_CATEGORY):
        fn = next(names)
        depart, tours, plafond = rng.randint(2, 9), \
            rng.randint(4, 8), rng.randint(14, 26)
        depart2 = depart + rng.randint(6, 12)

        def run(a):
            total = a
            for _ in range(tours):
                total += 3 if total < plafond else -2
            return total

        code = (HEADER + "DEF %s(valeur, passages, plafond) ->\n"
                "    total = valeur\n"
                "    %% passages ->\n"
                "        ~ total < plafond ->\n"
                "            total = total + 3\n"
                "        || ->\n"
                "            total = total - 2\n"
                "    _retour = total\n"
                "CALL %s(%d, %d, %d) -> premier\n! premier\n"
                "CALL %s(%d, %d, %d) -> second\n! second\n"
                % (fn, fn, depart, tours, plafond,
                   fn, depart2, tours, plafond))
        prompt = _CTX + (
            "Signature à respecter : `DEF %s(valeur, passages, "
            "plafond)`. Pars de `valeur`, puis `passages` fois : "
            "si `total` est encore sous `plafond`, monte de 3, "
            "sinon redescends de 2 ; la condition doit vivre "
            "dans la répétition. Renvoie `total`. Appels : "
            "(%d, %d, %d) puis (%d, %d, %d)."
            % (fn, depart, tours, plafond,
               depart2, tours, plafond))
        extra_start = plafond + rng.randint(1, 6)
        records.append(_rec(
            "def_condition_loop_cap_named", i, prompt, code,
            [str(run(depart)), str(run(depart2))],
            {"type": "extra_call",
             "args": [extra_start, tours, plafond],
             "expected_extra": str(run(extra_start))}))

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
        "protocol_sha256": hashlib.sha256(json.dumps(
            PROTOCOL, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest(),
        "scope": "lot diagnostic distinct figé avant "
                 "génération ; les 24 cas du comparatif ne "
                 "sont pas recyclés ; mesure ciblée, pas de "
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
