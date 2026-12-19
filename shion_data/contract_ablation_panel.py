"""Petit lot dev neuf pour l'ablation contrat (Ylan 7871782172).

48 cas, 4 familles, disjoint du banc figé (empreintes épinglées),
du panel v10 et du corpus v11 (signatures normalisées). Contrôle
nom-seul : 12 paires identiques sauf le nom imposé. Figé avant
toute inférence ; aucune inférence dans ce module.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "contract-ablation-dev-2026-12-19"
SEED = 20261242
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("def_threshold_named", "def_loop_named",
              "state_loop_protected", "diagnostic_threshold")
PER_CATEGORY = 12
_NAMES = ["CalibrerJauge", "PeserPanier", "LireNiveau", "FixerSeuil",
          "CompterStock", "NoterReserve", "MesurerFlux", "ClasserLot",
          "EvaluerCharge", "SuivreSolde", "RangerCaisse",
          "VerifierPoint"]
_ALT = ["AjusterJauge", "TarerPanier", "RelireNiveau", "PoserSeuil",
        "DenombrerStock", "InscrireReserve", "JaugerFlux",
        "TrierLot", "EstimerCharge", "ControlerSolde",
        "AlignerCaisse", "PointerPoint"]
_CTX = ("Contexte : dans un atelier de contrôle, un seul programme "
        "UVI complet en syntaxe indentée doit produire le registre "
        "demandé. Reprends chaque nom et chaque nombre exactement, "
        "sans valeur inventée, et affiche uniquement les lignes "
        "demandées, dans l'ordre indiqué. ")


def _rec(cat, idx, prompt, code, expected, imposed=False,
         protected=(), pair=None, semantic=None):
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"] and check["vm_agree"]
            and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s" % (cat, check))
    return {
        "id": "contractdev-%s-%04d" % (cat, idx), "category": cat,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": "```uvi\n" + code + "```"}],
        "expected_output": expected,
        "imposed_name_applicable": imposed,
        "protected_vars": list(protected), "pair_id": pair,
        "semantic_check": semantic}


def generate_panel(eval_prompt_hashes=(), eval_output_hashes=()):
    rng = random.Random(SEED)
    records = []
    # 12 paires nom-seul : 6 seuil + 6 boucle, reste identique.
    for i in range(6):
        seuil, k = rng.randint(7, 40), rng.randint(2, 6)
        for j, fn in enumerate((_NAMES[i], _ALT[i])):
            code = (HEADER + "DEF %s(n) ->\n    ~ n >= %d ->\n"
                    "        _retour = n * %d\n    || ->\n"
                    "        _retour = n + %d\n"
                    "CALL %s(%d) -> premier\n! premier\n"
                    "CALL %s(%d) -> second\n! second\n"
                    % (fn, seuil, k, k, fn, seuil, fn, seuil - 1))
            prompt = _CTX + (
                "Définis exactement `DEF %s(n)` — ce nom imposé, "
                "aucun autre — qui renvoie n*%d si n atteint %d, "
                "sinon n+%d, avec une condition dans la fonction. "
                "Appelle ensuite `%s` avec %d et affiche le "
                "résultat, puis appelle `%s` avec %d et affiche ce "
                "second résultat, dans cet ordre."
                % (fn, k, seuil, k, fn, seuil, fn, seuil - 1))
            records.append(_rec(
                "def_threshold_named", 2 * i + j, prompt, code,
                [str(seuil * k), str(seuil - 1 + k)], imposed=True,
                pair="name-only-threshold-%d" % i,
                semantic={"type": "def_threshold_above",
                          "call_arg": seuil + 2,
                          "expected_extra": str((seuil + 2) * k)}))
    for i in range(6):
        step, reps, start = rng.randint(2, 5), rng.randint(3, 8), \
            rng.randint(0, 9)
        for j, fn in enumerate((_NAMES[6 + i], _ALT[6 + i])):
            code = (HEADER + "DEF %s(depart) ->\n    total = depart\n"
                    "    %% %d ->\n        total = total + %d\n"
                    "    _retour = total\n"
                    "CALL %s(%d) -> resultat\n! resultat\n"
                    % (fn, reps, step, fn, start))
            prompt = _CTX + (
                "Définis exactement `DEF %s(depart)` — ce nom "
                "imposé, aucun autre — qui part de `depart`, ajoute "
                "%d exactement %d fois avec une répétition "
                "(`%% %d`) à l'intérieur, et renvoie le total. "
                "Appelle ensuite `%s` avec %d et affiche le "
                "résultat, une seule ligne."
                % (fn, step, reps, reps, fn, start))
            records.append(_rec(
                "def_loop_named", 2 * i + j, prompt, code,
                [str(start + step * reps)], imposed=True,
                pair="name-only-loop-%d" % i))
    for i in range(PER_CATEGORY):
        base, start, end, mod = rng.randint(31, 97), rng.randint(0, 4), \
            rng.randint(11, 19), rng.choice([2, 3])
        code = (HEADER + "temoin_fixe = %d\ncurseur = %d\n"
                "%%%% curseur <= %d ->\n"
                "    ~ curseur %% %d == 0 ->\n        ! curseur\n"
                "    curseur = curseur + 1\n! temoin_fixe\n"
                % (base, start, end, mod))
        # %% ci-dessus = % littéral après formatage, restaurer WHILE.
        code = code.replace("%% curseur", "%% curseur")
        prompt = _CTX + (
            "État fourni : `temoin_fixe` vaut %d et ne doit pas "
            "changer. Avec une boucle WHILE (`%%%%`) sur `curseur` "
            "de %d à %d, affiche seulement les multiples de %d "
            "(condition `~` dans la boucle), puis affiche "
            "`temoin_fixe` en dernière ligne, inchangée."
            % (base, start, end, mod))
        prompt = prompt.replace("`%%%%`", "`%%`")
        records.append(_rec(
            "state_loop_protected", i, prompt, code,
            [str(x) for x in range(start, end + 1) if x % mod == 0]
            + [str(base)], protected=("temoin_fixe",)))
    for i, seuil in enumerate(
            rng.sample(range(12, 91), PER_CATEGORY)):
        code = (HEADER + "mesure = %d\n~ mesure >= %d ->\n"
                "    ! \"atteint : {mesure}\"\n|| ->\n"
                "    ! \"manque : {mesure}\"\n" % (seuil, seuil))
        prompt = _CTX + (
            "Le programme suivant est faux et doit être corrigé :\n"
            "```uvi\n%smesure = %d\n~ mesure > %d ->\n"
            "    ! \"atteint : {mesure}\"\n|| ->\n"
            "    ! \"manque : {mesure}\"\n```\n"
            "Consigne d'origine : avec `mesure` = %d et un seuil "
            "de %d, affiche « atteint : <mesure> » si `mesure` "
            "atteint le seuil, sinon « manque : <mesure> », avec "
            "une condition (`~` / `||`). Donne uniquement le "
            "programme corrigé complet."
            % (HEADER, seuil, seuil, seuil, seuil))
        records.append(_rec(
            "diagnostic_threshold", i, prompt, code,
            ["atteint : %d" % seuil],
            semantic={"type": "threshold_input_variants",
                      "var": "mesure",
                      "values": [seuil - 1, seuil, seuil + 1],
                      "expected_outputs": [
                          ["manque : %d" % (seuil - 1)],
                          ["atteint : %d" % seuil],
                          ["atteint : %d" % (seuil + 1)]]}))
    prompts = [r["messages"][1]["content"] for r in records]
    codes = [r["messages"][2]["content"] for r in records]
    if len(set(prompts)) != len(prompts) or \
            len(set(codes)) != len(codes):
        raise ValueError("doublon exact dans le lot (hors paires "
                         "nom-seul, distinctes par le nom)")
    ph, oh = set(eval_prompt_hashes), set(eval_output_hashes)
    for r in records:
        if prompt_digest(r["messages"][1]["content"]) in ph:
            raise ValueError("collision prompt éval %s" % r["id"])
        if output_digest(r["expected_output"]) in oh:
            raise ValueError("collision trace éval %s" % r["id"])
    return records


def normalized_signature(text):
    text = re.sub(r'"[^"]*"', '"S"', text)
    text = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", "I", text)
    text = re.sub(r"-?\d+", "N", text)
    return hashlib.sha256(
        re.sub(r"\s+", " ", text).encode()).hexdigest()


def panel_manifest(records):
    return {
        "version": PANEL_VERSION, "seed": SEED,
        "count": len(records),
        "by_category": {c: sum(1 for r in records
                               if r["category"] == c)
                        for c in CATEGORIES},
        "imposed_name_cases": sum(
            1 for r in records if r["imposed_name_applicable"]),
        "name_only_pairs": len({r["pair_id"] for r in records
                                if r["pair_id"]}),
        "distinct_prompts": len({r["messages"][1]["content"]
                                 for r in records}),
        "normalized_prompt_templates": len({
            normalized_signature(r["messages"][1]["content"])
            for r in records}),
        "scope": "mesure ciblée sur 4 gabarits de prompt "
                 "normalisés, pas de généralisation",
        "cases": [{
            "id": r["id"], "category": r["category"],
            "pair_id": r["pair_id"],
            "prompt_sha256": prompt_digest(
                r["messages"][1]["content"]),
            "code_sha256": code_digest(
                r["messages"][2]["content"]),
            "output_sha256": output_digest(r["expected_output"]),
            "prompt_normalized_sha256": normalized_signature(
                r["messages"][1]["content"]),
            "imposed_name_applicable":
                r["imposed_name_applicable"],
            "protected_vars": r["protected_vars"],
            "semantic_check_type": (
                r["semantic_check"]["type"]
                if r.get("semantic_check") else None),
            "semantic_check_sha256": (
                hashlib.sha256(json.dumps(
                    r["semantic_check"], sort_keys=True
                ).encode()).hexdigest()
                if r.get("semantic_check") else None),
        } for r in records]}


def manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()
