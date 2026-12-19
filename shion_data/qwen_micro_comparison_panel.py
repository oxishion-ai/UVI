"""Lot dev neuf pour comparer Qwen2.5-Coder-7B et Micro v5.

Plan seulement (Ylan 7873872605) : ce module génère et fige les
cas, il ne charge aucun modèle et ne lance aucune génération.
24 cas, 4 familles, tous à nom exact imposé et construction
imposée. Aucune génération n'ayant eu lieu, le critère principal
est figé avant mesure sous ``full_compliance`` : VM fidèle +
structure scopée à la fonction imposée + nom exact + signature
exacte, même cas (Ylan 6426155594). Le triple original
(VM + structure globale + nom) est conservé en diagnostic.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil

from shion_data.contract_ablation_panel import normalized_signature
from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "qwen-micro-comparison-dev-2026-12-19"
SEED = 20261243
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("def_while_named", "def_nested_named",
              "def_condition_loop_named", "diagnostic_def_named")
PER_CATEGORY = 6
REQUIRED = {
    "def_while_named": ("function", "while_loop"),
    "def_nested_named": ("function", "nested_loops"),
    "def_condition_loop_named": (
        "function", "loop", "condition_in_loop"),
    "diagnostic_def_named": ("function", "condition_in_function"),
}
_NAMES = [
    "AvancerMarque", "ReleverPalier", "SuivreJauge", "MonterCharge",
    "GraduerFlux", "PousserCompteur", "MultiplierGrille",
    "QuadrillerZone", "AdditionnerCases", "ParcourirMatrice",
    "CumulerRangees", "CompterCellules", "AjusterPalier",
    "CorrigerNiveau", "RehausserTotal", "EquilibrerSolde",
    "ReglerReserve", "AdapterMesure", "ClasserMesure",
    "ValiderSeuil", "QualifierLot", "NoterSignal",
    "MarquerPoint", "TesterCharge",
]
_CTX = (
    "Registre de marée fictif : écris un seul programme UVI complet "
    "en syntaxe indentée. Le nom et la signature indiqués sont "
    "exactement imposés. Reprends les nombres sans en inventer, "
    "affiche uniquement les résultats demandés, dans l'ordre, "
    "un par ligne. ")

# Protocole figé avant génération. Les réglages diffèrent par
# backend, comme demandé ; ils ne seront pas ajustés après lecture
# des sorties. Aucun contrat/scaffold, aucune réparation, aucun
# nouvel essai. L'ancien 3/12 n'est pas un score comparable.
PROTOCOL = {
    "panel_version": PANEL_VERSION,
    "cases": 24,
    "generations_per_backend": 24,
    "total_generations_max": 48,
    "primary_metric": "full_compliance = vm_faithful_dev AND "
                      "structural_scoped_imposed AND "
                      "imposed_name_compliance AND "
                      "signature_compliance (same case)",
    "diagnostic_metric": "triple_intersection = vm_faithful_dev "
                         "AND structural_compliance AND "
                         "imposed_name_compliance (same case); "
                         "original three criteria, diagnostic only",
    "secondary_metrics": ["parse", "run", "vm_faithful_dev",
                          "structural_compliance",
                          "structural_scoped_imposed",
                          "imposed_name_compliance",
                          "signature_compliance",
                          "semantic_check_passed",
                          "triple_intersection"],
    "prompt": {
        "micro": "user instruction only, historical Q/R format",
        "qwen": "SYSTEM_PROMPT + same user instruction through "
                "the model's own chat template; no few-shot, "
                "no contract scaffold",
        "system_prompt_sha256": hashlib.sha256(
            SYSTEM_PROMPT.encode()).hexdigest(),
    },
    "micro_v5": {
        "checkpoint_identity_weights_sha256":
            "5fe06082fd2107b574331c9852d2b12c73890f2c3e9463ce17ae7a119478865f",
        "tokenizer_sha256":
            "0232448a2f5d06ea7b1978e548ba763d2cf5d6ac3dbe573c50e763c9352faf60",
        "temperature": 0.2, "top_p": 0.9,
        "repetition_penalty": 1.0, "frequency_penalty": 0.0,
        "no_repeat_ngram_size": 0, "max_new_tokens": 160,
        "seed": 1234,
    },
    "qwen2_5_coder_7b": {
        "role": "experimental reference only; not a UVI runtime "
                "dependency",
        # Préparation publique vérifiée côté revue, sans
        # chargement ni inférence (Ylan 7874181765).
        "artifact": {
            "source": "https://huggingface.co/Qwen/"
                      "Qwen2.5-Coder-7B-Instruct-GGUF",
            "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
            "byte_size": 4683073536,
            "sha256": "509287f78cb4d4cf6b3843734733b914b2c158e43"
                      "e22a7f4bf5e963800894d3c",
        },
        "runtime": {
            "name": "llama-server",
            "llama_cpp_build": "b13525",
            "llama_cpp_commit": "a902b6a89",
            "device": "cpu", "gpu_layers": 0,
            "host": "127.0.0.1", "port": "local ephemeral or "
                                          "explicit local port",
            "endpoint": "/v1/chat/completions",
            # Paramètres réels épinglés après prévol Qwen sans
            # génération côté revue (Ylan 7874278462/7874326465) :
            # un seul slot, 2 048 tokens pour ce slot, pas de
            # warmup. La commande du lanceur doit les transmettre.
            "parallel_slots": 1,
            "context_tokens_per_slot": 2048,
            "warmup": False,
            "messages": "distinct system and user messages; "
                        "manifest settings transmitted per case",
            "journal": "per case ID and status only; no prompt "
                       "or output text published",
        },
        "temperature": 0.0, "top_p": 1.0, "top_k": 1,
        "repeat_penalty": 1.0, "max_new_tokens": 192,
        "seed": 1234, "context_tokens": 2048, "threads": 4,
        "per_case_timeout_seconds": 180,
    },
    "budget": {
        "wall_clock_max_minutes": 90,
        "wall_clock_max_seconds_per_separate_execution": 5400,
        "wall_clock_enforced_before_each_case": True,
        "retries": 0, "repairs": 0, "training": 0,
        "frozen_bench_access": 0,
    },
    "execution_topology": {
        "separate_executions": True,
        "micro_v5_environment": "Piko environment (private "
                                "checkpoint stays there)",
        "qwen_environment": "review environment (public GGUF "
                            "there; no private weights transfer)",
        "same_complete_checkout": True,
        "checkout_identity": "SHA-256 over every tracked file "
                             "of the complete checkout; both "
                             "separate executions and the "
                             "aggregator must report the same "
                             "checkout_sha256; partial file "
                             "copies and dirty tracked trees "
                             "are refused for real entries",
        "shared_before_generation": ["manifest_sha256",
                                     "checkout_sha256",
                                     "scorer code SHA",
                                     "case IDs and order",
                                     "declared settings per backend"],
        "shared_after_generation": "per-ID metric rows and "
                                   "aggregates only; no raw "
                                   "outputs, prompts or weights",
        "infra_failure_vs_generation_failure": "distinguished "
            "per case (infra_failure); an infra failure is not "
            "scored as a model generation failure and voids "
            "comparability until rerun under a new amendment",
        "speed_comparison_between_machines": False,
    },
    "preflight": {
        "qwen_real_preflight_no_generation": "done in review "
            "environment (Ylan 7874326465): one slot, 2048 "
            "tokens, no warmup, health/model alias OK, server "
            "stopped, no generation request",
        "micro_real_preflight_no_generation": "load/check "
            "identity, config, tokenizer and manifest settings "
            "only, then stop; no generation",
        "qwen_weights_present_and_hash_pinned": True,
        "llama_cpp_present_and_version_recorded": True,
        "mem_available_min_gib_before_qwen_load": 6.0,
        "swap_not_counted_toward_ram": True,
        "stop_without_partial_score_if_preflight_fails": True,
    },
    "reporting": "paired aggregates by family and lost/gained; "
                 "no prompts, references, weights or raw outputs "
                 "published",
    "report_provenance": {
        "schema_version": 1,
        "produced_by": "shion_data.qwen_micro_comparison_evaluator",
        "fake_backend_reports_refused_by_aggregator": True,
        "locked_fields": ["manifest_sha256", "protocol_sha256",
                          "scorer_sha256", "settings",
                          "backend identity", "journal by case ID",
                          "report_sha256"],
        "metric_implications_validated": True,
        "aggregate_recomputed_from_rows": True,
    },
}


def local_availability():
    """Disponibilité locale, sans charger ni télécharger de modèle."""
    mem = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable", "SwapFree"):
                    mem[key] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    return {
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem.get("MemTotal"),
        "mem_available_bytes": mem.get("MemAvailable"),
        "swap_free_bytes": mem.get("SwapFree"),
        "disk_free_bytes": shutil.disk_usage(
            os.path.expanduser("~")).free,
        "llama_cli": shutil.which("llama-cli"),
        "llama_server": shutil.which("llama-server"),
        "ollama": shutil.which("ollama"),
    }


def _rec(cat, idx, prompt, code, expected, semantic):
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"] and check["vm_agree"]
            and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s" % (cat, check))
    return {
        "id": "qwenmicro-%s-%04d" % (cat, idx), "category": cat,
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

    for i in range(PER_CATEGORY):
        fn = next(names)
        start, step, limit = rng.randint(1, 9), rng.randint(2, 5), \
            rng.randint(18, 38)
        start2, limit2 = start + rng.randint(3, 8), limit + rng.randint(4, 11)
        def run(a, p, lim):
            total = a
            while total < lim:
                total += p
            return total
        code = (HEADER + "DEF %s(depart, pas, limite) ->\n"
                "    total = depart\n"
                "    %%%% total < limite ->\n"
                "        total = total + pas\n"
                "    _retour = total\n"
                "CALL %s(%d, %d, %d) -> premier\n! premier\n"
                "CALL %s(%d, %d, %d) -> second\n! second\n"
                % (fn, fn, start, step, limit,
                   fn, start2, step, limit2))
        prompt = _CTX + (
            "Définis exactement `DEF %s(depart, pas, limite)` : "
            "`total` commence à `depart`, puis une boucle WHILE "
            "(`%%%%`) ajoute `pas` tant que `total < limite`; "
            "renvoie `total`. Appelle-la avec (%d, %d, %d), "
            "affiche le résultat, puis avec (%d, %d, %d) et "
            "affiche ce second résultat."
            % (fn, start, step, limit, start2, step, limit2))
        extra = (start2 + 2, step, limit2 + step)
        records.append(_rec(
            "def_while_named", i, prompt, code,
            [str(run(start, step, limit)),
             str(run(start2, step, limit2))],
            {"type": "extra_call", "args": list(extra),
             "expected_extra": str(run(*extra))}))

    for i in range(PER_CATEGORY):
        fn = next(names)
        rows, cols, step = rng.randint(2, 5), rng.randint(2, 6), \
            rng.randint(2, 7)
        rows2, cols2 = rows + 1, cols + rng.randint(1, 3)
        code = (HEADER + "DEF %s(lignes, colonnes, pas) ->\n"
                "    total = 0\n"
                "    %% lignes ->\n"
                "        %% colonnes ->\n"
                "            total = total + pas\n"
                "    _retour = total\n"
                "CALL %s(%d, %d, %d) -> premier\n! premier\n"
                "CALL %s(%d, %d, %d) -> second\n! second\n"
                % (fn, fn, rows, cols, step, fn, rows2, cols2, step))
        prompt = _CTX + (
            "Définis exactement `DEF %s(lignes, colonnes, pas)` : "
            "avec deux répétitions imbriquées, la première "
            "`%% lignes`, la seconde `%% colonnes` à l'intérieur, "
            "ajoute `pas` à `total` à chaque case et renvoie "
            "`total`. Appelle-la avec (%d, %d, %d), affiche le "
            "résultat, puis avec (%d, %d, %d) et affiche ce "
            "second résultat."
            % (fn, rows, cols, step, rows2, cols2, step))
        extra = (rows2 + 1, cols2, step + 1)
        records.append(_rec(
            "def_nested_named", i, prompt, code,
            [str(rows * cols * step), str(rows2 * cols2 * step)],
            {"type": "extra_call", "args": list(extra),
             "expected_extra": str(extra[0] * extra[1] * extra[2])}))

    for i in range(PER_CATEGORY):
        fn = next(names)
        start, tours, seuil, gain = rng.randint(0, 8), \
            rng.randint(3, 7), rng.randint(9, 24), rng.randint(3, 6)
        start2 = start + rng.randint(4, 9)
        def run(a):
            total = a
            for _ in range(tours):
                total += gain if total >= seuil else 1
            return total
        code = (HEADER + "DEF %s(depart, tours, seuil) ->\n"
                "    total = depart\n"
                "    %% tours ->\n"
                "        ~ total >= seuil ->\n"
                "            total = total + %d\n"
                "        || ->\n"
                "            total = total + 1\n"
                "    _retour = total\n"
                "CALL %s(%d, %d, %d) -> premier\n! premier\n"
                "CALL %s(%d, %d, %d) -> second\n! second\n"
                % (fn, gain, fn, start, tours, seuil,
                   fn, start2, tours, seuil))
        prompt = _CTX + (
            "Définis exactement `DEF %s(depart, tours, seuil)` : "
            "`total` commence à `depart`; répète `tours` fois : "
            "si `total >= seuil`, ajoute %d, sinon ajoute 1, "
            "avec la condition dans la répétition; renvoie "
            "`total`. Appelle-la avec (%d, %d, %d), affiche le "
            "résultat, puis avec (%d, %d, %d) et affiche ce "
            "second résultat."
            % (fn, gain, start, tours, seuil, start2, tours, seuil))
        extra_start = seuil + rng.randint(1, 5)
        records.append(_rec(
            "def_condition_loop_named", i, prompt, code,
            [str(run(start)), str(run(start2))],
            {"type": "extra_call",
             "args": [extra_start, tours, seuil],
             "expected_extra": str(run(extra_start))}))

    for i in range(PER_CATEGORY):
        fn = next(names)
        seuil, k = rng.randint(8, 35), rng.randint(2, 6)
        body = ("DEF %s(n) ->\n    ~ n %s %d ->\n"
                "        _retour = n * %d\n    || ->\n"
                "        _retour = n + %d\n")
        calls = ("CALL %s(%d) -> premier\n! premier\n"
                 "CALL %s(%d) -> second\n! second\n"
                 % (fn, seuil, fn, seuil - 1))
        code = HEADER + body % (fn, ">=", seuil, k, k) + calls
        faulty = HEADER + body % (fn, ">", seuil, k, k) + calls
        prompt = _CTX + (
            "Corrige le programme ci-dessous sans changer le nom "
            "exactement imposé `DEF %s(n)` ni les appels. La "
            "fonction doit renvoyer n*%d dès que n atteint %d "
            "(égalité comprise), sinon n+%d, avec une condition "
            "dans la fonction. Donne uniquement le programme "
            "corrigé complet :\n```uvi\n%s```"
            % (fn, k, seuil, k, faulty))
        extra = seuil + rng.randint(2, 9)
        records.append(_rec(
            "diagnostic_def_named", i, prompt, code,
            [str(seuil * k), str(seuil - 1 + k)],
            {"type": "extra_call", "args": [extra],
             "expected_extra": str(extra * k)}))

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
        "distinct_prompts": len({r["messages"][1]["content"]
                                 for r in records}),
        "normalized_prompt_templates": len({
            normalized_signature(r["messages"][1]["content"])
            for r in records}),
        "primary_metric": PROTOCOL["primary_metric"],
        "diagnostic_metric": PROTOCOL["diagnostic_metric"],
        "protocol_sha256": hashlib.sha256(json.dumps(
            PROTOCOL, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest(),
        "scope": "lot dev distinct figé avant génération; "
                 "mesure ciblée, pas de généralisation; "
                 "ancien 3/12 non comparable",
        "cases": [{
            "id": r["id"], "category": r["category"],
            "prompt_sha256": prompt_digest(
                r["messages"][1]["content"]),
            "code_sha256": code_digest(
                r["messages"][2]["content"]),
            "output_sha256": output_digest(r["expected_output"]),
            "prompt_normalized_sha256": normalized_signature(
                r["messages"][1]["content"]),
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
