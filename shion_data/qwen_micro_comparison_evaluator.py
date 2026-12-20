"""Lanceur du comparatif Qwen/Micro : preuve à blanc 24+24.

Ylan 6426116848 : prouver le lanceur et ses contrôles de nom,
signature, structure et appel hors exemples, sans lancer ni
télécharger de modèle. Ylan 7874170020/7874181765 : préparer
les entrées réelles séparées (Micro v5 ici, Qwen via
``llama-server`` CPU sur port local côté revue), verrouiller
la provenance des rapports et les implications des métriques,
et refuser les rapports factices à l'agrégation. Les entrées
réelles exigent une confirmation explicite et leurs prévols ;
aucun chargement, aucune inférence ni aucun téléchargement
n'est fait par la présente préparation. Banc figé fermé.
Ylan 7874278462/7874326465 : paramètres réels épinglés avant
mesure — un slot llama-server de 2 048 tokens, pas de warmup,
même checkout complet des deux côtés (empreinte de tous les
fichiers suivis dans la provenance, arbre suivi propre exigé
pour les entrées réelles), limite murale 90 minutes appliquée
avant chaque cas de chaque exécution séparée, prévol Micro
réel sans génération (``--preflight-micro`` : identité,
config, tokenizer, couches lisibles et réglages du manifeste
vérifiés, puis arrêt, aucune génération). Prévol Qwen réel
terminé côté revue sans génération. En attente du feu vert
pour le comparatif.

Contrôles séparés, jamais fusionnés dans le rapport :
- nom imposé : fonction définie ET appelée sous le nom exact ;
- signature : ce même DEF, paramètres exacts et dans l'ordre,
  une seule définition ;
- structure : constructions AST imposées par la famille,
  mesurées séparément sur tout le programme ;
- structure scopée : les mêmes constructions, mais dans le
  corps de la fonction imposée elle-même (hors corps d'une
  fonction auxiliaire imbriquée) — une boucle dans une
  auxiliaire ne valide pas la fonction imposée (Ylan
  6426139000) ;
- appel hors exemples : un appel supplémentaire, avec des
  arguments absents des appels affichés, ajouté après le
  programme sur la fonction réellement définie (le nom imposé
  reste mesuré séparément, comme dans l'ablation contrat) ;
- fidélité VM dev : parse + exécution interpréteur/VM + trace
  nominale exacte + appel hors exemples conforme. Une sortie
  mémorisée sur les valeurs nominales ne passe donc pas.
Scores figés avant inférence (Ylan 6426155594, aucune
génération n'a eu lieu) : critère principal ``full_compliance``
= VM + structure scopée à la fonction imposée + nom exact +
signature exacte, même cas ; ``triple_intersection`` conserve
sa définition originale à trois critères (VM + structure
globale + nom) en diagnostic seulement. Un paramètre renommé
ou une boucle reléguée dans une auxiliaire conserve donc le
triple diagnostic mais pas ``full_compliance`` ; les métriques
séparées restent rapportées telles quelles. Pour
``def_condition_loop_named``, la condition doit être
réellement imbriquée dans la répétition
(``condition_in_loop``), pas seulement dans la fonction.

Exécutions séparées possibles sans transférer de poids
privés : Micro chez Piko, Qwen dans l'environnement de
revue, même manifeste/scorer/réglages déclarés, rapports par
ID sans texte brut pour agrégation (``run_backend`` +
``merge_separate_reports``). Panne d'infrastructure distinguée
d'un échec de génération ; pas de comparaison de vitesse
entre machines.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import (HTTPRedirectHandler, ProxyHandler,
                            Request, build_opener)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

MANIFEST_PATH = os.path.join(
    HERE, "data", "qwen_micro_comparison_panel_manifest.json")
BACKENDS = ("micro_v5", "qwen2_5_coder_7b")
SETTINGS_KEYS = {
    "micro_v5": ("temperature", "top_p", "repetition_penalty",
                 "frequency_penalty", "no_repeat_ngram_size",
                 "max_new_tokens", "seed"),
    "qwen2_5_coder_7b": ("temperature", "top_p", "top_k",
                         "repeat_penalty", "max_new_tokens",
                         "seed", "context_tokens", "threads",
                         "per_case_timeout_seconds"),
}


PRODUCER = "shion_data.qwen_micro_comparison_evaluator"
REPORT_SCHEMA_VERSION = 1
EXPECTED_MICRO_CHECKPOINT = os.path.expanduser(
    "~/workspace/runs/track-b-v5-micro")
EXPECTED_MICRO_IDENTITY = {
    "weights_sha256":
        "5fe06082fd2107b574331c9852d2b12c73890f2c3e9463ce17ae7a119478865f",
    "tokenizer_sha256":
        "0232448a2f5d06ea7b1978e548ba763d2cf5d6ac3dbe573c50e763c9352faf60",
    "weight_files": 116,
}
QWEN_ARTIFACT = {
    "source": "https://huggingface.co/Qwen/"
              "Qwen2.5-Coder-7B-Instruct-GGUF",
    "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "byte_size": 4683073536,
    "sha256": "509287f78cb4d4cf6b3843734733b914b2c158e43"
              "e22a7f4bf5e963800894d3c",
}
WALL_CLOCK_MAX_SECONDS = 90 * 60
LLAMA_PARALLEL_SLOTS = 1
LLAMA_CONTEXT_TOKENS_PER_SLOT = 2048
LLAMA_WARMUP = False
LLAMA_CPP_BUILD = "b13525"
LLAMA_CPP_COMMIT = "a902b6a89"
QWEN_ALIAS = "qwen2.5-coder-7b-instruct-q4_k_m"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scorer_sha256():
    """Empreinte du scorer + du générateur de lot réellement lus."""
    entries = []
    for name in ("qwen_micro_comparison_evaluator.py",
                 "qwen_micro_comparison_panel.py",
                 "loop_failure_diagnostic_panel.py",
                 "synthetic.py", "synthetic_v8_diversity.py",
                 "dev_evaluator.py"):
        entries.append("%s:%s" % (name, _file_sha256(
            os.path.join(HERE, name))))
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


_CHECKOUT_CACHE = {}


def _git_text(*args):
    done = subprocess.run(
        ["git", "-C", REPO_ROOT] + list(args),
        capture_output=True, text=True, timeout=60, check=False)
    if done.returncode != 0:
        raise SystemExit(
            "qwen_micro: checkout complet illisible via git "
            "(fail-closed): %s" % (done.stderr.strip()[:200],))
    return done.stdout


def checkout_identity():
    """Identité du checkout complet, sans aucun texte publié.

    Empreinte SHA-256 sur le chemin et le contenu de chaque
    fichier suivi par git. Les deux exécutions séparées et
    l'agrégateur doivent obtenir la même empreinte : une copie
    partielle de fichiers, un autre commit ou un fichier suivi
    modifié donne une autre identité et le rapport est refusé.
    ``clean`` dit si l'arbre suivi est propre (aucune
    modification ni fichier non suivi non ignoré).
    """
    if "identity" in _CHECKOUT_CACHE:
        return dict(_CHECKOUT_CACHE["identity"])
    listing = _git_text("ls-files", "-z")
    paths = [p for p in listing.split("\0") if p]
    if not paths:
        raise SystemExit(
            "qwen_micro: checkout sans fichier suivi "
            "(fail-closed)")
    entries = []
    for rel in sorted(paths):
        path = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(path):
            raise SystemExit(
                "qwen_micro: fichier suivi absent du checkout "
                "complet: %s (fail-closed)" % rel)
        entries.append("%s:%s" % (rel, _file_sha256(path)))
    status = _git_text("status", "--porcelain")
    identity = {
        "checkout_sha256": hashlib.sha256(
            "\n".join(entries).encode()).hexdigest(),
        "tracked_files": len(paths),
        "clean": status.strip() == "",
    }
    _CHECKOUT_CACHE["identity"] = identity
    return dict(identity)


def require_complete_checkout(checkout_fn=None):
    """Checkout complet et propre, avant tout chargement réel."""
    identity = (checkout_fn or checkout_identity)()
    if not identity.get("clean"):
        raise SystemExit(
            "qwen_micro: checkout non propre (modifications ou "
            "fichiers non suivis) — même checkout complet exigé "
            "des deux côtés (fail-closed, avant chargement)")
    return identity


def protocol_sha256():
    # Même formule que panel_manifest() : le manifeste figé et
    # le rapport doivent porter exactement la même empreinte.
    from shion_data.qwen_micro_comparison_panel import PROTOCOL
    return hashlib.sha256(json.dumps(
        PROTOCOL, sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()


def expected_provenance(label, fake_backend=False, port=None):
    """Provenance exacte attendue pour un rapport séparé.

    Ce n'est pas une signature cryptographique : c'est un verrou
    de cohérence. Un rapport factice, un autre checkpoint, un
    autre artefact/runtime ou un scorer différent est refusé.
    Le port Qwen est le seul champ variable admis (port local
    éphémère ou explicite), validé séparément.
    """
    if label not in BACKENDS:
        raise ValueError("backend inconnu: %r" % (label,))
    if fake_backend:
        return {"mode": "fake", "backend": label,
                "environment": "local_fake"}
    checkout_sha = checkout_identity()["checkout_sha256"]
    if label == "micro_v5":
        return {
            "mode": "real", "backend": label,
            "environment": "piko",
            "runtime": "shion_engine_cpu",
            "checkout_sha256": checkout_sha,
            "checkpoint_identity": dict(EXPECTED_MICRO_IDENTITY),
        }
    return {
        "mode": "real", "backend": label,
        "environment": "review",
        "runtime": "llama-server",
        "checkout_sha256": checkout_sha,
        "device": "cpu", "gpu_layers": 0,
        "parallel_slots": LLAMA_PARALLEL_SLOTS,
        "context_tokens_per_slot":
            LLAMA_CONTEXT_TOKENS_PER_SLOT,
        "warmup": LLAMA_WARMUP,
        "host": "127.0.0.1", "port": port,
        "endpoint": "/v1/chat/completions",
        "model_alias": QWEN_ALIAS,
        "artifact": dict(QWEN_ARTIFACT),
        "llama_cpp_build": LLAMA_CPP_BUILD,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
    }


def load_panel():
    """Régénère les 24 cas et refuse si l'ancre diffère."""
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.qwen_micro_comparison_panel import (
        generate_panel, manifest_sha256, panel_manifest)
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        anchor = json.load(handle)
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    records = generate_panel(ph, oh)
    manifest = panel_manifest(records)
    if manifest != anchor["manifest"] or \
            manifest_sha256(manifest) != anchor["manifest_sha256"]:
        raise SystemExit("qwen_micro: ancre 24 != manifeste "
                         "régénéré (fail-closed, avant génération)")
    if len(records) != 24:
        raise SystemExit("qwen_micro: panel != 24 cas")
    return records, anchor


def backend_settings(label):
    from shion_data.qwen_micro_comparison_panel import PROTOCOL
    if label not in BACKENDS:
        raise ValueError("backend inconnu: %r" % (label,))
    return {k: PROTOCOL[label][k] for k in SETTINGS_KEYS[label]}


def backend_request(label, record):
    """Requête par cas, sans scaffold ni few-shot.

    Micro reçoit uniquement le message utilisateur (format
    historique). Qwen reçoit deux messages distincts, système
    puis utilisateur, que ``llama-server`` passe au gabarit de
    chat du modèle ; ils ne sont jamais concaténés ici.
    """
    from shion_data.synthetic import SYSTEM_PROMPT
    instruction = record["messages"][1]["content"]
    if label == "micro_v5":
        messages = [{"role": "user", "content": instruction}]
    elif label == "qwen2_5_coder_7b":
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction}]
    else:
        raise ValueError("backend inconnu: %r" % (label,))
    return {"id": record["id"], "category": record["category"],
            "messages": messages}


def format_prompt(label, record):
    """Vue texte historique (tests/lecture), pas le transport Qwen."""
    request = backend_request(label, record)
    return "\n\n".join(m["content"] for m in request["messages"])


def imposed_signature(record):
    """Nom + paramètres imposés, extraits de la consigne."""
    match = re.search(
        r"DEF\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
        record["messages"][1]["content"])
    if not match:
        raise ValueError("signature imposée introuvable: %s"
                         % record["id"])
    params = [p.strip() for p in match.group(2).split(",")
              if p.strip()]
    return match.group(1), params


def _candidate_defs(code):
    """{nom: [listes de paramètres]} via le parseur réel."""
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return {}
    defs = {}

    def visit(children):
        for node in children or []:
            if isinstance(node, engine.DefNode):
                defs.setdefault(node.name, []).append(
                    list(node.params))
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub)

    visit(nodes)
    return defs


def _imposed_scoped_constructs(code, imposed, calls):
    """Constructions dans le corps de la fonction imposée.

    Le corps d'une fonction auxiliaire (imbriquée ou non) ne
    compte pas : seule la fonction imposée, définie exactement
    une fois, est parcourue, sans descendre dans un DEF
    imbriqué. ``function`` exige en plus un appel au nom imposé.
    """
    found = {"loop": False, "for_loop": False,
             "while_loop": False, "nested_loops": False,
             "condition": False, "condition_in_loop": False,
             "condition_in_function": False, "function": False}
    try:
        import uvi_engine as engine
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception:
        return found
    bodies = []

    def collect(children):
        for node in children or []:
            if isinstance(node, engine.DefNode):
                if node.name == imposed:
                    bodies.append(node.body)
                # Ne pas descendre : un DEF auxiliaire, même
                # imbriqué dans la fonction imposée, est hors
                # périmètre scopé.
                continue
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    collect(sub)

    collect(nodes)
    if len(bodies) != 1:
        return found

    def visit(children, loop_depth):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                found["unknown"] = True
                continue
            if isinstance(node, engine.DefNode):
                continue
            depth = loop_depth
            if isinstance(node, (engine.ForNode, engine.WhileNode)):
                found["loop"] = True
                found["for_loop" if isinstance(node, engine.ForNode)
                      else "while_loop"] = True
                if loop_depth:
                    found["nested_loops"] = True
                depth = loop_depth + 1
            elif isinstance(node, engine.IfNode):
                found["condition"] = True
                found["condition_in_function"] = True
                if loop_depth:
                    found["condition_in_loop"] = True
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, depth)

    visit(bodies[0], 0)
    if found.pop("unknown", False):
        return {k: False for k in found}
    found["function"] = imposed in calls
    return found


def _extra_call_check(record, code, defs, calls):
    """Appel hors exemples sur la fonction réellement définie.

    Lot boucles (Ylan @ 3788343) : ``parameter_controls``
    validé fail-closed — un contrôle par paramètre, un seul
    paramètre touché, résultat différent de la base — puis
    base et contrôles exécutés séparément sur le candidat
    d'origine, sans requête modèle supplémentaire. Le
    comparatif 24 garde son appel unique ``extra_call``.
    """
    from shion_data.synthetic import verify_code
    semantic = record["semantic_check"]
    if semantic["type"] == "extra_call":
        probes = [("extra_call", semantic["args"],
                   semantic["expected_extra"])]
    elif semantic["type"] == "parameter_controls":
        base = semantic["base_args"]
        controls = semantic["controls"]
        if len(controls) != len(base):
            raise ValueError(
                "contrôles de paramètres incomplets")
        probes = [("base", base, semantic["base_output"])]
        for idx, control in enumerate(controls):
            args = control["args"]
            if (control["parameter_index"] != idx
                    or len(args) != len(base)
                    or [j for j, (a, b) in enumerate(
                        zip(args, base)) if a != b] != [idx]
                    or control["expected_extra"]
                    == semantic["base_output"]):
                raise ValueError(
                    "contrôle de paramètre non discriminant")
            probes.append(("parameter_%d" % idx, args,
                           control["expected_extra"]))
        for label in ("zero_turn", "one_turn"):
            probe = semantic.get(label)
            if probe is not None:
                # Sondes zéro/un tour (Ylan 6431807684,
                # 6431960870) : appels ajoutés sur le
                # candidat d'origine, jamais un
                # remplacement ; fail-closed si mal formées.
                if (not isinstance(probe, dict)
                        or len(probe.get("args", []))
                        != len(base)
                        or not isinstance(
                            probe.get("expected"), str)):
                    raise ValueError(
                        "sonde %s mal formée" % label)
                probes.append((label, probe["args"],
                               probe["expected"]))
    else:
        raise ValueError(
            "semantic_check inconnu: %r" % (semantic,))
    imposed, _params = imposed_signature(record)
    if imposed in defs:
        name = imposed
    elif defs:
        name = sorted(defs)[0]
    else:
        return False
    if name not in calls:
        return False
    for _label, values, expected_extra in probes:
        args = ", ".join(str(a) for a in values)
        variant = (code.rstrip("\n")
                   + "\nCALL %s(%s) -> controle_hors_exemples\n"
                     "! controle_hors_exemples\n"
                   % (name, args))
        expected = list(record["expected_output"]) + [
            expected_extra]
        check = verify_code(variant, expected)
        if not (check["parse"] and check["run"]
                and check["vm_agree"]
                and check["output_match"]):
            return False
    return True


def _semantic_probes(record):
    semantic = record["semantic_check"]
    if semantic["type"] == "extra_call":
        return [("extra_call", semantic["args"],
                 semantic["expected_extra"])]
    if semantic["type"] == "parameter_controls":
        probes = [("base", semantic["base_args"],
                   semantic["base_output"])]
        probes += [("parameter_%d" % c["parameter_index"],
                    c["args"], c["expected_extra"])
                   for c in semantic["controls"]]
        for label in ("zero_turn", "one_turn"):
            if semantic.get(label) is not None:
                probes.append((label,
                               semantic[label]["args"],
                               semantic[label]["expected"]))
        return probes
    raise ValueError(
        "semantic_check inconnu: %r" % (semantic,))


def _sanitized_code(value):
    import re
    if not value:
        return None
    match = re.match(r"[A-Z][A-Z0-9_]*", str(value))
    return match.group(0) if match else "ENGINE_STOP"


def semantic_probe_diagnostics(record, code):
    """Journal par sonde, codes assainis (Ylan 6432484048).

    Un arrêt des deux moteurs et une sortie fausse sur la
    seule sonde ``zero_turn`` étaient rejetés mais
    journalisés tous deux ``contract_mismatch`` sans codes,
    le diagnostic global ne regardant que les appels
    affichés. Chaque sonde rapporte ici sa classe
    (``both_engines_execution_stop``,
    ``tree_walker_execution_stop``, ``vm_execution_stop``,
    ``vm_output_disagreement``, ``trace_mismatch``,
    ``not_parsed``, ``compliant``), les codes VM et
    tree-walker séparés et la position du premier écart de
    sortie. Ylan 6432550894 (79/79) : quand seule la VM
    diverge (arrêt VM ou sortie VM différente, tree-walker
    conforme), le premier écart est indexé sur la sortie VM
    aussi, pas seulement sur celle du tree-walker — sinon
    il restait ``None``. Diagnostic seul, aucun score
    modifié, aucun message ni contenu journalisé.
    """
    from shion_data.synthetic import run_vm, verify_code
    if not (code or "").strip() or not verify_code(
            code, record["expected_output"])["parse"]:
        return [{"probe": label, "passed": False,
                 "behavior_class": "not_parsed",
                 "vm_error_code": None,
                 "tree_walker_error_code": None,
                 "first_output_gap_index": None}
                for label, _args, _exp in _semantic_probes(record)]
    defs = _candidate_defs(code)
    imposed, _params = imposed_signature(record)
    name = imposed if imposed in defs else (
        sorted(defs)[0] if defs else None)
    if name is None:
        return [{"probe": label, "passed": False,
                 "behavior_class": "contract_mismatch",
                 "vm_error_code": None,
                 "tree_walker_error_code": None,
                 "first_output_gap_index": None}
                for label, _args, _exp in _semantic_probes(record)]
    out = []
    for label, values, expected_extra in _semantic_probes(record):
        args = ", ".join(str(a) for a in values)
        variant = (code.rstrip("\n")
                   + "\nCALL %s(%s) -> controle_hors_exemples\n"
                     "! controle_hors_exemples\n"
                   % (name, args))
        expected = list(record["expected_output"]) + [
            expected_extra]
        check = verify_code(variant, expected)
        trapped = check.get("vm_trapped")
        vm_actual = check.get("vm_output")
        if not check["parse"]:
            behavior = "not_parsed"
        elif not check["run"]:
            if trapped is None and "vm_output" not in check:
                vm_actual, trapped = run_vm(variant)
            behavior = ("both_engines_execution_stop"
                        if trapped else
                        "tree_walker_execution_stop")
        elif not check["vm_agree"] and trapped:
            behavior = "vm_execution_stop"
        elif not check["vm_agree"]:
            behavior = "vm_output_disagreement"
        elif not check["output_match"]:
            behavior = "trace_mismatch"
        else:
            behavior = "compliant"
        diagnostics = check.get("diagnostics") or []
        tree_code = (diagnostics[0].get("kind")
                     if diagnostics else None)
        if tree_code is None and behavior in (
                "both_engines_execution_stop",
                "tree_walker_execution_stop"):
            tree_code = _sanitized_code(check.get("error"))
        def _first_gap(actual):
            return next(
                (i for i, (a, e) in enumerate(
                    zip(actual, expected)) if a != e),
                min(len(actual), len(expected))
                if len(actual) != len(expected) else None)
        # Premier écart sur les deux moteurs (Ylan
        # 6432550894) : si seule la VM diverge, sa sortie
        # tronquée/fausse indexe l'écart même quand le
        # tree-walker est conforme.
        gaps = [g for g in (
            _first_gap(check.get("actual_output") or []),
            _first_gap(vm_actual or []))
            if g is not None]
        gap = min(gaps) if gaps else None
        if gap is None and behavior in (
                "vm_execution_stop",
                "both_engines_execution_stop",
                "tree_walker_execution_stop"):
            # Arrêt après la dernière sortie attendue :
            # l'écart est à la position de complétion.
            gap = len(expected)
        out.append({
            "probe": label,
            "passed": behavior == "compliant",
            "behavior_class": behavior,
            "vm_error_code": _sanitized_code(trapped),
            "tree_walker_error_code": _sanitized_code(tree_code),
            "first_output_gap_index": gap,
        })
    return out


def semantic_failed_probe(record, code):
    """ID de la première sonde de contrôle en échec.

    Ylan 6431960870 : si seul un appel de contrôle échoue,
    signaler lequel (``base``, ``parameter_N``,
    ``zero_turn``, ``one_turn``) au lieu d'un booléen muet.
    Diagnostic seul, aucun score modifié ; None si toutes
    les sondes passent ou si le candidat n'est pas parsable.
    """
    from shion_data.synthetic import verify_code
    if not verify_code(code, record["expected_output"])["parse"]:
        return None
    defs = _candidate_defs(code)
    imposed, _params = imposed_signature(record)
    name = imposed if imposed in defs else (
        sorted(defs)[0] if defs else None)
    if name is None:
        return None
    # Réutilise la validation fail-closed des sondes via un
    # passage complet étiqueté, sans requête modèle.
    semantic = record["semantic_check"]
    if semantic["type"] == "extra_call":
        probes = [("extra_call", semantic["args"],
                   semantic["expected_extra"])]
    elif semantic["type"] == "parameter_controls":
        probes = [("base", semantic["base_args"],
                   semantic["base_output"])]
        probes += [("parameter_%d" % c["parameter_index"],
                    c["args"], c["expected_extra"])
                   for c in semantic["controls"]]
        for label in ("zero_turn", "one_turn"):
            if semantic.get(label) is not None:
                probes.append((label,
                               semantic[label]["args"],
                               semantic[label]["expected"]))
    else:
        raise ValueError(
            "semantic_check inconnu: %r" % (semantic,))
    for label, values, expected_extra in probes:
        args = ", ".join(str(a) for a in values)
        variant = (code.rstrip("\n")
                   + "\nCALL %s(%s) -> controle_hors_exemples\n"
                     "! controle_hors_exemples\n"
                   % (name, args))
        expected = list(record["expected_output"]) + [
            expected_extra]
        check = verify_code(variant, expected)
        if not (check["parse"] and check["run"]
                and check["vm_agree"]
                and check["output_match"]):
            return label
    return None


def _required_constructs(category):
    """Branchement explicite des catégories connues du scorer.

    Comparatif 24 (4 catégories) et lot diagnostic boucles
    indépendant (Ylan 6426651989 : ``def_while_countdown_named``
    et ``def_condition_loop_cap_named``) ; toute autre
    catégorie est refusée fail-closed au lieu d'un KeyError
    ou d'un repli silencieux. La métrique est inchangée.
    """
    from shion_data.loop_failure_diagnostic_panel import (
        REQUIRED as LOOP_REQUIRED)
    from shion_data.while_lock_diagnostic_panel import (
        REQUIRED as WHILE_REQUIRED)
    from shion_data.qwen_micro_comparison_panel import REQUIRED
    table = dict(REQUIRED)
    for name in ("def_while_countdown_named",
                 "def_condition_loop_cap_named"):
        table[name] = LOOP_REQUIRED[name]
    table.update(WHILE_REQUIRED)
    if category not in table:
        raise ValueError(
            "catégorie inconnue du scorer: %r (fail-closed)"
            % (category,))
    return table[category]


def score(record, text):
    from shion_data.dev_evaluator import extract_code
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import ast_constructs
    required = _required_constructs(record["category"])
    code = extract_code(text or "")
    if not code.strip():
        # Timeout/erreur backend : échec du cas, pas un programme
        # vide qui parserait.
        check = {"parse": False, "run": False, "vm_agree": False,
                 "output_match": False}
    else:
        check = verify_code(code, record["expected_output"])
    constructs = ast_constructs(code)
    defs = _candidate_defs(code) if check["parse"] else {}
    imposed, params = imposed_signature(record)
    imposed_ok = bool(imposed in defs
                      and imposed in constructs["function_calls"])
    signature_ok = bool(defs.get(imposed) == [params])
    structural = all(constructs.get(n)
                     for n in required)
    scoped = _imposed_scoped_constructs(
        code, imposed, constructs["function_calls"]) \
        if check["parse"] else {}
    structural_scoped = all(scoped.get(n)
                            for n in required)
    semantic_ok = _extra_call_check(
        record, code, defs, constructs["function_calls"]) \
        if check["parse"] else False
    vm = bool(check["parse"] and check["run"]
              and check["vm_agree"] and check["output_match"]
              and semantic_ok)
    return {"id": record["id"], "category": record["category"],
            "parse": bool(check["parse"]),
            "run": bool(check["run"]),
            "vm_faithful_dev": vm,
            "structural_compliance": bool(structural),
            "structural_scoped_imposed": bool(structural_scoped),
            "imposed_name_compliance": imposed_ok,
            "signature_compliance": signature_ok,
            "semantic_check_passed": bool(semantic_ok),
            "infra_failure": False,
            "triple_intersection": bool(
                vm and structural and imposed_ok),
            "full_compliance": bool(
                vm and structural_scoped and imposed_ok
                and signature_ok)}


_KEYS = ("parse", "run", "vm_faithful_dev",
         "structural_compliance", "structural_scoped_imposed",
         "imposed_name_compliance",
         "signature_compliance", "semantic_check_passed",
         "triple_intersection", "full_compliance")


def _core(rows):
    out = {k: sum(1 for r in rows if r[k]) for k in _KEYS}
    out["infra_failure"] = sum(
        1 for r in rows if r.get("infra_failure"))
    out["n"] = len(rows)
    return out


def aggregate(rows):
    out = _core(rows)
    out["by_category"] = {
        c: _core([r for r in rows if r["category"] == c])
        for c in sorted({r["category"] for r in rows})}
    return out


def paired_aggregate(before_rows, after_rows):
    """Perdus/gagnés Micro -> Qwen, total et par famille."""
    if [r["id"] for r in before_rows] != \
            [r["id"] for r in after_rows]:
        raise ValueError("agrégat apparié: IDs non appariés "
                         "(fail-closed)")

    def diff(pairs):
        return {k: {
            "before": sum(1 for b, _ in pairs if b[k]),
            "after": sum(1 for _, a in pairs if a[k]),
            "lost": sum(1 for b, a in pairs if b[k] and not a[k]),
            "gained": sum(1 for b, a in pairs
                          if a[k] and not b[k]),
            "n": len(pairs)} for k in _KEYS}

    pairs = list(zip(before_rows, after_rows))
    return {"total": diff(pairs),
            "by_category": {
                c: diff([(b, a) for b, a in pairs
                         if b["category"] == c])
                for c in sorted({b["category"]
                                 for b in before_rows})}}


_ROW_KEYS = frozenset(("id", "category", "infra_failure") + _KEYS)
_REPORT_KEYS = frozenset((
    "schema_version", "produced_by", "fake_backend", "label",
    "manifest_sha256", "protocol_sha256", "scorer_sha256",
    "settings", "generations", "rows", "aggregate", "journal",
    "provenance", "wall_clock_seconds",
    "wall_clock_max_seconds", "report_sha256"))
_JOURNAL_KEYS = frozenset((
    "id", "category", "attempt", "status", "settings_sha256"))


def validate_row_implications(row):
    """Implications/équivalences exactes des métriques d'une ligne.

    Ylan 7874170020 : une ligne déclarée conforme malgré
    parse/run faux ne doit plus passer. Les scores conjoints
    sont recalculés, pas seulement bornés par implication.
    """
    def fail(message):
        raise ValueError("ligne %s: %s (fail-closed)"
                         % (row.get("id"), message))

    if row["run"] and not row["parse"]:
        fail("run vrai sans parse")
    for key in ("structural_compliance",
                "structural_scoped_imposed",
                "imposed_name_compliance",
                "signature_compliance", "semantic_check_passed",
                "vm_faithful_dev"):
        if row[key] and not row["parse"]:
            fail("%s vrai sans parse" % key)
    if row["semantic_check_passed"] and not row["run"]:
        fail("appel hors exemples vrai sans exécution")
    if row["vm_faithful_dev"] and not (
            row["run"] and row["semantic_check_passed"]):
        fail("fidélité VM sans run/appel hors exemples")
    if row["structural_scoped_imposed"] and not \
            row["structural_compliance"]:
        fail("structure scopée vraie sans structure globale")
    if row["structural_scoped_imposed"] and not \
            row["imposed_name_compliance"]:
        fail("structure scopée vraie sans nom imposé")
    if row["triple_intersection"] != bool(
            row["vm_faithful_dev"]
            and row["structural_compliance"]
            and row["imposed_name_compliance"]):
        fail("triple_intersection incohérent avec ses critères")
    if row["full_compliance"] != bool(
            row["vm_faithful_dev"]
            and row["structural_scoped_imposed"]
            and row["imposed_name_compliance"]
            and row["signature_compliance"]):
        fail("full_compliance incohérent avec ses critères")
    if row["infra_failure"] and any(row[k] for k in _KEYS):
        fail("panne d'infrastructure avec métrique vraie")


def _validate_provenance(label, provenance, fake_backend):
    if not isinstance(provenance, dict):
        raise ValueError("rapport %s: provenance absente" % label)
    port = provenance.get("port")
    if label == "qwen2_5_coder_7b" and not fake_backend:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(
                "rapport %s: port local invalide" % label)
    expected = expected_provenance(
        label, fake_backend=fake_backend, port=port)
    if provenance != expected:
        raise ValueError(
            "rapport %s: provenance divergente ou factice "
            "(fail-closed)" % label)


def _seal_report(report):
    sealed = dict(report)
    sealed.pop("report_sha256", None)
    sealed["report_sha256"] = _canonical_sha256(sealed)
    return sealed


def run_backend(records, label, backend, *, manifest_sha256,
                provenance, fake_backend=False, monotonic=None):
    """Une exécution séparée : 24 générations, un seul backend.

    ``backend(request, settings) -> text`` reçoit l'ID, la
    catégorie et les messages distincts du cas. Le journal
    publié ne contient que ID/catégorie/tentative/statut et
    l'empreinte des réglages : aucun prompt ni texte de sortie.
    Une exception est une panne d'infrastructure du cas, sans
    relance. La provenance doit déjà être celle attendue :
    un backend factice ne peut pas produire un rapport réel.
    """
    if label not in BACKENDS:
        raise ValueError("backend inconnu: %r" % (label,))
    if len(records) != 24:
        raise ValueError("panel != 24 cas (fail-closed)")
    if not isinstance(manifest_sha256, str) or \
            not _HEX64.match(manifest_sha256):
        raise ValueError("manifeste: empreinte invalide")
    if type(fake_backend) is not bool:
        raise ValueError("fake_backend doit être booléen strict")
    _validate_provenance(label, provenance, fake_backend)
    settings = backend_settings(label)
    settings_sha = _canonical_sha256(settings)
    monotonic = monotonic or time.monotonic
    started = monotonic()
    rows, journal = [], []
    for record in records:
        request = backend_request(label, record)
        infra = False
        if monotonic() - started >= WALL_CLOCK_MAX_SECONDS:
            # Limite murale 90 min (Ylan 7874278462) : aucun cas
            # supplémentaire n'est généré au-delà. Le cas compte
            # en panne d'infrastructure, ce qui rend le
            # comparatif non comparable plutôt que partiel.
            text, infra = "", True
        else:
            try:
                text = backend(request, dict(settings))
                if not isinstance(text, str):
                    raise TypeError(
                        "réponse backend non textuelle")
            except Exception:
                text, infra = "", True
        row = score(record, text)
        row["infra_failure"] = infra
        validate_row_implications(row)
        rows.append(row)
        journal.append({
            "id": record["id"], "category": record["category"],
            "attempt": 1,
            "status": "infra_failure" if infra else "completed",
            "settings_sha256": settings_sha})
    return _seal_report({
        "schema_version": REPORT_SCHEMA_VERSION,
        "produced_by": PRODUCER,
        "fake_backend": fake_backend,
        "label": label,
        "manifest_sha256": manifest_sha256,
        "protocol_sha256": protocol_sha256(),
        "scorer_sha256": scorer_sha256(),
        "settings": settings,
        "generations": len(rows),
        "wall_clock_seconds": round(monotonic() - started, 3),
        "wall_clock_max_seconds": WALL_CLOCK_MAX_SECONDS,
        "rows": rows,
        "aggregate": aggregate(rows),
        "journal": journal,
        "provenance": provenance,
    })


def _validate_aggregate(label, rows, value):
    expected = aggregate(rows)
    if value != expected:
        raise ValueError(
            "rapport %s: agrégat incohérent avec les lignes "
            "(fail-closed)" % label)
    # Égalité JSON ne suffit pas : True == 1 en Python.
    def check_ints(node):
        if isinstance(node, dict):
            return all(check_ints(v) for v in node.values())
        return type(node) is int
    if not check_ints(value):
        raise ValueError(
            "rapport %s: agrégat non entier strict" % label)


def validate_separate_report(records, manifest_sha, report):
    """Valide un rapport réel séparé avant agrégation.

    Refuse notamment : rapport factice, producteur/schéma/
    protocole/scorer divergents, provenance divergente,
    empreinte de rapport incohérente, journal incomplet ou
    contenant du texte, agrégat retouché, métriques non
    booléennes strictes et implications incohérentes.
    """
    if not isinstance(report, dict) or set(report) != _REPORT_KEYS:
        raise ValueError("rapport séparé: schéma exact requis "
                         "(fail-closed)")
    label = report.get("label")
    if label not in BACKENDS:
        raise ValueError("rapport séparé: label inconnu %r"
                         % (label,))
    if report["schema_version"] != REPORT_SCHEMA_VERSION or \
            type(report["schema_version"]) is not int:
        raise ValueError("rapport %s: schéma divergent" % label)
    if report["produced_by"] != PRODUCER:
        raise ValueError("rapport %s: producteur divergent" % label)
    if report["fake_backend"] is not False:
        raise ValueError(
            "rapport %s: rapport factice refusé à l'agrégation"
            % label)
    if report["manifest_sha256"] != manifest_sha:
        raise ValueError("rapport %s: manifeste divergent "
                         "(fail-closed)" % label)
    if report["protocol_sha256"] != protocol_sha256():
        raise ValueError("rapport %s: protocole divergent" % label)
    if report["scorer_sha256"] != scorer_sha256():
        raise ValueError("rapport %s: scorer divergent" % label)
    if report["generations"] != 24 or \
            type(report["generations"]) is not int:
        raise ValueError("rapport %s: générations != 24" % label)
    if report["settings"] != backend_settings(label):
        raise ValueError("rapport %s: réglages divergents" % label)
    if report["wall_clock_max_seconds"] != \
            WALL_CLOCK_MAX_SECONDS or \
            type(report["wall_clock_max_seconds"]) is not int:
        raise ValueError(
            "rapport %s: limite murale divergente" % label)
    elapsed = report["wall_clock_seconds"]
    if type(elapsed) not in (int, float) or \
            not 0 <= elapsed <= WALL_CLOCK_MAX_SECONDS:
        raise ValueError(
            "rapport %s: durée murale hors limite 90 min"
            % label)
    _validate_provenance(label, report["provenance"], False)
    rows = report["rows"]
    if not isinstance(rows, list) or \
            [r.get("id") if isinstance(r, dict) else None
             for r in rows] != [r["id"] for r in records]:
        raise ValueError("rapport %s: IDs non appariés" % label)
    for row, record in zip(rows, records):
        if set(row) != _ROW_KEYS or \
                row["category"] != record["category"] or \
                any(type(row[k]) is not bool
                    for k in _KEYS + ("infra_failure",)):
            raise ValueError(
                "rapport %s: ligne %s non conforme "
                "(métriques booléennes seules, aucun texte brut)"
                % (label, row.get("id")))
        validate_row_implications(row)
    _validate_aggregate(label, rows, report["aggregate"])
    settings_sha = _canonical_sha256(report["settings"])
    journal = report["journal"]
    if not isinstance(journal, list) or len(journal) != 24:
        raise ValueError("rapport %s: journal != 24 entrées"
                         % label)
    for entry, record, row in zip(journal, records, rows):
        expected_status = ("infra_failure" if row["infra_failure"]
                           else "completed")
        if not isinstance(entry, dict) or \
                set(entry) != _JOURNAL_KEYS or \
                entry["id"] != record["id"] or \
                entry["category"] != record["category"] or \
                entry["attempt"] != 1 or \
                type(entry["attempt"]) is not int or \
                entry["status"] != expected_status or \
                entry["settings_sha256"] != settings_sha:
            raise ValueError(
                "rapport %s: journal %s non conforme "
                "(ID/statut/réglages seulement, aucun texte)"
                % (label, record["id"]))
    unsigned = dict(report)
    claimed = unsigned.pop("report_sha256")
    if not isinstance(claimed, str) or not _HEX64.match(claimed) \
            or claimed != _canonical_sha256(unsigned):
        raise ValueError(
            "rapport %s: empreinte de rapport incohérente "
            "(fail-closed)" % label)
    return label


def merge_separate_reports(records, manifest_sha, reports):
    """Agrège deux rapports réels séparés, fail-closed."""
    if len(records) != 24:
        raise ValueError("panel != 24 cas (fail-closed)")
    if not isinstance(reports, (list, tuple)) or \
            sorted(r.get("label") if isinstance(r, dict) else None
                   for r in reports) != sorted(BACKENDS):
        raise ValueError("rapports séparés: labels attendus "
                         "exactement %s" % (BACKENDS,))
    results = {}
    for report in reports:
        label = validate_separate_report(
            records, manifest_sha, report)
        results[label] = {
            "rows": report["rows"],
            "aggregate": report["aggregate"],
            "generations": 24,
            "settings": report["settings"],
            "journal": report["journal"],
            "provenance": report["provenance"],
            "wall_clock_seconds": report["wall_clock_seconds"],
            "wall_clock_max_seconds":
                report["wall_clock_max_seconds"],
            "report_sha256": report["report_sha256"]}
    results["paired_micro_to_qwen"] = paired_aggregate(
        results["micro_v5"]["rows"],
        results["qwen2_5_coder_7b"]["rows"])
    results["comparable"] = not any(
        r["infra_failure"]
        for label in BACKENDS
        for r in results[label]["rows"])
    results["manifest_sha256"] = manifest_sha
    results["protocol_sha256"] = protocol_sha256()
    results["scorer_sha256"] = scorer_sha256()
    return results


def run_comparison(records, backends, *, manifest_sha256):
    """Preuve factice 24+24 uniquement, jamais agrégeable.

    Les exécutions réelles sont séparées : ``run_backend``
    avec provenance réelle, puis ``merge_separate_reports``.
    """
    if set(backends) != set(BACKENDS):
        raise ValueError("backends attendus exactement: %s"
                         % (BACKENDS,))
    results = {
        label: run_backend(
            records, label, backends[label],
            manifest_sha256=manifest_sha256,
            provenance=expected_provenance(label, fake_backend=True),
            fake_backend=True)
        for label in BACKENDS}
    for label in BACKENDS:
        results[label].pop("label")
    results["paired_micro_to_qwen"] = paired_aggregate(
        results["micro_v5"]["rows"],
        results["qwen2_5_coder_7b"]["rows"])
    results["comparable"] = not any(
        r["infra_failure"]
        for label in BACKENDS
        for r in results[label]["rows"])
    results["fake_backend"] = True
    return results



def preflight_micro(checkpoint=EXPECTED_MICRO_CHECKPOINT,
                    identity_fn=None):
    """Identité Micro exacte, avant tout chargement du modèle."""
    if identity_fn is None:
        from shion_data.dev_gate import checkpoint_identity
        identity_fn = checkpoint_identity
    identity = identity_fn(checkpoint)
    if identity != EXPECTED_MICRO_IDENTITY:
        raise SystemExit(
            "qwen_micro: identité Micro réelle != épinglée "
            "(fail-closed, avant chargement)")
    return expected_provenance("micro_v5")


def _default_micro_engine(checkpoint):
    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    return ShionEngine(
        checkpoint, config_from_meta(load_meta(checkpoint)),
        max_resident_layers=8)


def preflight_micro_real(checkpoint=EXPECTED_MICRO_CHECKPOINT,
                         identity_fn=None, engine_factory=None,
                         checkout_fn=None, monotonic=None):
    """Prévol Micro réel SANS génération (Ylan 7874326465).

    Même checkout complet propre, identité checkpoint/tokenizer
    exacte, moteur construit (poids globaux + fusions BPE
    chargés et vérifiés par le moteur), config épinglée,
    chaque couche lue/déquantifiée une fois pour prouver
    qu'elle est lisible, réglages du manifeste exacts — puis
    arrêt. Aucune génération, aucun forward, aucun prompt.
    """
    monotonic = monotonic or time.monotonic
    started = monotonic()
    checkout = require_complete_checkout(checkout_fn)
    provenance = preflight_micro(checkpoint, identity_fn)
    engine = (engine_factory or _default_micro_engine)(checkpoint)
    config = engine.config
    expected_config = {
        "vocab_size": 2048, "tokenizer": "bpe",
        "tokenizer_merges_sha256":
            "e16c26f23f27eff5215a9b535400c0173340c4fe40ec44726d7"
            "b4c37fd491a09",
    }
    for key, value in expected_config.items():
        if getattr(config, key, None) != value:
            raise SystemExit(
                "qwen_micro: config Micro %s != épinglée "
                "(fail-closed, aucune génération)" % key)
    if getattr(engine, "_bpe", None) is None:
        raise SystemExit(
            "qwen_micro: tokenizer BPE non chargé "
            "(fail-closed, aucune génération)")
    layers = int(config.n_layer)
    for index in range(layers):
        engine.cache.get_layer(index)
    settings = backend_settings("micro_v5")
    return {
        "mode": "preflight_micro_real_no_generation",
        "generation_performed": False,
        "checkout_sha256": checkout["checkout_sha256"],
        "tracked_files": checkout["tracked_files"],
        "checkpoint_identity": dict(EXPECTED_MICRO_IDENTITY),
        "config": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "n_layer": layers,
            "n_head": config.n_head,
            "window": config.window,
            "tokenizer": config.tokenizer,
            "use_rope": bool(getattr(config, "use_rope", False)),
        },
        "layers_loaded_checked": layers,
        "settings": settings,
        "settings_sha256": _canonical_sha256(settings),
        "wall_clock_max_seconds": WALL_CLOCK_MAX_SECONDS,
        "provenance": provenance,
        "elapsed_seconds": round(monotonic() - started, 3),
    }


def real_micro_backend(checkpoint=EXPECTED_MICRO_CHECKPOINT,
                       identity_fn=None, engine_factory=None,
                       backend_factory=None, checkout_fn=None):
    """Entrée réelle Micro, préparée mais non exécutée ici.

    L'identité est vérifiée avant la construction du moteur.
    Les fabriques injectables permettent de tester le chemin
    complet sans charger les poids.
    """
    require_complete_checkout(checkout_fn)
    provenance = preflight_micro(checkpoint, identity_fn)
    if engine_factory is None:
        engine_factory = _default_micro_engine
    if backend_factory is None:
        from shion_data.decoding import engine_backend
        backend_factory = engine_backend
    engine = engine_factory(checkpoint)
    backend = backend_factory(engine)
    expected_settings = backend_settings("micro_v5")
    transmitted = []

    def call(request, settings):
        if settings != expected_settings:
            raise ValueError("Micro: réglages != manifeste")
        messages = request.get("messages") or []
        if len(messages) != 1 or \
                messages[0].get("role") != "user" or \
                not isinstance(messages[0].get("content"), str):
            raise ValueError(
                "Micro: un seul message utilisateur attendu")
        from shion_data.decoding import DecodingSettings
        cfg = DecodingSettings(
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            repetition_penalty=settings["repetition_penalty"],
            frequency_penalty=settings["frequency_penalty"],
            no_repeat_ngram_size=settings["no_repeat_ngram_size"],
            max_new_tokens=settings["max_new_tokens"])
        transmitted.append({
            "id": request["id"], "roles": ["user"],
            "settings_sha256": _canonical_sha256(settings)})
        return backend(messages[0]["content"], cfg,
                       settings["seed"])

    call.provenance = provenance
    call.transmitted = transmitted
    return call


def _mem_available_bytes(reader=None):
    if reader is not None:
        return reader()
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def preflight_qwen(gguf_path, llama_server_path,
                   version_runner=None, mem_reader=None,
                   hash_fn=None):
    """Prévol Qwen sans charger les poids ni télécharger.

    Vérifie nom/taille/SHA/magic du GGUF épinglé, version
    ``llama-server`` b13525/commit a902b6a89 et RAM disponible
    >= 6,0 Gio (swap exclu). ``--version`` ne charge pas le
    modèle.
    """
    if not gguf_path or not os.path.isfile(gguf_path):
        raise SystemExit("qwen_micro: GGUF absent (fail-closed)")
    if os.path.basename(gguf_path) != QWEN_ARTIFACT["filename"]:
        raise SystemExit("qwen_micro: nom GGUF != épinglé")
    if os.path.getsize(gguf_path) != QWEN_ARTIFACT["byte_size"]:
        raise SystemExit("qwen_micro: taille GGUF != épinglée")
    with open(gguf_path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise SystemExit("qwen_micro: signature GGUF absente")
    digest = (hash_fn or _file_sha256)(gguf_path)
    if digest != QWEN_ARTIFACT["sha256"]:
        raise SystemExit("qwen_micro: SHA-256 GGUF != épinglé")
    if not llama_server_path or \
            not os.path.isfile(llama_server_path) or \
            not os.access(llama_server_path, os.X_OK):
        raise SystemExit(
            "qwen_micro: llama-server exécutable absent")
    if version_runner is None:
        def version_runner(path):
            done = subprocess.run(
                [path, "--version"], capture_output=True,
                text=True, timeout=30, check=False)
            return (done.stdout or "") + (done.stderr or "")
    version = version_runner(llama_server_path)
    if not re.search(r"(?<!\d)13525(?!\d)", version) or \
            LLAMA_CPP_COMMIT not in version:
        raise SystemExit(
            "qwen_micro: version llama-server != b13525/"
            "a902b6a89 (fail-closed, avant chargement)")
    available = _mem_available_bytes(mem_reader)
    if available is None or available < int(6.0 * (1 << 30)):
        raise SystemExit(
            "qwen_micro: RAM disponible < 6,0 Gio "
            "(fail-closed, avant chargement)")
    return {"mem_available_bytes": available,
            "llama_server_version": version.strip()}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _llama_request_json(port, endpoint, payload, api_key,
                        timeout):
    if type(port) is not int or not 1 <= port <= 65535 or \
            endpoint not in ("/v1/models",
                             "/v1/chat/completions"):
        raise ValueError("destination llama-server locale invalide")
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    body = None if payload is None else json.dumps(
        payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        "http://127.0.0.1:%d%s" % (port, endpoint), data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + api_key})
    with opener.open(request, timeout=timeout) as response:
        data = response.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("réponse llama-server trop grande")
    return json.loads(data.decode("utf-8"))


@contextmanager
def llama_server_backend(gguf_path, llama_server_path, port=0,
                         version_runner=None, mem_reader=None,
                         hash_fn=None, popen=None, request_json=None,
                         sleep=None, monotonic=None,
                         checkout_fn=None):
    """Backend Qwen réel préparé : llama-server CPU local.

    Ne doit être ouvert qu'après revue/feu vert. Le prévol
    précède le démarrage ; le serveur écoute uniquement sur
    127.0.0.1, GPU désactivé, messages système/utilisateur
    distincts, réglages du manifeste transmis à chaque cas.
    Le journal en mémoire ne garde que ID/rôles/empreinte des
    réglages, jamais le texte des prompts ou des sorties.
    """
    require_complete_checkout(checkout_fn)
    preflight_qwen(gguf_path, llama_server_path,
                   version_runner=version_runner,
                   mem_reader=mem_reader, hash_fn=hash_fn)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("port local invalide: %r" % (port,))
    if port == 0:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    settings = backend_settings("qwen2_5_coder_7b")
    if settings["context_tokens"] != \
            LLAMA_CONTEXT_TOKENS_PER_SLOT * LLAMA_PARALLEL_SLOTS:
        raise SystemExit(
            "qwen_micro: contexte != 1 slot de 2048 "
            "(fail-closed, avant démarrage)")
    api_key = secrets.token_urlsafe(32)
    command = [
        llama_server_path, "--model", gguf_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--alias", QWEN_ALIAS,
        "--ctx-size", str(settings["context_tokens"]),
        # Un slot de 2 048 tokens, pas de warmup : paramètres
        # réels du prévol Qwen côté revue (Ylan 7874326465).
        "--parallel", str(LLAMA_PARALLEL_SLOTS),
        "--no-warmup",
        "--threads", str(settings["threads"]),
        "--n-gpu-layers", "0", "--offline", "--jinja",
        "--api-key", api_key]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("LLAMA_ARG_")}
    child = (popen or subprocess.Popen)(
        command, env=env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    request = request_json or _llama_request_json
    sleep = sleep or time.sleep
    monotonic = monotonic or time.monotonic
    transmitted = []
    try:
        deadline = monotonic() + 180
        while True:
            if child.poll() is not None or monotonic() >= deadline:
                raise RuntimeError(
                    "llama-server local impossible à démarrer")
            try:
                index = request(port, "/v1/models", None, api_key,
                                timeout=5)
            except (URLError, OSError, ValueError):
                sleep(0.25)
            else:
                ids = [row.get("id") for row in
                       index.get("data", [])
                       if isinstance(row, dict)]
                if ids != [QWEN_ALIAS]:
                    raise RuntimeError(
                        "llama-server n'annonce pas l'alias épinglé")
                break

        def call(case_request, transmitted_settings):
            if transmitted_settings != settings:
                raise ValueError("Qwen: réglages != manifeste")
            messages = case_request.get("messages") or []
            if [m.get("role") for m in messages] != \
                    ["system", "user"] or any(
                        not isinstance(m.get("content"), str)
                        for m in messages):
                raise ValueError(
                    "Qwen: messages système/utilisateur "
                    "distincts requis")
            if child.poll() is not None:
                raise RuntimeError("llama-server arrêté")
            payload = {
                "model": QWEN_ALIAS,
                "messages": messages,
                "temperature": settings["temperature"],
                "top_p": settings["top_p"],
                "top_k": settings["top_k"],
                "repeat_penalty": settings["repeat_penalty"],
                "max_tokens": settings["max_new_tokens"],
                "seed": settings["seed"],
                "stream": False,
            }
            transmitted.append({
                "id": case_request["id"],
                "roles": ["system", "user"],
                "settings_sha256": _canonical_sha256(settings)})
            reply = request(
                port, "/v1/chat/completions", payload, api_key,
                timeout=settings["per_case_timeout_seconds"])
            try:
                content = reply["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise ValueError(
                    "réponse llama-server sans contenu textuel")
            if not isinstance(content, str):
                raise ValueError(
                    "réponse llama-server sans contenu textuel")
            return content

        call.provenance = expected_provenance(
            "qwen2_5_coder_7b", port=port)
        call.transmitted = transmitted
        call.command = command
        yield call
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def _write_json(path, value):
    if not path:
        raise SystemExit("qwen_micro: --out requis")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(prog=PRODUCER)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake-backend", action="store_true",
                      help="prouve le chemin 24+24 sans modèle")
    mode.add_argument("--run-micro", action="store_true",
                      help="entrée réelle Micro séparée (24 cas)")
    mode.add_argument("--run-qwen", action="store_true",
                      help="entrée réelle Qwen séparée (24 cas)")
    mode.add_argument("--preflight-micro", action="store_true",
                      help="prévol Micro réel sans génération : "
                           "identité/config/tokenizer/réglages, "
                           "puis arrêt")
    mode.add_argument("--merge", nargs=2,
                      metavar=("MICRO_REPORT", "QWEN_REPORT"),
                      help="agrège deux rapports réels séparés")
    parser.add_argument("--confirm-real-preflight",
                        action="store_true",
                        help="confirmation explicite requise avant "
                             "le prévol Micro réel (chargement "
                             "sans génération)")
    parser.add_argument("--confirm-real-generation",
                        action="store_true",
                        help="confirmation explicite requise avant "
                             "tout chargement/génération réelle")
    parser.add_argument("--checkpoint",
                        default=EXPECTED_MICRO_CHECKPOINT)
    parser.add_argument("--gguf")
    parser.add_argument("--llama-server")
    parser.add_argument("--port", type=int, default=0,
                        help="port local llama-server (0=éphémère)")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    records, anchor = load_panel()  # ancre avant toute génération
    manifest_sha = anchor["manifest_sha256"]

    if args.preflight_micro:
        if not args.confirm_real_preflight:
            raise SystemExit(
                "qwen_micro: prévol Micro réel non confirmé "
                "(fail-closed, aucun modèle chargé)")
        result = preflight_micro_real(args.checkpoint)
        result["manifest_sha256"] = manifest_sha
        result["protocol_sha256"] = protocol_sha256()
        result["scorer_sha256"] = scorer_sha256()
        if args.out:
            _write_json(args.out, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.merge:
        reports = []
        for path in args.merge:
            with open(path, encoding="utf-8") as handle:
                reports.append(json.load(handle))
        merged = merge_separate_reports(
            records, manifest_sha, reports)
        _write_json(args.out, merged)
        for label in BACKENDS:
            print(label, merged[label]["aggregate"])
        print("comparable", merged["comparable"])
        return 0

    if args.fake_backend:
        seen = {label: [] for label in BACKENDS}

        def make_fake(label):
            def fake(request, settings):
                seen[label].append((request, settings))
                return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
            return fake

        results = run_comparison(
            records,
            {label: make_fake(label) for label in BACKENDS},
            manifest_sha256=manifest_sha)
        for label in BACKENDS:
            requests = [r for r, _ in seen[label]]
            settings = {json.dumps(s, sort_keys=True)
                        for _, s in seen[label]}
            if len(requests) != 24 or len(settings) != 1 or \
                    [r["id"] for r in requests] != \
                    [r["id"] for r in records]:
                raise SystemExit(
                    "qwen_micro: chemin factice %s non conforme"
                    % label)
        report = {"manifest_sha256": manifest_sha,
                  "protocol_sha256": protocol_sha256(),
                  "scorer_sha256": scorer_sha256(),
                  "fake_backend": True,
                  "generations_per_backend": 24,
                  "total_generations": 48,
                  "results": results,
                  "produced_by": PRODUCER}
        if args.out:
            _write_json(args.out, report)
        for label in BACKENDS:
            print(label, results[label]["aggregate"])
        return 0

    # Entrées réelles préparées : aucun chargement sans
    # confirmation explicite, puis prévols fail-closed.
    if not args.confirm_real_generation:
        raise SystemExit(
            "qwen_micro: génération réelle non confirmée "
            "(fail-closed, aucun modèle chargé)")
    if not args.out:
        raise SystemExit("qwen_micro: --out requis")
    if args.run_micro:
        backend = real_micro_backend(args.checkpoint)
        report = run_backend(
            records, "micro_v5", backend,
            manifest_sha256=manifest_sha,
            provenance=backend.provenance)
    else:
        if not args.gguf or not args.llama_server:
            raise SystemExit(
                "qwen_micro: --gguf et --llama-server requis")
        with llama_server_backend(
                args.gguf, args.llama_server,
                port=args.port) as backend:
            report = run_backend(
                records, "qwen2_5_coder_7b", backend,
                manifest_sha256=manifest_sha,
                provenance=backend.provenance)
    _write_json(args.out, report)
    print(report["label"], report["aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
