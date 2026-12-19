"""Mesure dev du lot diversité v8 (protocole Ylan PR #12).

Jeu de développement distinct (registres réservés, jamais entraîné,
disjoint de l'éval figée par empreintes épinglées) mesuré à décodage
identique à la référence v5 (T=0,2/top_p=0,9/rep=1) et au greedy,
avant toute prochaine mesure figée. Score : trace exacte par
exécution (parse/run/output_match via ``verify_code``) + présence de
la construction de contrôle. Aucune réponse d'éval utilisée.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

# Structure vérifiée sur l'AST (synthetic_v8_diversity.
# structural_compliance), jamais par sous-chaîne : un `! "%%"` ou
# un modulo ne comptent pas comme boucle (Ylan PR #12).


def extract_code(text: str) -> str:
    match = re.search(r"```uvi\n(.*?)```", text, re.S)
    return match.group(1) if match else text


# Fichiers réellement chargés pour l'inférence par ShionEngine
# (shion/memory.py : meta, fusions BPE, embedding quantifié, norme
# finale, poids par couche). Le seul training_state.npz ne prouve
# pas quels poids ont produit les réponses (Ylan 6422957154).
_INFERENCE_CORE = ("meta.json", "bpe_merges.json",
                   "embed.packed.npy", "embed.scales.npy",
                   "embed.meta.json", "final_norm.npy")


def inference_file_hashes(checkpoint_dir: str) -> dict:
    """SHA-256 par chemin relatif des fichiers d'inférence."""
    import glob as _glob
    paths = [os.path.join(checkpoint_dir, name)
             for name in _INFERENCE_CORE]
    paths += sorted(_glob.glob(os.path.join(
        checkpoint_dir, "layer_*", "*.npy")))
    paths += sorted(_glob.glob(os.path.join(
        checkpoint_dir, "layer_*", "*.meta.json")))
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(
            "fichiers d'inférence absents du checkpoint : %s"
            % ", ".join(os.path.basename(p) for p in missing))
    hashes = {}
    for path in paths:
        rel = os.path.relpath(path, checkpoint_dir)
        with open(path, "rb") as handle:
            hashes[rel] = hashlib.sha256(handle.read()).hexdigest()
    return hashes


def inference_files_digest(hashes: dict) -> str:
    return hashlib.sha256("\n".join(
        "%s %s" % (rel, hashes[rel])
        for rel in sorted(hashes)).encode()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v8_dev_measure")
    parser.add_argument("--checkpoint", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro"))
    parser.add_argument("--dev-count", type=int, default=60)
    parser.add_argument("--out", default=os.path.expanduser(
        "~/workspace/runs/track-b-v8-diversity/dev_baseline.json"))
    args = parser.parse_args(argv)

    from shion.config import config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion_data.decoding import DecodingSettings, engine_backend
    from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                            resolve_eval_filter_source)
    from shion_data.synthetic import verify_code
    from shion_data.synthetic_v8_diversity import (
        DEV_SEED, REQUIRED_CONSTRUCTS, ast_constructs,
        generate_dataset, structural_compliance)

    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    dev, stats = generate_dataset(
        args.dev_count, seed=DEV_SEED, dev=True,
        eval_prompt_hashes=ph, eval_output_hashes=oh)
    engine = ShionEngine(args.checkpoint, config_from_meta(
        load_meta(args.checkpoint)), max_resident_layers=8)
    backend = engine_backend(engine)
    settings = {
        "v5_reference_T0.2": DecodingSettings(
            temperature=0.2, top_p=0.9, repetition_penalty=1.0),
        "greedy": DecodingSettings(temperature=0.0),
    }
    state = os.path.join(args.checkpoint, "training_state.npz")
    inference_hashes = inference_file_hashes(args.checkpoint)
    binding = {
        "checkpoint_state_sha256": hashlib.sha256(
            open(state, "rb").read()).hexdigest()
        if os.path.isfile(state) else None,
        "inference_files": inference_hashes,
        "inference_files_digest": inference_files_digest(
            inference_hashes),
        # Compatibilité format PR #12 @47dab27 (meta/BPE).
        "inference_files_sha256": {
            name: inference_hashes[name]
            for name in ("meta.json", "bpe_merges.json")},
        "dev_prompt_hashes_sha256": hashlib.sha256(
            "\n".join(sorted(r["prompt_sha256"]
                              for r in dev)).encode()).hexdigest(),
        "dev_seed": DEV_SEED, "generation_seed": 1234}
    out = {"checkpoint": args.checkpoint, "binding": binding,
           "dev_stats": stats, "dev_n": len(dev), "results": {}}
    for label, cfg in settings.items():
        rows = []
        for record in dev:
            prompt = record["messages"][1]["content"]
            text = backend(prompt, cfg, 1234)
            code = extract_code(text)
            check = verify_code(code, record["expected_output"])
            structural = structural_compliance(
                record["category"], code)
            # Conformité au nom imposé, séparée de la structure :
            # le défaut 0171/0175 (fonction définie+appelée sous
            # un autre nom que le nom imposé) doit être visible.
            reference = extract_code(
                record["messages"][2]["content"])
            imposed_match = re.search(
                r"^DEF\s+([A-Za-z_]\w*)\s*\(", reference, re.M)
            imposed_name = (imposed_match.group(1)
                            if imposed_match else None)
            constructs = ast_constructs(code)
            imposed_ok = None
            if imposed_name is not None:
                imposed_ok = bool(
                    imposed_name in constructs["function_defs"]
                    and imposed_name in constructs["function_calls"])
            # Fidélité VM du dev, séparée de la trace et de la
            # structure : parse + run + VM d'accord + trace exacte.
            vm_faithful = bool(check["parse"] and check["run"]
                               and check["vm_agree"]
                               and check["output_match"])
            rows.append({
                "id": record["id"], "category": record["category"],
                "parse": check["parse"], "run": check["run"],
                "output_match": check["output_match"],
                "vm_agree": check["vm_agree"],
                "vm_faithful_dev": vm_faithful,
                "required_constructs": list(
                    REQUIRED_CONSTRUCTS[record["category"]]),
                "constructs_present": constructs,
                "imposed_function_name": imposed_name,
                "imposed_name_compliance": imposed_ok,
                "structural_compliance": structural,
                "response": text})
            print(label, record["id"], check["parse"], check["run"],
                  check["output_match"], flush=True)
        out["results"][label] = {
            "settings": vars(cfg),
            "parse": sum(r["parse"] for r in rows),
            "run": sum(r["run"] for r in rows),
            "exact_trace": sum(r["output_match"] for r in rows),
            "vm_faithful_dev": sum(
                r["vm_faithful_dev"] for r in rows),
            "structural_compliance": sum(
                1 for r in rows if r["structural_compliance"]),
            "imposed_name_compliance": sum(
                1 for r in rows if r["imposed_name_compliance"]),
            "imposed_name_n": sum(
                1 for r in rows
                if r["imposed_name_compliance"] is not None),
            "n": len(rows), "rows": rows}
        print(label, {k: out["results"][label][k] for k in
                      ("parse", "run", "exact_trace",
                       "vm_faithful_dev", "structural_compliance",
                       "imposed_name_compliance", "imposed_name_n",
                       "n")},
              flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
    print("Dev baseline:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
