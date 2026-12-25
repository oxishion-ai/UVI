"""Contrôle CI : régénère le jeu synthétique et vérifie son empreinte.

Le JSONL de 4 000 exemples n'est pas commité (8,3 Mo, régénérable byte
pour byte). Sans ce contrôle, le test manifeste/JSONL est ignoré dans un
checkout propre. Ce script régénère le jeu avec la graine publiée et les
empreintes publiques du jeu d'évaluation PR #3 commitées dans
``data/eval_digests.json`` (consignes + traces attendues, aucune réponse
en clair), puis exige : nombre d'exemples et SHA-256 du fichier égaux au
manifeste publié, 0 recouvrement d'empreintes avec l'évaluation.

Limite assumée (revue Ylan PR #5) : le filtrage par empreintes exactes
ne prouve pas une séparation des familles de générateurs — des
programmes structurellement identiques après neutralisation des noms et
littéraux peuvent exister des deux côtés. Toute confirmation de
généralisation doit réserver des familles de générateurs entières.

Usage : python -m shion_data.check_regeneration
Code de sortie non nul si écart.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from shion_data import synthetic

HERE = Path(__file__).resolve().parent


def main() -> int:
    with open(HERE / "data" / "train_v7_manifest.json",
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(HERE / "data" / "eval_digests.json",
              encoding="utf-8") as handle:
        digests = json.load(handle)
    prompt_hashes = set(digests["prompt_sha256"])
    output_hashes = set(digests["expected_output_sha256"])

    records, stats = synthetic.generate_dataset(
        seed=manifest["seed"],
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    with tempfile.TemporaryDirectory() as tmp:
        file_sha256 = synthetic.write_jsonl(
            records, Path(tmp) / "train_v7.jsonl")

    prompt_overlap = sum(1 for r in records
                         if r["prompt_sha256"] in prompt_hashes)
    output_overlap = sum(1 for r in records
                         if r["expected_output_sha256"] in output_hashes)
    problems = []
    if len(records) != manifest["example_count"]:
        problems.append("exemples %d != manifeste %d"
                        % (len(records), manifest["example_count"]))
    if file_sha256 != manifest["file_sha256"]:
        problems.append("SHA-256 régénéré %s != publié %s"
                        % (file_sha256, manifest["file_sha256"]))
    if prompt_overlap or output_overlap:
        problems.append("recouvrement éval consignes=%d traces=%d"
                        % (prompt_overlap, output_overlap))
    if stats["rejected_verification"]:
        problems.append("rejets vérification %d"
                        % stats["rejected_verification"])
    if problems:
        print("ÉCHEC régénération synthétique : " + " ; ".join(problems),
              file=sys.stderr)
        return 1
    # Installe le JSONL régénéré (fichier ignoré par git) pour que le
    # test manifeste/JSONL de la suite tourne au lieu d'être ignoré.
    synthetic.write_jsonl(records, HERE / "data" / "train_v7.jsonl")
    print("Régénération synthétique conforme : %d exemples, SHA-256 %s, "
          "0 recouvrement d'empreintes avec l'évaluation (%d tâches)."
          % (len(records), file_sha256, digests["eval_task_count"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
