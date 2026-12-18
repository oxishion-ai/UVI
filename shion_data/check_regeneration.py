"""Contrôle CI : régénère le jeu synthétique et vérifie son empreinte.

Le JSONL de 16 000 exemples n'est pas commité (~35 Mo, régénérable byte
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

Régénération OBLIGATOIRE avant pytest (revue Ylan PR #7) : sur copie
fraîche, ce script installe le JSONL régénéré (ignoré par git) et le
test manifeste de la suite exige sa présence au lieu d'être ignoré.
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
    # Épinglage du jeu figé PR #3 : refuse des empreintes autres.
    synthetic.assert_pinned_eval_source(
        str(HERE / "data" / "eval_digests.json"))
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
    for key in ("attempts", "duplicates_removed",
                "rejected_eval_overlap_prompt",
                "rejected_eval_overlap_output"):
        if stats[key] != manifest["generation"][key]:
            problems.append("%s régénéré %d != manifeste %d"
                            % (key, stats[key],
                               manifest["generation"][key]))
    eval_info = manifest.get("eval_disjointness") or {}
    if eval_info.get("eval_tasks_sha256") != \
            synthetic.PINNED_EVAL_TASKS_SHA256:
        problems.append("manifeste sans épinglage du jeu figé PR #3 "
                        "(eval_tasks_sha256=%r)"
                        % (eval_info.get("eval_tasks_sha256"),))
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
