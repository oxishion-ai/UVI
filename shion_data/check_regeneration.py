"""Contrôle CI : régénère les jeux synthétiques v2 et v3, vérifie leurs
empreintes.

Les JSONL de 16 000 (v2) et 24 000 (v3) exemples ne sont pas commités
(régénérables byte pour byte). Sans ce contrôle, les tests
manifeste/JSONL sont ignorés dans un checkout propre (revue Ylan PR #8
pour v3). Ce script régénère les jeux avec les graines publiées et les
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

from shion_data import synthetic, synthetic_v3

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
    print("Régénération synthétique v2 conforme : %d exemples, SHA-256 %s, "
          "0 recouvrement d'empreintes avec l'évaluation (%d tâches)."
          % (len(records), file_sha256, digests["eval_task_count"]))
    return regenerate_v3(prompt_hashes, output_hashes,
                         digests["eval_task_count"])


def regenerate_v3(prompt_hashes, output_hashes, eval_task_count) -> int:
    """Même contrôle pour le jeu v3 (PR #8) : régénération complète
    contre les empreintes épinglées, empreinte du manifeste exigée,
    JSONL installé pour le test manifeste (pas d'ignoré en CI)."""
    manifest_path = HERE / "data" / "train_v7_v3_manifest.json"
    if not manifest_path.is_file():
        return 0
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    records, stats = synthetic_v3.generate_dataset(
        seed=manifest["seed"],
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    with tempfile.TemporaryDirectory() as tmp:
        file_sha256 = synthetic_v3.write_jsonl(
            records, Path(tmp) / "train_v7_v3.jsonl")
    overlap = synthetic_v3.overlap_counts(
        records, prompt_hashes, output_hashes)
    problems = []
    if len(records) != manifest["example_count"]:
        problems.append("exemples %d != manifeste %d"
                        % (len(records), manifest["example_count"]))
    if file_sha256 != manifest["file_sha256"]:
        problems.append("SHA-256 v3 régénéré %s != publié %s"
                        % (file_sha256, manifest["file_sha256"]))
    if overlap["prompt_overlap"] or overlap["expected_output_overlap"]:
        problems.append("recouvrement éval v3 %s" % overlap)
    if stats["rejected_verification"]:
        problems.append("rejets vérification v3 %d"
                        % stats["rejected_verification"])
    if problems:
        print("ÉCHEC régénération synthétique v3 : "
              + " ; ".join(problems), file=sys.stderr)
        return 1
    synthetic_v3.write_jsonl(records, HERE / "data" / "train_v7_v3.jsonl")
    print("Régénération synthétique v3 conforme : %d exemples, "
          "SHA-256 %s, 0 recouvrement d'empreintes avec l'évaluation "
          "(%d tâches)." % (len(records), file_sha256, eval_task_count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
