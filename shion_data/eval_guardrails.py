"""Garde-fous éval portés de la PR #11 (revue Ylan PR #12, 6422425005).

Deux régressions reproduites par Ylan sur le lot v7, fermées ici pour
tous les points d'entrée v7 (lanceur, rescorage, ablations) :

1. Entraînement sans filtre quand le fichier d'éval manque : le
   filtre de disjonction est TOUJOURS épinglé. Si le fichier public
   ``tasks_public.jsonl`` existe, il doit être exactement le jeu figé
   (SHA-256 + 200 tâches) ; sinon les empreintes publiques commitées
   (``data/eval_digests.json``, hashes seuls, aucune réponse en clair)
   font foi. ``--skip-eval`` ne désactive que la notation, jamais le
   filtre. Toute source absente ou non conforme est refusée
   (fail-closed), jamais un filtre partiel ou vide silencieux.

2. Mauvais banc importé mais étiqueté corrigé : l'identité du harnais
   est liée aux modules ``eval_v7.*`` réellement chargés
   (``sys.modules`` -> ``__file__`` + SHA-256 des octets), jamais au
   dossier annoncé. ``assert_harness_matches_declared`` est à appeler
   juste après l'import, avant tout scoring : si les modules chargés
   ne proviennent pas tous du checkout demandé (cache, autre entrée
   ``sys.path``), refus de produire un rapport comparable.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Optional, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PINNED_EVAL_TASKS_SHA256 = (
    "48a9284b9885bd7cf21f6f5c4611f277b2feab8b77f4d04b33ee4c46b0e3140d")
PINNED_EVAL_TASKS_COUNT = 200
# Sidecar canonique commité (revue Ylan PR #12, 6422458067) : les
# octets exacts de data/eval_digests.json et le compte exact de
# traces distinctes. Un sidecar gardant les 200 consignes mais
# amputé de ses traces (1/178) passait avant : refusé désormais.
PINNED_EVAL_DIGESTS_SHA256 = (
    "7fae1b8894c91f3e7ee535f6aa203f7ef4b459b905698a3475958533756e9103")
PINNED_EVAL_OUTPUT_COUNT = 178
DEFAULT_EVAL_DIGESTS = os.path.join(HERE, "data", "eval_digests.json")
EXPECTED_HARNESS_MODULES = ("eval_v7.harness", "eval_v7.constrained",
                            "eval_v7.generator")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_eval_filter_source(eval_tasks: Optional[str],
                               digests_path: str = DEFAULT_EVAL_DIGESTS
                               ) -> str:
    """Source d'empreintes du filtre, toujours épinglée (PR #11)."""
    if eval_tasks and os.path.isfile(eval_tasks):
        return eval_tasks
    return digests_path


def load_pinned_eval_filter(source: str) -> Tuple[Set[str], Set[str], int]:
    """Charge et valide le filtre épinglé, fail-closed.

    Accepte le fichier public figé (JSONL, SHA + 200 tâches vérifiés)
    ou les empreintes commitées (JSON ``shion-eval-digests-v1`` dont
    ``source_file_sha256`` doit être le SHA épinglé, 200 empreintes de
    consigne, traces non vides). Tout le reste est refusé.
    """
    if not source or not os.path.isfile(source):
        raise ValueError(
            "source d'empreintes d'éval introuvable : %s (filtre de "
            "disjonction impossible, refus d'entraîner sans filtre)"
            % source)
    if source.endswith(".jsonl"):
        digest = _sha256_file(source)
        if digest != PINNED_EVAL_TASKS_SHA256:
            raise ValueError(
                "fichier d'éval non épinglé : SHA %s != %s (%s)"
                % (digest, PINNED_EVAL_TASKS_SHA256, source))
        prompt_hashes, output_hashes, count = set(), set(), 0
        with open(source, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                count += 1
                if record.get("prompt_sha256"):
                    prompt_hashes.add(record["prompt_sha256"])
                if record.get("expected_output_sha256"):
                    output_hashes.add(record["expected_output_sha256"])
    else:
        if _sha256_file(source) != PINNED_EVAL_DIGESTS_SHA256:
            raise ValueError(
                "sidecar d'empreintes non canonique : SHA des octets "
                "!= %s (%s) ; repli refusé, jamais un filtre amputé"
                % (PINNED_EVAL_DIGESTS_SHA256, source))
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("format") != "shion-eval-digests-v1" or \
                data.get("source_file_sha256") != \
                PINNED_EVAL_TASKS_SHA256 or \
                data.get("eval_task_count") != PINNED_EVAL_TASKS_COUNT:
            raise ValueError(
                "empreintes d'éval non épinglées : %s (format/source/"
                "compte non conformes au jeu figé)" % source)
        prompt_hashes = set(data.get("prompt_sha256") or [])
        output_hashes = set(data.get("expected_output_sha256") or [])
        count = data["eval_task_count"]
    if count != PINNED_EVAL_TASKS_COUNT or \
            len(prompt_hashes) != PINNED_EVAL_TASKS_COUNT or \
            len(output_hashes) != PINNED_EVAL_OUTPUT_COUNT:
        raise ValueError(
            "filtre éval refusé : %d tâches / %d empreintes de "
            "consigne / %d de trace, attendu le jeu figé de %d tâches "
            "avec %d traces distinctes" % (
                count, len(prompt_hashes), len(output_hashes),
                PINNED_EVAL_TASKS_COUNT, PINNED_EVAL_OUTPUT_COUNT))
    return prompt_hashes, output_hashes, count


def harness_identity(harness_dir: str,
                     bench_commit: Optional[str] = None) -> dict:
    """Provenance du harnais RÉELLEMENT importé (PR #11).

    Liée aux modules présents dans ``sys.modules`` : chemin réel du
    fichier chargé et SHA-256 de ses octets. Ne scanne jamais
    ``harness_dir`` à la place ; si aucun module n'est chargé, aucune
    empreinte n'est inventée.
    """
    import subprocess
    declared = os.path.realpath(harness_dir)
    loaded = []
    for name in EXPECTED_HARNESS_MODULES:
        module = sys.modules.get(name)
        path = getattr(module, "__file__", None) if module else None
        if not path:
            continue
        real = os.path.realpath(path)
        entry = {"name": name, "file": real, "sha256": None,
                 "in_declared_harness_dir": real.startswith(
                     declared + os.sep)}
        try:
            entry["sha256"] = _sha256_file(real)
        except OSError:
            pass
        loaded.append(entry)
    digest = None
    if loaded and all(e["sha256"] for e in loaded):
        agg = hashlib.sha256()
        for entry in sorted(loaded, key=lambda e: e["name"]):
            agg.update(entry["name"].encode("utf-8"))
            agg.update(bytes.fromhex(entry["sha256"]))
        digest = agg.hexdigest()
    git_head = None
    harness_entry = next((e for e in loaded
                          if e["name"] == "eval_v7.harness"), None)
    if harness_entry:
        try:
            proc = subprocess.run(
                ["git", "-C", os.path.dirname(harness_entry["file"]),
                 "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10)
            if proc.returncode == 0:
                git_head = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "bench_commit_claimed": bench_commit,
        "harness_dir": harness_dir,
        "harness_git_head": git_head,
        "harness_files_sha256": digest,
        "loaded_modules": loaded,
        "missing_modules": [name for name in EXPECTED_HARNESS_MODULES
                            if name not in
                            {e["name"] for e in loaded}],
        "loaded_matches_declared_dir": bool(loaded) and all(
            e["in_declared_harness_dir"] for e in loaded)
        and len(loaded) == len(EXPECTED_HARNESS_MODULES),
    }


def assert_harness_matches_declared(harness_dir: str,
                                    bench_commit: Optional[str] = None
                                    ) -> dict:
    """Contrôle fail-closed juste après l'import du harnais (PR #11).

    Avant tout scoring : si les modules ``eval_v7.*`` réellement
    chargés ne proviennent pas tous du checkout demandé, refuse de
    produire un rapport comparable plutôt que d'étiqueter le checkout
    annoncé. Retourne l'identité vérifiée, à réutiliser telle quelle
    dans le rapport.
    """
    identity = harness_identity(harness_dir, bench_commit)
    if identity["loaded_matches_declared_dir"]:
        return identity
    real = ", ".join(
        "%s=%s" % (e["name"], e["file"])
        for e in identity["loaded_modules"]) or "(aucun module chargé)"
    raise RuntimeError(
        "harnais importé != checkout demandé : refus de produire un "
        "rapport comparable. Checkout demandé : %s ; modules "
        "réellement chargés : %s ; modules manquants : %s"
        % (os.path.realpath(harness_dir), real,
           ", ".join(identity["missing_modules"]) or "(aucun)"))
