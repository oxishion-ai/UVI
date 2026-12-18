"""Tests du pipeline de données Track B (shion_data).

Couvre : génération synthétique vérifiée par exécution, disjonction par
empreintes vis-à-vis du jeu d'évaluation PR #3, validateur du manifeste
de corpus (allowlist licences), et hook tokenizer (échantillonnage +
chargement ByteBPE quand shion/bpe.py est présent, PR #4).
"""
import hashlib
import json
import os

import pytest

from shion_data import synthetic
from shion_data.manifest import classify_license, is_trainable, validate_manifest
from shion_data.tokenizer_hookup import (
    assert_not_historical, build_parser, historical_fingerprints, main as
    tokenizer_main, read_text_source, record_text, stride_sample)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "shion_data", "data")


def test_generate_small_dataset_verified_and_deterministic():
    quotas = {"write_program": 6, "fix_bug": 4, "complete_function": 4,
              "explain_code": 3, "edit_proposal": 4}
    records, stats = synthetic.generate_dataset(seed=123, quotas=quotas)
    assert stats["accepted"] == sum(quotas.values())
    assert stats["rejected_verification"] == 0
    assert len({r["prompt_sha256"] for r in records}) == len(records)
    assert len({r["code_sha256"] for r in records}) == len(records)
    for record in records:
        assert record["grammar"] == "uvi-v7-indent"
        assert [m["role"] for m in record["messages"]] == [
            "system", "user", "assistant"]
        assert record["prompt_sha256"] == synthetic.prompt_digest(
            record["messages"][1]["content"])
        assert record["expected_output_sha256"] == synthetic.output_digest(
            record["expected_output"])
    records2, _ = synthetic.generate_dataset(seed=123, quotas=quotas)
    assert [r["prompt_sha256"] for r in records] == \
        [r["prompt_sha256"] for r in records2]


def test_eval_overlap_candidates_are_rejected():
    quotas = {"write_program": 5}
    records, _ = synthetic.generate_dataset(seed=7, quotas=quotas)
    banned_prompts = {records[0]["prompt_sha256"]}
    banned_outputs = {records[1]["expected_output_sha256"]}
    records2, stats = synthetic.generate_dataset(
        seed=7, quotas=quotas, eval_prompt_hashes=banned_prompts,
        eval_output_hashes=banned_outputs)
    assert stats["rejected_eval_overlap_prompt"] >= 1
    assert stats["rejected_eval_overlap_output"] >= 1
    assert not banned_prompts & {r["prompt_sha256"] for r in records2}
    assert not banned_outputs & {r["expected_output_sha256"] for r in records2}


def test_published_dataset_matches_manifest():
    manifest_path = os.path.join(DATA, "train_v7_manifest.json")
    dataset_path = os.path.join(DATA, "train_v7.jsonl")
    if not (os.path.exists(manifest_path) and os.path.exists(dataset_path)):
        pytest.skip("dataset synthétique non généré dans ce checkout")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    digest = hashlib.sha256()
    count = 0
    with open(dataset_path, "rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                count += 1
    assert count == manifest["example_count"]
    assert digest.hexdigest() == manifest["file_sha256"]
    assert manifest["eval_disjointness"]["prompt_overlap"] == 0
    assert manifest["eval_disjointness"]["expected_output_overlap"] == 0
    assert sum(manifest["by_category"].values()) == count


def _entry(**overrides):
    entry = {
        "id": "x", "title": "X", "source_type": "external_candidate",
        "url": "https://example.org", "license": "MIT",
        "license_status": "allowed", "attribution_required": False,
        "language": "fr", "approx_size": "1 MB", "retrieved": False,
        "notes": "entrée de test",
    }
    entry.update(overrides)
    return entry


def test_manifest_validator_allowlist():
    errors, _ = validate_manifest({"entries": [_entry()]})
    assert errors == []
    # NC / inconnue ne peuvent jamais être marquées entraînables.
    errors, _ = validate_manifest({"entries": [
        _entry(id="a", license="CC-BY-NC-4.0", license_status="allowed")]})
    assert errors
    errors, _ = validate_manifest({"entries": [
        _entry(id="b", license="unknown", license_status="allowed")]})
    assert errors
    # Politique Axel : CC-BY-SA exclue, CC-BY hors liste autorisée.
    for lic in ("CC-BY-SA-4.0", "CC-BY-4.0", "Licence Ouverte 2.0 (Etalab)",
                "PSF License"):
        errors, _ = validate_manifest({"entries": [
            _entry(id="c", license=lic,
                   license_status="allowed_with_attribution",
                   attribution_required=True)]})
        assert errors, lic
        errors, _ = validate_manifest({"entries": [
            _entry(id="c", license=lic, license_status="blocked",
                   usage_status="blocked")]})
        assert errors == [], lic
    # Doublons d'id et sha256 mal formé.
    errors, _ = validate_manifest({"entries": [_entry(), _entry()]})
    assert errors
    errors, _ = validate_manifest({"entries": [_entry(sha256="xyz")]})
    assert errors
    assert classify_license("Apache-2.0") == "allowed"
    assert classify_license("CC-BY-SA-4.0") == "blocked"
    assert classify_license("CC-BY-ND-4.0") == "blocked"
    assert not is_trainable(_entry(retrieved=False))
    assert is_trainable(_entry(retrieved=True))
    # GPLv3 mais déprécié (corpus historique d'Axel) : jamais entraînable.
    assert not is_trainable(_entry(
        retrieved=True, license="GPL-3.0-or-later",
        usage_status="deprecated_do_not_train"))
    # GPLv3 mais déprécié (corpus historique d'Axel) : jamais entraînable.
    assert not is_trainable(_entry(
        retrieved=True, license="GPL-3.0-or-later",
        usage_status="deprecated_do_not_train"))


def test_published_corpus_manifest_valid_and_honest():
    path = os.path.join(ROOT, "shion_data", "corpus_manifest.json")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    errors, _warnings = validate_manifest(data)
    assert errors == []
    in_repo = [e for e in data["entries"] if e["source_type"] == "in_repo"]
    assert in_repo, "le corpus en dépôt doit figurer au manifeste"
    for entry in in_repo:
        # Matériel d'Axel sous GPLv3, mais déprécié : jamais entraînable
        # (motifs UVI dépassés, décision d'Axel du 18 déc. 2026).
        assert entry["license"] == "GPL-3.0-or-later"
        assert entry["usage_status"] == "deprecated_do_not_train"
        assert not is_trainable(entry)
        assert entry["sha256"] and len(entry["sha256"]) == 64


def test_tokenizer_hookup_helpers():
    record = {"messages": [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "réponse"}]}
    text = record_text(record)
    assert "SYS" not in text
    assert "question" in text and "réponse" in text
    sampled, stride = stride_sample(["a" * 100] * 10, 250)
    assert stride >= 4
    assert sum(len(s) for s in sampled) <= 250
    sampled, stride = stride_sample(["abc"], 1000)
    assert sampled == ["abc"] and stride == 1


def test_merges_artifact_is_synthetic_only_and_hashed():
    """L'artefact publié est synthétique seul, empreinte consignée."""
    merges = os.path.join(DATA, "bpe_merges.json")
    digest = hashlib.sha256(open(merges, "rb").read()).hexdigest()
    stats = open(os.path.join(ROOT, "shion_data", "TOKENIZER_STATS.md"),
                 encoding="utf-8").read()
    assert digest in stats
    assert "synthétique UVI v7 uniquement" in stats
    assert "EXCLU ET BLOQUÉ" in stats
    # Empreinte du jeu synthétique d'entrée consignée aussi.
    manifest = json.load(open(os.path.join(DATA, "train_v7_manifest.json"),
                              encoding="utf-8"))
    assert manifest["file_sha256"] in stats
    assert "hash_filtering_limits" in manifest["eval_disjointness"]


def test_eval_digests_committed_for_ci_regeneration():
    digests = json.load(open(os.path.join(DATA, "eval_digests.json"),
                             encoding="utf-8"))
    assert digests["eval_task_count"] == 200
    assert len(digests["prompt_sha256"]) == 200
    assert all(len(h) == 64 for h in digests["prompt_sha256"])
    assert digests["expected_output_sha256"]


def test_tokenizer_default_has_no_text_source():
    # Régression revue Ylan PR #5 : par défaut aucune source texte n'est
    # ajoutée au synthétique (l'ancien défaut ouvrait shion/corpus/*.txt).
    args = build_parser().parse_args([])
    assert args.corpus_glob is None
    assert args.text_files == []


def test_tokenizer_refuses_historical_corpus_explicit(tmp_path):
    # Fichier historique fourni explicitement : refusé par chemin, et
    # copie renommée/déplacée refusée par empreinte exacte.
    fingerprints = historical_fingerprints()
    assert len(fingerprints) == 12
    historical = os.path.join(ROOT, "shion", "corpus", "seed_corpus.txt")
    with pytest.raises(SystemExit, match="deprecated_do_not_train"):
        read_text_source(historical, fingerprints)
    with open(historical, "rb") as handle:
        data = handle.read()
    copy_path = tmp_path / "texte_renomme.txt"
    copy_path.write_bytes(data)
    with pytest.raises(SystemExit, match="empreinte SHA-256"):
        read_text_source(str(copy_path), fingerprints)
    # Via la CLI --text-files, avant tout entraînement (même sans bpe.py).
    with pytest.raises(SystemExit, match="deprecated_do_not_train"):
        tokenizer_main(["--text-files", historical,
                        "--synthetic", str(tmp_path / "absent.jsonl"),
                        "--wait-seconds", "0"])
    with pytest.raises(SystemExit, match="empreinte SHA-256"):
        tokenizer_main(["--text-files", str(copy_path),
                        "--synthetic", str(tmp_path / "absent.jsonl"),
                        "--wait-seconds", "0"])
    # Un texte non historique passe le contrôle.
    ok_path = tmp_path / "synthetique.txt"
    ok_path.write_text("texte synthétique de test", encoding="utf-8")
    text, digest = read_text_source(str(ok_path), fingerprints)
    assert text == "texte synthétique de test"
    assert digest == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert assert_not_historical(str(ok_path), text.encode("utf-8"),
                                 fingerprints) == digest


def test_published_merges_are_synthetic_only_with_fingerprints():
    # Artefact publié : fusions apprises sur le synthétique seul, avec
    # empreintes données/fusions concordantes (manifeste d'artefact).
    manifest_path = os.path.join(DATA, "bpe_merges_manifest.json")
    merges_path = os.path.join(DATA, "bpe_merges.json")
    with open(manifest_path, encoding="utf-8") as handle:
        artifact = json.load(handle)
    with open(merges_path, "rb") as handle:
        merges_bytes = handle.read()
    assert artifact["merges_sha256"] == \
        hashlib.sha256(merges_bytes).hexdigest()
    merges = json.loads(merges_bytes.decode("utf-8"))
    assert merges["format"] == "shion-byte-bpe-v1"
    assert artifact["merges_count"] == len(merges["merges"])
    assert artifact["vocab_size"] == 260 + len(merges["merges"])
    training = artifact["training_data"]
    assert training["extra_text_files"] == []
    with open(os.path.join(DATA, "train_v7_manifest.json"),
              encoding="utf-8") as handle:
        dataset_manifest = json.load(handle)
    assert training["synthetic_file_sha256"] == \
        dataset_manifest["file_sha256"]
    historical = artifact["historical_corpus"]
    assert historical["usage_status"] == "deprecated_do_not_train"
    assert historical["trained_on"] is False
    assert historical["fingerprints_checked"] == 12
    # Aucune empreinte historique parmi les données entraînées.
    fingerprints = historical_fingerprints()
    assert training["synthetic_file_sha256"] not in fingerprints
    assert training["train_texts_sha256"] not in fingerprints
