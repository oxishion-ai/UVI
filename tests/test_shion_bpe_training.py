"""Track B : entraînement BPE de bout en bout (train -> checkpoint -> moteur).

Vérifie le câblage config-sélectionné : vocabulaire issu des fusions,
partage train/val disjoint par enregistrement, empreinte des fusions
dans meta.json et l'état de reprise, fusions embarquées dans le
checkpoint, décodage moteur BPE, refus des désaccords d'empreinte, et
chemin octet historique inchangé par défaut.
"""
import json
import os

import pytest

from shion.bpe import ByteBPE
from shion.config import NANO, config_from_meta
from shion.engine import ShionEngine
from shion.memory import load_bpe_merges, load_meta
from shion.train import format_record_text, resolve_tokenizer, split_records, train

_TEXTS = [
    "Q: Écris un programme UVI qui affiche les nombres pairs.\n"
    "R: ```uvi\n@UVI\n@SYNTAX INDENT\n% 5 ->\n    ! \"pair\"\n```\n\n",
    "Q: Compte les nombres de 1 à 10 dans compteur.\n"
    "R: compteur = 0\n% 10 ->\n    compteur = compteur + 1\n! compteur\n\n",
] * 30


def _records(n=40):
    return [{
        "id": "uvi-train-v7-%04d" % i,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Écris un programme qui affiche %d." % i},
            {"role": "assistant",
             "content": "```uvi\n@UVI\n@SYNTAX INDENT\n! %d\n```" % i},
        ],
    } for i in range(n)]


def _merges_file(tmp_path, vocab=340):
    bpe = ByteBPE.train(_TEXTS, vocab_size=vocab)
    path = str(tmp_path / "bpe_merges.json")
    bpe.save(path)
    return bpe, path


def _tiny_bpe_config(tmp_path):
    from dataclasses import replace
    bpe, merges = _merges_file(tmp_path)
    cfg = replace(NANO, name="shion-nano-bpe-test", d_model=48, n_layer=2,
                  n_head=4, d_ff=96, window=64, use_rope=True)
    return bpe, merges, cfg


def test_format_record_text_matches_inference_template():
    text = format_record_text(_records(1)[0])
    assert text.startswith("Q: Écris un programme")
    assert "\nR: ```uvi" in text
    assert "sys" not in text


def test_split_records_disjoint_and_deterministic():
    records = _records(100)
    train_a, val_a = split_records(records, val_fraction=0.1, seed=7)
    train_b, val_b = split_records(records, val_fraction=0.1, seed=7)
    assert [r["id"] for r in val_a] == [r["id"] for r in val_b]
    assert len(val_a) == 10 and len(train_a) == 90
    assert not ({r["id"] for r in train_a} & {r["id"] for r in val_a})


def test_resolve_tokenizer_bpe_vocab_from_merges(tmp_path):
    bpe, merges = _merges_file(tmp_path)
    cfg, encode, loaded = resolve_tokenizer(NANO, "bpe", merges)
    assert cfg.tokenizer == "bpe"
    assert cfg.vocab_size == bpe.vocab_size == loaded.vocab_size
    assert cfg.tokenizer_merges_sha256 == bpe.merges_sha256()
    ids = encode("programme UVI")
    assert loaded.decode(ids[1:-1]) == "programme UVI"


def test_resolve_tokenizer_refusals(tmp_path):
    with pytest.raises(ValueError):
        resolve_tokenizer(NANO, "bpe", None)
    _bpe, merges = _merges_file(tmp_path)
    with pytest.raises(ValueError):
        resolve_tokenizer(NANO, "byte", merges)
    with pytest.raises(ValueError):
        resolve_tokenizer(NANO, "inconnu", None)
    # Défaut : octet historique, vocab 260, aucune empreinte.
    cfg, _encode, bpe = resolve_tokenizer(NANO)
    assert cfg.tokenizer == "byte" and cfg.vocab_size == 260 and bpe is None


def test_bpe_training_checkpoint_and_engine_decode(tmp_path):
    bpe, merges, cfg = _tiny_bpe_config(tmp_path)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "".join(json.dumps(r) + "\n" for r in _records(40)),
        encoding="utf-8")
    out = str(tmp_path / "ckpt")
    summary = train(cfg, None, out, steps=8, seq_len=32, grad_accum_steps=2,
                    lr=3e-3, log_every=4, val_fraction=0.25, val_batches=2,
                    tokenizer_kind="bpe", merges_path=merges,
                    dataset_jsonl=str(dataset))
    assert summary["vocab_size"] == bpe.vocab_size
    assert summary["enregistrements_train"] == 30
    assert summary["enregistrements_validation"] == 10
    assert summary["jetons_train"] > 0
    assert "perte_validation_initiale" in summary
    assert "perte_validation_finale" in summary

    meta = load_meta(out)
    assert meta["tokenizer"] == "bpe"
    assert meta["vocab_size"] == bpe.vocab_size
    assert meta["tokenizer_merges_sha256"] == bpe.merges_sha256()
    assert meta["tokenizer_merges_file"] == "bpe_merges.json"
    assert os.path.isfile(os.path.join(out, "bpe_merges.json"))

    loaded = load_bpe_merges(out, config_from_meta(meta))
    assert loaded.merges == bpe.merges

    engine = ShionEngine(out, config_from_meta(meta))
    assert engine._bpe is not None
    text = engine.generate("Q: Écris un programme\nR:", max_new_tokens=12,
                           temperature=0.2, top_p=0.9)
    assert isinstance(text, str)
    # Round-trip décodage BPE via le moteur.
    ids = engine._encode("programme UVI @SYNTAX INDENT")
    assert engine._decode(ids[1:]) == "programme UVI @SYNTAX INDENT"


def test_bpe_checkpoint_merges_mismatch_refused(tmp_path):
    bpe, merges, cfg = _tiny_bpe_config(tmp_path)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "".join(json.dumps(r) + "\n" for r in _records(20)),
        encoding="utf-8")
    out = str(tmp_path / "ckpt")
    train(cfg, None, out, steps=2, seq_len=32, grad_accum_steps=1,
          log_every=2, val_fraction=0.0,
          tokenizer_kind="bpe", merges_path=merges,
          dataset_jsonl=str(dataset))
    meta = load_meta(out)
    # Fusions altérées dans le checkpoint : empreinte différente -> refus.
    other = ByteBPE.train(["texte complètement différent " * 20],
                          vocab_size=bpe.vocab_size)
    assert other.merges_sha256() != bpe.merges_sha256()
    other.save(os.path.join(out, "bpe_merges.json"))
    with pytest.raises(ValueError):
        load_bpe_merges(out, config_from_meta(meta))
    with pytest.raises(ValueError):
        ShionEngine(out, config_from_meta(meta))


def test_bpe_resume_merges_mismatch_refused(tmp_path):
    bpe, merges, cfg = _tiny_bpe_config(tmp_path)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "".join(json.dumps(r) + "\n" for r in _records(20)),
        encoding="utf-8")
    out = str(tmp_path / "ckpt")
    train(cfg, None, out, steps=2, seq_len=32, grad_accum_steps=1,
          log_every=2, val_fraction=0.0,
          tokenizer_kind="bpe", merges_path=merges,
          dataset_jsonl=str(dataset))
    state = os.path.join(out, "training_state.npz")
    # Reprise avec les mêmes fusions : acceptée (prolongation explicite,
    # le run initial prévu de 2 pas est terminé).
    train(cfg, None, out, steps=2, seq_len=32, grad_accum_steps=1,
          log_every=2, val_fraction=0.0, resume_from=state,
          resume_mode="extend",
          tokenizer_kind="bpe", merges_path=merges,
          dataset_jsonl=str(dataset))
    # Reprise avec d'autres fusions (même vocab) : refusée.
    other = ByteBPE.train(["autre texte sans rapport " * 20],
                          vocab_size=bpe.vocab_size)
    other_path = str(tmp_path / "other_merges.json")
    other.save(other_path)
    with pytest.raises(ValueError):
        train(cfg, None, out, steps=2, seq_len=32, grad_accum_steps=1,
              log_every=2, val_fraction=0.0, resume_from=state,
              tokenizer_kind="bpe", merges_path=other_path,
              dataset_jsonl=str(dataset))


def test_bpe_line_cache_encode_equivalence(tmp_path):
    bpe, _merges = _merges_file(tmp_path)
    text = _TEXTS[0] + _TEXTS[1] + _TEXTS[0]
    assert bpe.encode(text, add_bos=False) == \
        bpe._encode_bytes(text.encode("utf-8"))
    assert bpe.decode(bpe.encode(text, add_bos=False)) == text


def test_old_mixed_merges_refused_by_fingerprint_and_provenance(
        tmp_path, monkeypatch):
    # Revue PR #6 : les anciennes fusions mixtes (synthétique + corpus
    # historique) doivent être refusées par empreinte/provenance, les
    # artefacts synthétiques seules acceptés.
    import hashlib

    import shion.train as train_mod

    _bpe, merges = _merges_file(tmp_path)
    file_sha = hashlib.sha256(open(merges, "rb").read()).hexdigest()
    monkeypatch.setattr(train_mod, "_BLOCKED_MERGES_FILE_SHA256",
                        {file_sha})
    with pytest.raises(ValueError, match="mixte"):
        resolve_tokenizer(NANO, "bpe", merges)
    monkeypatch.setattr(train_mod, "_BLOCKED_MERGES_FILE_SHA256", set())
    # Manifeste voisin déclarant le corpus historique : refusé.
    manifest = {"artifact": "shion_data/data/bpe_merges.json",
                "merges_sha256": file_sha,
                "historical_corpus": {"trained_on": True}}
    (tmp_path / "bpe_merges_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="historique"):
        resolve_tokenizer(NANO, "bpe", merges)
    # Empreinte divergente du manifeste : refusée.
    manifest["historical_corpus"] = {"trained_on": False}
    manifest["merges_sha256"] = "0" * 64
    (tmp_path / "bpe_merges_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifeste"):
        resolve_tokenizer(NANO, "bpe", merges)
    # Artefacts synthétiques seules du dépôt : acceptés.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("bpe_merges.json", "bpe_merges_synthetic.json"):
        cfg, _encode, loaded = resolve_tokenizer(
            NANO, "bpe", os.path.join(root, "shion_data", "data", name))
        assert cfg.vocab_size == loaded.vocab_size == 2048


@pytest.mark.parametrize("interrupt", [6, 7])
def test_bpe_exact_resume_matches_uninterrupted(tmp_path, monkeypatch,
                                                interrupt):
    # Revue PR #6 (protocole Ylan) : BPE, 13 micro-pas, accumulation 3,
    # interruptions après 6 et 7 ; reprise exacte = poids ET moments
    # Adam strictement égaux au run ininterrompu.
    import shutil

    import numpy as np

    import shion.train as train_mod

    bpe, merges, cfg = _tiny_bpe_config(tmp_path)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "".join(json.dumps(r) + "\n" for r in _records(40)),
        encoding="utf-8")
    kw = dict(seq_len=32, grad_accum_steps=3, lr=3e-3, log_every=13,
              val_fraction=0.0, tokenizer_kind="bpe", merges_path=merges,
              dataset_jsonl=str(dataset), seed=11)
    out_a = str(tmp_path / "a")
    train(cfg, None, out_a, steps=13, **kw)

    out_b = str(tmp_path / "b")
    original = train_mod._save_training_state

    def interrupt_after_checkpoint(path, *args, **kwargs):
        original(path, *args, **kwargs)
        if args[2] == interrupt:
            shutil.copy(path, path + ".interrupt")

    monkeypatch.setattr(train_mod, "_save_training_state",
                        interrupt_after_checkpoint)
    train(cfg, None, out_b, steps=13, save_every=interrupt, **kw)
    monkeypatch.setattr(train_mod, "_save_training_state", original)
    train(cfg, None, out_b, steps=13 - interrupt,
          resume_from=os.path.join(out_b, "training_state.npz.interrupt"),
          **kw)

    with np.load(os.path.join(out_a, "training_state.npz")) as a, \
            np.load(os.path.join(out_b, "training_state.npz")) as b:
        names = [k for k in a.files
                 if k.startswith(("param::", "m::", "v::"))]
        assert len(names) == 54  # 18 tenseurs x (poids, m, v)
        for name in names:
            assert np.array_equal(a[name], b[name]), name


def _synthetic_merges_file(tmp_path, vocab=340):
    bpe = ByteBPE.train(_TEXTS, vocab_size=vocab)
    path = str(tmp_path / "bpe_merges_synthetic.json")
    bpe.save(path)
    return bpe, path


def test_synthetic_merges_corresponding_manifest_fail_closed(tmp_path):
    # Revue PR #6 (6413869622) : le manifeste CORRESPONDANT
    # bpe_merges_synthetic_manifest.json doit être lu, fail-closed.
    import hashlib

    _bpe, merges = _synthetic_merges_file(tmp_path)
    file_sha = hashlib.sha256(open(merges, "rb").read()).hexdigest()
    manifest_path = tmp_path / "bpe_merges_synthetic_manifest.json"
    # Sans manifeste correspondant : fixture locale acceptée.
    resolve_tokenizer(NANO, "bpe", merges)
    # Manifeste du voisin bpe_merges.json seul : ne concerne pas
    # l'artefact synthétique, même s'il déclare le corpus historique.
    (tmp_path / "bpe_merges_manifest.json").write_text(json.dumps({
        "artifact": "shion_data/data/bpe_merges.json",
        "merges_sha256": "0" * 64,
        "historical_corpus": {"trained_on": True}}), encoding="utf-8")
    resolve_tokenizer(NANO, "bpe", merges)
    base = {"artifact": "shion_data/data/bpe_merges_synthetic.json",
            "merges_sha256": file_sha,
            "historical_corpus": {"trained_on": False}}
    # Cohérent : accepté.
    manifest_path.write_text(json.dumps(base), encoding="utf-8")
    resolve_tokenizer(NANO, "bpe", merges)
    # trained_on=true : refusé.
    bad = dict(base, historical_corpus={"trained_on": True})
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="historique"):
        resolve_tokenizer(NANO, "bpe", merges)
    # SHA différent : refusé.
    manifest_path.write_text(
        json.dumps(dict(base, merges_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(ValueError, match="manifeste"):
        resolve_tokenizer(NANO, "bpe", merges)
    # Artifact différent dans le manifeste correspondant : refusé.
    manifest_path.write_text(json.dumps(dict(
        base, artifact="shion_data/data/bpe_merges.json")),
        encoding="utf-8")
    with pytest.raises(ValueError, match="autre artefact"):
        resolve_tokenizer(NANO, "bpe", merges)
    # JSON invalide : refusé (fail-closed, pas de retour silencieux).
    manifest_path.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ValueError, match="illisible"):
        resolve_tokenizer(NANO, "bpe", merges)


def test_corpus_from_dir_refuses_historical(tmp_path, monkeypatch):
    # Revue PR #6 (6413869622) : --corpus-dir explicite ne doit pas
    # accepter le corpus historique. Fixtures tmp uniquement, le vrai
    # shion/corpus/ n'est jamais lu.
    import hashlib

    import shion_data.tokenizer_hookup as hookup
    from shion.train import _corpus_from_dir

    # Dossier légitime hors corpus historique : accepté.
    legit = tmp_path / "textes"
    legit.mkdir()
    (legit / "exemple.txt").write_text("bonjour UVI\n", encoding="utf-8")
    assert "bonjour UVI" in _corpus_from_dir(str(legit))
    # Dossier simulant shion/corpus (chemin historique monkeypatché) :
    # refusé avant lecture de son contenu.
    fake_corpus = tmp_path / "shion" / "corpus"
    fake_corpus.mkdir(parents=True)
    (fake_corpus / "ancien.txt").write_text("vieux motif\n",
                                            encoding="utf-8")
    monkeypatch.setattr(hookup, "HISTORICAL_CORPUS_DIR", str(fake_corpus))
    with pytest.raises(ValueError, match="corpus historique"):
        _corpus_from_dir(str(fake_corpus))
    with pytest.raises(ValueError, match="corpus historique"):
        _corpus_from_dir(str(tmp_path / "shion" / "corpus" / "."))
    monkeypatch.undo()
    # Fichier au nom historique (fixture) : refusé.
    monkeypatch.setattr(hookup, "historical_filenames",
                        lambda *a, **k: {"ancien.txt"})
    named = tmp_path / "copie"
    named.mkdir()
    (named / "ancien.txt").write_text("contenu quelconque\n",
                                      encoding="utf-8")
    with pytest.raises(ValueError, match="nom d'un fichier"):
        _corpus_from_dir(str(named))
    monkeypatch.undo()
    # Fichier à empreinte historique (fixture, autre nom) : refusé.
    payload = b"contenu historique simule\n"
    monkeypatch.setattr(
        hookup, "historical_fingerprints",
        lambda *a, **k: {hashlib.sha256(payload).hexdigest()})
    copied = tmp_path / "renomme"
    copied.mkdir()
    (copied / "nouveau_nom.txt").write_bytes(payload)
    with pytest.raises(ValueError, match="empreinte SHA-256"):
        _corpus_from_dir(str(copied))
    # Manifeste corpus illisible : fail-closed.
    def _unreadable(*a, **k):
        raise SystemExit("ERREUR: manifeste corpus illisible (fixture)")
    monkeypatch.setattr(hookup, "historical_fingerprints", _unreadable)
    with pytest.raises(ValueError, match="illisible"):
        _corpus_from_dir(str(legit))
