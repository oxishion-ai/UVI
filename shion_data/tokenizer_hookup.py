"""shion_data/tokenizer_hookup.py — entraînement ByteBPE sur données Shion.

Branche le tokenizer BPE byte-level (``shion/bpe.py``, PR #4 : pas encore
sur cette branche) sur le texte synthétique UVI v7 uniquement par défaut,
et mesure la compression sur un held-out jamais vu à l'entraînement.

Corpus historique INTERDIT (décision d'Axel, 18 déc. 2026) :
``shion/corpus/*.txt`` est le matériel d'Axel (textes/exemples écrits pour
UVI ou générés lors des premiers tests, GPLv3), mais il contient les
anciennes faiblesses et motifs dépassés d'UVI. Il ne doit entraîner NI le
modèle NI le tokenizer (statut ``deprecated_do_not_train`` dans
``corpus_manifest.json``). Ce module ne le lit jamais comme source
d'entraînement : par défaut aucune source texte n'est ajoutée au
synthétique, et tout fichier fourni explicitement (``--text-files``,
``--corpus-glob``, ``--synthetic``) est refusé s'il vit sous
``shion/corpus/`` OU si son empreinte SHA-256 figure parmi les empreintes
historiques du manifeste (une copie renommée/déplacée est donc refusée
aussi). Limite honnête : le filtrage par empreintes exactes ne détecte
pas un texte historique modifié, tronqué ou paraphrasé ; il prouve
l'absence des fichiers connus tels quels, pas une séparation sémantique.

Import de ByteBPE, dans l'ordre :
  1. ``from shion.bpe import ByteBPE`` si le module est présent dans ce
     checkout (cas après merge de la PR #4) ;
  2. sinon ``--bpe-path <checkout>`` : chemin d'un checkout contenant
     ``shion/bpe.py`` (et ``shion/tokenizer.py``, dont il importe
     BOS/EOS/PAD/UNK) ; chargé comme package isolé pour ne pas entrer en
     conflit avec le ``shion`` de ce checkout, qui n'a pas encore bpe.py ;
  3. sinon erreur explicite (code de sortie 2), rien n'est entraîné.

Données :
  - synthétique : messages user+assistant de ``data/train_v7.jsonl``
    (le system prompt, identique partout, est exclu). Les derniers 10 %
    des enregistrements sont le held-out : jamais entraînés, seulement
    encodés pour la mesure. Si le fichier est absent, on attend jusqu'à
    ``--wait-seconds`` (défaut 480) son apparition (génération en cours
    par un autre agent), puis on retombe sur les seuls ``--text-files``
    explicites (aucun corpus par défaut), étiqueté « préliminaire ».
  - cap d'entraînement : ``ByteBPE.train`` recompte les paires en Python
    pur à chaque fusion ; sur le texte synthétique complet (~2,2 M
    caractères) à vocab 2048 ce serait des dizaines de minutes. On cap
    donc le texte synthétique d'entraînement à
    ``--max-synthetic-chars`` (défaut 250 000) par échantillonnage à pas
    régulier (stride) sur les 90 % d'entraînement, ce qui préserve le
    mélange de catégories. Le cap exact est consigné dans les stats.

Sorties :
  - fusions JSON (format ``shion-byte-bpe-v1`` de ByteBPE.save) dans
    ``data/bpe_merges.json``, seulement si < 500 Ko ;
  - manifeste d'artefact ``data/bpe_merges_manifest.json`` : empreintes
    SHA-256 du fichier synthétique source, des textes échantillonnés
    réellement entraînés, de chaque fichier texte explicite, et du
    fichier de fusions produit ; paramètres et métriques held-out ;
  - stats exactes imprimées et, avec ``--stats-out``, écrites en Markdown.

Usage :
  python -m shion_data.tokenizer_hookup --bpe-path ~/workspace/repos/UVI-track-b \
      --stats-out shion_data/TOKENIZER_STATS.md
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from typing import List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_SYNTHETIC = os.path.join(HERE, "data", "train_v7.jsonl")
HISTORICAL_CORPUS_DIR = os.path.join(REPO_ROOT, "shion", "corpus")
CORPUS_MANIFEST = os.path.join(HERE, "corpus_manifest.json")
DEFAULT_MERGES_OUT = os.path.join(HERE, "data", "bpe_merges.json")
DEFAULT_MERGES_MANIFEST_OUT = os.path.join(
    HERE, "data", "bpe_merges_manifest.json")
MAX_MERGES_BYTES = 500_000


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def texts_sha256(texts: Sequence[str]) -> str:
    """Empreinte d'une liste de textes (longueur préfixée, sans ambiguïté)."""
    digest = hashlib.sha256()
    for text in texts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def historical_fingerprints(manifest_path: str = CORPUS_MANIFEST) -> Set[str]:
    """Empreintes SHA-256 des fichiers historiques interdits d'entraînement.

    Source : entrées ``in_repo`` / ``deprecated_do_not_train`` de
    ``corpus_manifest.json``. Si le manifeste est absent ou illisible, on
    échoue fermé : sans la liste des empreintes, aucune source texte
    explicite ne peut être vérifiée.
    """
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            "ERREUR: manifeste corpus illisible (%s) : impossible de "
            "vérifier l'exclusion du corpus historique, rien n'est "
            "entraîné." % exc)
    fingerprints = set()
    for entry in data.get("entries", []):
        if entry.get("source_type") == "in_repo" or \
                entry.get("usage_status") == "deprecated_do_not_train":
            if entry.get("sha256"):
                fingerprints.add(entry["sha256"])
    if not fingerprints:
        raise SystemExit(
            "ERREUR: aucune empreinte historique dans %s : exclusion du "
            "corpus historique non vérifiable, rien n'est entraîné."
            % manifest_path)
    return fingerprints


def historical_filenames(manifest_path: str = CORPUS_MANIFEST) -> Set[str]:
    """Noms des fichiers historiques (titres du manifeste)."""
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return set()
    names = set()
    for entry in data.get("entries", []):
        if entry.get("source_type") == "in_repo" or \
                entry.get("usage_status") == "deprecated_do_not_train":
            title = entry.get("title", "")
            if title:
                names.add(os.path.basename(title))
    return names


def assert_not_historical(path: str, data: Optional[bytes] = None,
                          fingerprints: Optional[Set[str]] = None) -> str:
    """Refuse un fichier historique ; retourne son sha256 sinon.

    Trois contrôles : chemin sous ``shion/corpus/``, nom de fichier
    historique (même hors du dossier), et empreinte SHA-256 exacte
    (copies renommées/déplacées). Le contrôle par empreinte ne détecte
    pas un contenu modifié sous un autre nom : voir la limite
    documentée en tête de module.
    """
    if fingerprints is None:
        fingerprints = historical_fingerprints()
    if data is None:
        with open(os.path.expanduser(path), "rb") as handle:
            data = handle.read()
    digest = sha256_bytes(data)
    if os.path.basename(path) in historical_filenames():
        raise SystemExit(
            "ERREUR: %s porte le nom d'un fichier du corpus historique "
            "(deprecated_do_not_train, décision d'Axel) : entraînement "
            "du tokenizer refusé." % path)
    real = os.path.realpath(os.path.expanduser(path))
    corpus_dir = os.path.realpath(HISTORICAL_CORPUS_DIR)
    if real == corpus_dir or real.startswith(corpus_dir + os.sep):
        raise SystemExit(
            "ERREUR: %s est dans le corpus historique shion/corpus/ "
            "(deprecated_do_not_train, décision d'Axel) : entraînement "
            "du tokenizer refusé." % path)
    if digest in fingerprints:
        raise SystemExit(
            "ERREUR: %s a l'empreinte SHA-256 %s d'un fichier du corpus "
            "historique (deprecated_do_not_train, décision d'Axel), "
            "même hors de shion/corpus/ : entraînement du tokenizer "
            "refusé." % (path, digest))
    return digest


def read_text_source(path: str, fingerprints: Set[str]) -> Tuple[str, str]:
    """Lit un fichier texte explicite après contrôle historique."""
    expanded = os.path.expanduser(path)
    with open(expanded, "rb") as handle:
        data = handle.read()
    digest = assert_not_historical(expanded, data, fingerprints)
    return data.decode("utf-8"), digest


def load_byte_bpe(bpe_path: Optional[str]):
    """Retourne la classe ByteBPE, ou lève SystemExit avec un message clair."""
    try:
        module = importlib.import_module("shion.bpe")
        return module.ByteBPE, "shion.bpe (ce checkout)"
    except ImportError:
        pass
    if not bpe_path:
        raise SystemExit(
            "ERREUR: shion/bpe.py introuvable dans ce checkout (il vit sur "
            "la PR #4). Relancer avec --bpe-path <checkout contenant "
            "shion/bpe.py>, ex. --bpe-path ~/workspace/repos/UVI-track-b")
    root = os.path.expanduser(bpe_path)
    pkg_dir = os.path.join(root, "shion")
    for name in ("tokenizer.py", "bpe.py"):
        if not os.path.isfile(os.path.join(pkg_dir, name)):
            raise SystemExit(
                "ERREUR: %s introuvable sous --bpe-path %s (attendu un "
                "checkout contenant shion/bpe.py et shion/tokenizer.py)"
                % (os.path.join(pkg_dir, name), root))
    # Package isolé : bpe.py fait `from .tokenizer import BOS, ...`, et le
    # `shion` de ce checkout (sans bpe.py) ne doit pas être écrasé.
    pkg_name = "_shion_bpe_checkout"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [pkg_dir]
    sys.modules[pkg_name] = pkg
    for name in ("tokenizer", "bpe"):
        spec = importlib.util.spec_from_file_location(
            "%s.%s" % (pkg_name, name), os.path.join(pkg_dir, name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[pkg_name + ".bpe"].ByteBPE, \
        "shion/bpe.py de %s (via --bpe-path)" % root


def record_text(record: dict) -> str:
    """Texte user+assistant d'un enregistrement (system prompt exclu)."""
    return "\n".join(m.get("content", "") for m in record.get("messages", [])
                     if m.get("role") in ("user", "assistant"))


def load_synthetic(path: str, wait_seconds: float,
                   fingerprints: Set[str]) -> Optional[Tuple[List[dict], str]]:
    deadline = time.time() + wait_seconds
    while not os.path.isfile(path):
        if time.time() >= deadline:
            return None
        print("En attente de %s (génération en cours ?)…" % path, flush=True)
        time.sleep(min(15.0, max(0.0, deadline - time.time())))
    with open(path, "rb") as handle:
        data = handle.read()
    digest = assert_not_historical(path, data, fingerprints)
    records = []
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records, digest


def stride_sample(texts: Sequence[str], max_chars: int) -> Tuple[List[str], int]:
    """Échantillon à pas régulier jusqu'à ~max_chars ; retourne (textes, pas)."""
    total = sum(len(t) for t in texts)
    if total <= max_chars:
        return list(texts), 1
    stride = max(1, int(total / max_chars))
    sampled = list(texts[::stride])
    # Ajuste si l'arrondi du pas dépasse encore le cap.
    while sum(len(t) for t in sampled) > max_chars and len(sampled) > 1:
        stride += 1
        sampled = list(texts[::stride])
    return sampled, stride


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shion_data.tokenizer_hookup",
        description="Entraîne ByteBPE sur le synthétique v7 seul par "
                    "défaut (aucune source texte ajoutée ; corpus "
                    "historique shion/corpus/ toujours refusé), mesure "
                    "la compression sur held-out (derniers 10 %).")
    parser.add_argument("--bpe-path", default=None,
                        help="checkout contenant shion/bpe.py (si absent ici)")
    parser.add_argument("--synthetic", default=DEFAULT_SYNTHETIC,
                        help="JSONL synthétique (défaut: %(default)s)")
    parser.add_argument("--wait-seconds", type=float, default=480.0,
                        help="attente max du fichier synthétique (défaut: 480)")
    parser.add_argument("--corpus-glob", default=None,
                        help="glob de fichiers texte explicites (défaut: "
                             "aucun ; le corpus historique shion/corpus/ "
                             "est refusé par chemin et par empreinte)")
    parser.add_argument("--text-files", nargs="*", default=[],
                        help="fichiers texte supplémentaires explicites "
                             "(défaut: aucun ; fichiers historiques "
                             "refusés par chemin et par empreinte)")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-synthetic-chars", type=int, default=250_000,
                        help="cap du texte synthétique d'entraînement "
                             "(échantillon stride ; défaut: 250000)")
    parser.add_argument("--heldout-fraction", type=float, default=0.10)
    parser.add_argument("--merges-out", default=DEFAULT_MERGES_OUT)
    parser.add_argument("--merges-manifest-out",
                        default=DEFAULT_MERGES_MANIFEST_OUT,
                        help="manifeste d'artefact (empreintes données/"
                             "fusions ; défaut: %(default)s)")
    parser.add_argument("--stats-out", default=None,
                        help="écrire les stats Markdown à ce chemin")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # Contrôle historique AVANT tout chargement/entraînement : un fichier
    # interdit est refusé même si shion/bpe.py est absent de ce checkout.
    fingerprints = historical_fingerprints()
    extra_paths = list(args.text_files)
    if args.corpus_glob:
        extra_paths += sorted(glob.glob(os.path.expanduser(args.corpus_glob)))
    extra_texts: List[str] = []
    extra_sources = []
    for path in extra_paths:
        text, digest = read_text_source(path, fingerprints)
        extra_texts.append(text)
        extra_sources.append({"path": os.path.basename(path),
                              "sha256": digest,
                              "chars": len(text)})

    loaded = load_synthetic(args.synthetic, args.wait_seconds, fingerprints)
    preliminary = loaded is None
    records: List[dict] = []
    synthetic_sha256 = None
    heldout_texts: List[str] = []
    synthetic_train: List[str] = []
    n_records = n_heldout = stride = 0
    synthetic_train_chars_full = 0
    if loaded is not None:
        records, synthetic_sha256 = loaded
        n_records = len(records)
        n_heldout = int(n_records * args.heldout_fraction)
        train_records = records[:n_records - n_heldout]
        heldout_texts = [record_text(r) for r in records[n_records - n_heldout:]]
        all_train = [record_text(r) for r in train_records]
        synthetic_train_chars_full = sum(len(t) for t in all_train)
        synthetic_train, stride = stride_sample(all_train,
                                                args.max_synthetic_chars)
    else:
        print("ATTENTION: %s absent après %.0fs : entraînement préliminaire "
              "sur les seuls fichiers texte explicites, sans held-out "
              "synthétique (aucun corpus par défaut)."
              % (args.synthetic, args.wait_seconds))

    train_docs = synthetic_train + extra_texts
    if not train_docs:
        raise SystemExit(
            "ERREUR: aucun texte d'entraînement (synthétique absent et "
            "aucune source texte explicite ; par défaut aucune source "
            "n'est ajoutée, et le corpus historique est interdit).")
    train_chars = sum(len(t) for t in train_docs)
    train_bytes = sum(len(t.encode("utf-8")) for t in train_docs)
    train_texts_sha256 = texts_sha256(train_docs)

    byte_bpe, bpe_source = load_byte_bpe(args.bpe_path)
    print("ByteBPE: %s" % bpe_source)
    print("Entraînement: %d docs, %d caractères (%d octets UTF-8) ; "
          "vocab cible %d…" % (len(train_docs), train_chars, train_bytes,
                               args.vocab_size), flush=True)
    t0 = time.time()
    tokenizer = byte_bpe.train(train_docs, vocab_size=args.vocab_size,
                               min_frequency=args.min_frequency)
    train_seconds = time.time() - t0

    # Held-out : jetons octet (1/octet) vs BPE, spéciaux BOS/EOS exclus
    # des deux côtés pour une comparaison honnête.
    heldout_bytes = sum(len(t.encode("utf-8")) for t in heldout_texts)
    heldout_chars = sum(len(t) for t in heldout_texts)
    heldout_bpe_tokens = sum(
        len(tokenizer.encode(t, add_bos=False, add_eos=False))
        for t in heldout_texts)
    ratio = (heldout_bytes / heldout_bpe_tokens) if heldout_bpe_tokens else 0.0
    tokens_per_byte = (heldout_bpe_tokens / heldout_bytes) if heldout_bytes else 0.0

    # Artefact fusions, seulement si < 500 Ko.
    merges_path = os.path.expanduser(args.merges_out)
    os.makedirs(os.path.dirname(merges_path), exist_ok=True)
    tmp_path = merges_path + ".tmp"
    tokenizer.save(tmp_path)
    merges_size = os.path.getsize(tmp_path)
    merges_sha256 = None
    if merges_size < MAX_MERGES_BYTES:
        os.replace(tmp_path, merges_path)
        merges_sha256 = sha256_file(merges_path)
        artifact = "%s (%d octets, sha256 %s)" % (
            merges_path, merges_size, merges_sha256)
    else:
        os.remove(tmp_path)
        artifact = ("NON sauvegardé : %d octets >= limite %d"
                    % (merges_size, MAX_MERGES_BYTES))
        merges_path = None

    # Manifeste d'artefact : empreintes des données et des fusions, pour
    # vérifier après coup exactement ce qui a été entraîné.
    artifact_manifest = {
        "artifact": "shion_data/data/bpe_merges.json",
        "format": "shion-byte-bpe-v1",
        "merges_sha256": merges_sha256,
        "merges_bytes": merges_size if merges_path else None,
        "vocab_size": tokenizer.vocab_size,
        "merges_count": len(tokenizer.merges),
        "params": {
            "vocab_size_target": args.vocab_size,
            "min_frequency": args.min_frequency,
            "max_synthetic_chars": args.max_synthetic_chars,
            "heldout_fraction": args.heldout_fraction,
            "stride": stride,
        },
        "training_data": {
            "synthetic_file": os.path.basename(args.synthetic),
            "synthetic_file_sha256": synthetic_sha256,
            "synthetic_records": n_records,
            "synthetic_train_records": n_records - n_heldout,
            "heldout_records": n_heldout,
            "sampled_synthetic_texts": len(synthetic_train),
            "extra_text_files": extra_sources,
            "train_documents": len(train_docs),
            "train_chars": train_chars,
            "train_texts_sha256": train_texts_sha256,
        },
        "historical_corpus": {
            "path": "shion/corpus/*.txt",
            "usage_status": "deprecated_do_not_train",
            "trained_on": False,
            "fingerprints_checked": len(fingerprints),
            "note": ("Refus par chemin et par empreinte SHA-256 exacte "
                     "(copies renommées incluses). Limite : un contenu "
                     "historique modifié/tronqué/paraphrasé n'est pas "
                     "détecté par empreinte exacte."),
        },
        "heldout": {
            "records": n_heldout,
            "chars": heldout_chars,
            "bytes": heldout_bytes,
            "bpe_tokens": heldout_bpe_tokens,
            "compression_ratio": ratio,
        },
    }
    manifest_path = os.path.expanduser(args.merges_manifest_out)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(artifact_manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    lines = [
        "# Statistiques tokenizer BPE — Shion (Track B)",
        "",
        ("**Préliminaire** : fichier synthétique absent, entraîné sur les "
         "seuls fichiers texte explicites, sans held-out. Corpus "
         "historique exclu." if preliminary else
         "Entraîné sur le synthétique UVI v7 uniquement (échantillon "
         "capé, voir ci-dessous) ; aucune source texte ajoutée par "
         "défaut. Le corpus historique `shion/corpus/*.txt` "
         "(`deprecated_do_not_train`, décision d'Axel) n'a pas été "
         "entraîné : refus par chemin et par empreinte SHA-256 exacte, "
         "copies renommées incluses. Compression mesurée sur les "
         "derniers 10 % des enregistrements, jamais entraînés."),
        "",
        "- Source ByteBPE : %s" % bpe_source,
        "- Vocabulaire : **%d** jetons (cible %d ; 260 de base + %d fusions)"
        % (tokenizer.vocab_size, args.vocab_size, len(tokenizer.merges)),
        "- Fusions apprises : **%d** (min_frequency=%d)"
        % (len(tokenizer.merges), args.min_frequency),
        "- Texte d'entraînement : **%d caractères** (%d octets UTF-8), %d documents"
        % (train_chars, train_bytes, len(train_docs)),
        "- Empreinte des textes entraînés (SHA-256, longueur préfixée) : `%s`"
        % train_texts_sha256,
    ]
    if records:
        lines += [
            "  - synthétique : %d enregistrements au total, %d d'entraînement, "
            "%d held-out (derniers %.0f %%), fichier sha256 `%s`"
            % (n_records, n_records - n_heldout, n_heldout,
               args.heldout_fraction * 100, synthetic_sha256),
            "  - cap synthétique : échantillon stride 1/%d des messages "
            "user+assistant = %d caractères sur %d disponibles (cap %d ; "
            "`ByteBPE.train` recompte les paires en Python pur à chaque "
            "fusion, le texte complet prendrait des dizaines de minutes)"
            % (stride, sum(len(t) for t in synthetic_train),
               synthetic_train_chars_full, args.max_synthetic_chars),
        ]
    lines += [
        "  - fichiers texte explicites : %d%s"
        % (len(extra_sources),
           "".join(" ; %s sha256 `%s`" % (s["path"], s["sha256"])
                   for s in extra_sources)),
        "  - corpus historique `shion/corpus/*.txt` : **EXCLU ET BLOQUÉ** "
        "(%d empreintes vérifiées ; limite : le filtrage par empreinte "
        "exacte ne détecte pas un contenu modifié/tronqué/paraphrasé)"
        % len(fingerprints),
        "- Durée d'entraînement BPE : %.1f s" % train_seconds,
        "",
        "## Compression held-out (spéciaux BOS/EOS exclus des deux côtés)",
        "",
        "- Held-out : %d enregistrements, %d caractères, **%d octets** "
        "= %d jetons octet" % (n_heldout, heldout_chars, heldout_bytes,
                               heldout_bytes),
        "- Jetons BPE sur le même held-out : **%d**" % heldout_bpe_tokens,
        "- Ratio de compression (octets / jetons BPE) : **%.3f×**" % ratio,
        "- Jetons par octet : %.4f (tokenizer octet : 1.0000)" % tokens_per_byte,
        "",
        "## Artefact",
        "",
        "- Fusions JSON (`shion-byte-bpe-v1`) : %s" % artifact,
        "- Manifeste d'artefact (empreintes données/fusions) : %s"
        % manifest_path,
        "",
        "Reproduction : `python -m shion_data.tokenizer_hookup "
        "--bpe-path <checkout PR #4> --vocab-size %d "
        "--max-synthetic-chars %d --stats-out shion_data/TOKENIZER_STATS.md`"
        % (args.vocab_size, args.max_synthetic_chars),
        "",
    ]
    stats = "\n".join(lines)
    print(stats)
    if args.stats_out:
        with open(os.path.expanduser(args.stats_out), "w", encoding="utf-8") as f:
            f.write(stats)
        print("Stats écrites : %s" % args.stats_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
