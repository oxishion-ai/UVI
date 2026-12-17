"""shion_data/tokenizer_hookup.py — entraînement ByteBPE sur les données Shion.

Branche le tokenizer BPE byte-level (``shion/bpe.py``, PR #4 : pas encore
sur cette branche) sur le texte synthétique UVI v7 + le corpus en dépôt,
et mesure la compression sur un held-out jamais vu à l'entraînement.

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
    par un autre agent), puis on retombe sur ``--text-files`` / corpus
    seul, étiqueté « préliminaire » dans les stats.
  - corpus : ``shion/corpus/*.txt`` en entier. ATTENTION provenance :
    origine non documentée, licence inconnue (voir corpus_manifest.json,
    statut ``unknown``, bloqué pour l'entraînement du modèle). Ici il ne
    sert qu'à apprendre des fusions de tokenizer à titre préliminaire ;
    cela ne vaut pas autorisation d'entraîner le modèle dessus.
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
  - stats exactes (vocab, fusions, caractères d'entraînement, held-out
    octets vs jetons BPE, ratio, taille/chemin de l'artefact) imprimées
    et, avec ``--stats-out``, écrites en Markdown.

Usage :
  python -m shion_data.tokenizer_hookup --bpe-path ~/workspace/repos/UVI-track-b \
      --stats-out shion_data/TOKENIZER_STATS.md
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from typing import List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_SYNTHETIC = os.path.join(HERE, "data", "train_v7.jsonl")
DEFAULT_CORPUS_GLOB = os.path.join(REPO_ROOT, "shion", "corpus", "*.txt")
DEFAULT_MERGES_OUT = os.path.join(HERE, "data", "bpe_merges.json")
MAX_MERGES_BYTES = 500_000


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


def load_synthetic(path: str, wait_seconds: float) -> Optional[List[dict]]:
    deadline = time.time() + wait_seconds
    while not os.path.isfile(path):
        if time.time() >= deadline:
            return None
        print("En attente de %s (génération en cours ?)…" % path, flush=True)
        time.sleep(min(15.0, max(0.0, deadline - time.time())))
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shion_data.tokenizer_hookup",
        description="Entraîne ByteBPE sur synthétique v7 + corpus, mesure "
                    "la compression sur held-out (derniers 10 %).")
    parser.add_argument("--bpe-path", default=None,
                        help="checkout contenant shion/bpe.py (si absent ici)")
    parser.add_argument("--synthetic", default=DEFAULT_SYNTHETIC,
                        help="JSONL synthétique (défaut: %(default)s)")
    parser.add_argument("--wait-seconds", type=float, default=480.0,
                        help="attente max du fichier synthétique (défaut: 480)")
    parser.add_argument("--corpus-glob", default=DEFAULT_CORPUS_GLOB,
                        help="glob du corpus texte (défaut: %(default)s)")
    parser.add_argument("--text-files", nargs="*", default=[],
                        help="fichiers texte supplémentaires / de repli")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-synthetic-chars", type=int, default=250_000,
                        help="cap du texte synthétique d'entraînement "
                             "(échantillon stride ; défaut: 250000)")
    parser.add_argument("--heldout-fraction", type=float, default=0.10)
    parser.add_argument("--merges-out", default=DEFAULT_MERGES_OUT)
    parser.add_argument("--stats-out", default=None,
                        help="écrire les stats Markdown à ce chemin")
    args = parser.parse_args(argv)

    byte_bpe, bpe_source = load_byte_bpe(args.bpe_path)

    records = load_synthetic(args.synthetic, args.wait_seconds)
    preliminary = records is None
    heldout_texts: List[str] = []
    synthetic_train: List[str] = []
    n_records = n_heldout = stride = 0
    synthetic_train_chars_full = 0
    if records:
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
              "sur --text-files/corpus seul, sans held-out synthétique."
              % (args.synthetic, args.wait_seconds))

    corpus_paths = sorted(glob.glob(args.corpus_glob))
    corpus_texts = []
    for path in corpus_paths:
        with open(path, "r", encoding="utf-8") as f:
            corpus_texts.append(f.read())
    extra_texts = []
    for path in args.text_files:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
            extra_texts.append(f.read())

    train_docs = synthetic_train + corpus_texts + extra_texts
    if not train_docs:
        raise SystemExit("ERREUR: aucun texte d'entraînement (synthétique "
                         "absent, corpus vide, aucun --text-files).")
    train_chars = sum(len(t) for t in train_docs)
    train_bytes = sum(len(t.encode("utf-8")) for t in train_docs)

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
    if merges_size < MAX_MERGES_BYTES:
        os.replace(tmp_path, merges_path)
        artifact = "%s (%d octets)" % (merges_path, merges_size)
    else:
        os.remove(tmp_path)
        artifact = ("NON sauvegardé : %d octets >= limite %d"
                    % (merges_size, MAX_MERGES_BYTES))
        merges_path = None

    lines = [
        "# Statistiques tokenizer BPE — Shion (Track B)",
        "",
        ("**Préliminaire** : fichier synthétique absent, entraîné sur "
         "corpus/text-files seul, sans held-out." if preliminary else
         "Entraîné sur le synthétique UVI v7 (échantillon capé, voir "
         "ci-dessous) + `shion/corpus/*.txt` en entier ; compression "
         "mesurée sur les derniers 10 % des enregistrements, jamais "
         "entraînés."),
        "",
        "- Source ByteBPE : %s" % bpe_source,
        "- Vocabulaire : **%d** jetons (cible %d ; 260 de base + %d fusions)"
        % (tokenizer.vocab_size, args.vocab_size, len(tokenizer.merges)),
        "- Fusions apprises : **%d** (min_frequency=%d)"
        % (len(tokenizer.merges), args.min_frequency),
        "- Texte d'entraînement : **%d caractères** (%d octets UTF-8), %d documents"
        % (train_chars, train_bytes, len(train_docs)),
    ]
    if records:
        lines += [
            "  - synthétique : %d enregistrements au total, %d d'entraînement, "
            "%d held-out (derniers %.0f %%)"
            % (n_records, n_records - n_heldout, n_heldout,
               args.heldout_fraction * 100),
            "  - cap synthétique : échantillon stride 1/%d des messages "
            "user+assistant = %d caractères sur %d disponibles (cap %d ; "
            "`ByteBPE.train` recompte les paires en Python pur à chaque "
            "fusion, le texte complet prendrait des dizaines de minutes)"
            % (stride, sum(len(t) for t in synthetic_train),
               synthetic_train_chars_full, args.max_synthetic_chars),
        ]
    lines += [
        "  - corpus : %d fichiers `shion/corpus/*.txt`, %d caractères "
        "(provenance non documentée, licence inconnue — voir "
        "`corpus_manifest.json` ; fusions préliminaires seulement, pas "
        "une autorisation d'entraîner le modèle dessus)"
        % (len(corpus_paths), sum(len(t) for t in corpus_texts)),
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
