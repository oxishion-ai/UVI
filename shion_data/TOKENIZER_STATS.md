# Statistiques tokenizer BPE — Shion (Track B)

Entraîné sur le synthétique UVI v7 (échantillon capé, voir ci-dessous) + `shion/corpus/*.txt` en entier ; compression mesurée sur les derniers 10 % des enregistrements, jamais entraînés.

- Source ByteBPE : shion/bpe.py de la PR #4 (via --bpe-path)
- Vocabulaire : **2048** jetons (cible 2048 ; 260 de base + 1788 fusions)
- Fusions apprises : **1788** (min_frequency=2)
- Texte d'entraînement : **330757 caractères** (334282 octets UTF-8), 412 documents
  - synthétique : 4000 enregistrements au total, 3600 d'entraînement, 400 held-out (derniers 10 %)
  - cap synthétique : échantillon stride 1/9 des messages user+assistant = 241238 caractères sur 2186289 disponibles (cap 250000 ; `ByteBPE.train` recompte les paires en Python pur à chaque fusion, le texte complet prendrait des dizaines de minutes)
  - corpus : 12 fichiers `shion/corpus/*.txt`, 89519 caractères (provenance non documentée, licence inconnue — voir `corpus_manifest.json` ; fusions préliminaires seulement, pas une autorisation d'entraîner le modèle dessus)
- Durée d'entraînement BPE : 302.7 s

## Compression held-out (spéciaux BOS/EOS exclus des deux côtés)

- Held-out : 400 enregistrements, 244723 caractères, **248621 octets** = 248621 jetons octet
- Jetons BPE sur le même held-out : **38090**
- Ratio de compression (octets / jetons BPE) : **6.527×**
- Jetons par octet : 0.1532 (tokenizer octet : 1.0000)

## Artefact

- Fusions JSON (`shion-byte-bpe-v1`) : shion_data/data/bpe_merges.json (21475 octets)

Reproduction : `python -m shion_data.tokenizer_hookup --bpe-path <checkout PR #4> --vocab-size 2048 --max-synthetic-chars 250000 --stats-out shion_data/TOKENIZER_STATS.md`
