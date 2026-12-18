# Statistiques tokenizer BPE — Shion (Track B)

Entraîné sur le synthétique UVI v7 uniquement (échantillon capé, voir ci-dessous) ; aucune source texte ajoutée par défaut. Le corpus historique `shion/corpus/*.txt` (`deprecated_do_not_train`, décision d'Axel) n'a pas été entraîné : refus par chemin et par empreinte SHA-256 exacte, copies renommées incluses. Compression mesurée sur les derniers 10 % des enregistrements, jamais entraînés.

- Source ByteBPE : shion/bpe.py de /home/hatch/workspace/repos/UVI-track-b (via --bpe-path)
- Vocabulaire : **2048** jetons (cible 2048 ; 260 de base + 1788 fusions)
- Fusions apprises : **1788** (min_frequency=2)
- Texte d'entraînement : **241238 caractères** (244762 octets UTF-8), 400 documents
- Empreinte des textes entraînés (SHA-256, longueur préfixée) : `d162c115a347d5ff0090f67b3bfe6199e158ded98d2d396a8888ecce3630e0da`
  - synthétique : 4000 enregistrements au total, 3600 d'entraînement, 400 held-out (derniers 10 %), fichier sha256 `e2ab851ec1a69ffb70c8775bdbb77fb9c740f98c2435976fb6984755d1a4fb1d`
  - cap synthétique : échantillon stride 1/9 des messages user+assistant = 241238 caractères sur 2186289 disponibles (cap 250000 ; `ByteBPE.train` recompte les paires en Python pur à chaque fusion, le texte complet prendrait des dizaines de minutes)
  - fichiers texte explicites : 0
  - corpus historique `shion/corpus/*.txt` : **EXCLU ET BLOQUÉ** (12 empreintes vérifiées ; limite : le filtrage par empreinte exacte ne détecte pas un contenu modifié/tronqué/paraphrasé)
- Durée d'entraînement BPE : 152.4 s

## Compression held-out (spéciaux BOS/EOS exclus des deux côtés)

- Held-out : 400 enregistrements, 244723 caractères, **248621 octets** = 248621 jetons octet
- Jetons BPE sur le même held-out : **35110**
- Ratio de compression (octets / jetons BPE) : **7.081×**
- Jetons par octet : 0.1412 (tokenizer octet : 1.0000)

## Artefact

- Fusions JSON (`shion-byte-bpe-v1`) : /home/hatch/workspace/repos/UVI-track-b-data/shion_data/data/bpe_merges.json (21752 octets, sha256 c8e86541dffa17923a1afd020d3973df62dbb08a85712d741a9dadb6a4454010)
- Manifeste d'artefact (empreintes données/fusions) : /home/hatch/workspace/repos/UVI-track-b-data/shion_data/data/bpe_merges_manifest.json

Reproduction : `python -m shion_data.tokenizer_hookup --bpe-path <checkout PR #4> --vocab-size 2048 --max-synthetic-chars 250000 --stats-out shion_data/TOKENIZER_STATS.md`

## Note PR #7 (18 déc. 2026)

Ces statistiques décrivent l'artefact `bpe_merges.json` de la PR #5,
entraîné sur le corpus v1 (`e2ab851e…`, 4 000 exemples). Le corpus
v2 régénéré contre le jeu d'évaluation figé PR #3 a le SHA
`0b743835db5e7ce0a73c6cbbf2bb49bb22e550f2d8a3572d03421773f7c050f7` ;
il remplace le corpus historique du run Micro scale (`8a7e9c2d…`).
Aucune fusion n'a été réentraînée pour cette correction.
