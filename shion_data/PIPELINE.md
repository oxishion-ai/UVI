# Pipeline de données Shion (Track B)

Objectif : lever le plafond « corpus de ~89,5 Ko sans provenance » qui
limite tout entraînement de Shion-from-scratch, sans dépendance externe
(bibliothèque standard + NumPy), sans toucher au lot passerelle/évaluation
de Ylan, et sans jamais entraîner sur le jeu d'évaluation (PR #3,
eval-only).

## Pièces

1. **Données synthétiques UVI v7** — `synthetic.py` génère
   `data/train_v7.jsonl` (4 000 exemples, graine 20261219 ; fichier généré
   de 8,3 Mo non commité, régénérable byte pour byte, empreinte au manifeste) en grammaire
   indentée v7, catégories complémentaires de l'évaluation
   (écrire/corriger/compléter/expliquer/proposer une édition). Chaque
   exemple est vérifié par exécution : parse sans nœud inconnu,
   tree-walker == VM == trace calculée indépendamment. Disjonction par
   empreintes vis-à-vis de la PR #3 : 0 recouvrement de consignes,
   0 recouvrement de traces attendues (16 candidats rejetés sur ce
   critère pendant la génération). Carte de données : `README.md`,
   manifeste : `data/train_v7_manifest.json`.
2. **Manifeste de corpus** — `corpus_manifest.json` + validateur
   `manifest.py` (allowlist de licences compatibles GPLv3 ; NC/ND/
   inconnue = bloqué). Les 12 fichiers historiques `shion/corpus/*.txt`
   y figurent avec empreintes réelles et statut honnête : origine non
   documentée, licence inconnue, **bloqués pour l'entraînement** jusqu'à
   confirmation d'Axel. Huit sources externes candidates y sont
   cataloguées (domaine public, CC-BY-SA signalé, Licence Ouverte, PSF…)
   sans aucun téléchargement.
3. **Tokenizer** — `tokenizer_hookup.py` entraîne le ByteBPE de la PR #4
   (`shion/bpe.py`) sur le synthétique + corpus, vocabulaire 2 048,
   compression held-out 6,53× vs tokenizer octet ; fusions dans
   `data/bpe_merges.json` (21 Ko), chiffres exacts dans
   `TOKENIZER_STATS.md`.
4. **Smoke d'entraînement** — `smoke_train.py` : Nano modifié par config
   (vocab BPE 2 048, RoPE activé, presets livrés intacts), 60 micro-pas
   CPU sur échantillon synthétique : perte train 7,55 → 5,42,
   validation 7,60 → 5,94. Preuve de câblage données → tokenizer →
   modèle, pas un modèle utilisable.

## Dépendances et ordre de merge suggéré

Ce lot est basé sur `uvi/v7-dev` ; le tokenizer et le smoke exigent les
fondations de la PR #4 (`shion/bpe.py`, RoPE) et échouent avec un message
explicite sans elles. Ordre suggéré : PR #2 (éditeur), PR #3 (évaluation),
PR #4 (fondations), puis ce lot. Shion reste désactivé par défaut ;
aucun entraînement de production, aucun GPU, aucune dépense dans ce lot.

## Prochaines étapes (hors lot)

- Trancher la provenance du corpus historique (Axel) ou le remplacer par
  des sources du manifeste récupérées proprement.
- Brancher `train.py` sur des identifiants BPE (aujourd'hui il encode en
  octets) et sur le format messages du synthétique.
- Entraîner Micro sur synthétique + corpus validé, mesurer sur la PR #3
  (jamais entraînée) avant toute activation.
