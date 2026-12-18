# Pipeline de données Shion (Track B)

Objectif : lever le plafond « corpus de ~89,5 Ko sans provenance » qui
limite tout entraînement de Shion-from-scratch, sans dépendance externe
(bibliothèque standard + NumPy), sans toucher au lot passerelle/évaluation
de Ylan, et sans jamais entraîner sur le jeu d'évaluation (PR #3,
eval-only).

## Pièces

1. **Données synthétiques UVI v7** — `synthetic.py` génère
   `data/train_v7.jsonl` (v2 : 16 000 exemples, 82 sous-catégories,
   graine 20261220 ; fichier généré de 34,9 Mo non commité, régénérable
   byte pour byte, empreinte SHA-256 au manifeste) en grammaire
   indentée v7, catégories complémentaires de l'évaluation
   (écrire/corriger/compléter/expliquer/proposer une édition). Chaque
   exemple est vérifié par exécution : parse sans nœud inconnu,
   tree-walker == VM == trace calculée indépendamment. Disjonction par
   empreintes vis-à-vis de la PR #3 : 0 recouvrement de consignes,
   0 recouvrement de traces attendues (37 candidats rejetés sur ce
   critère pendant la génération). Carte de données : `README.md`,
   manifeste : `data/train_v7_manifest.json`.
2. **Manifeste de corpus** — `corpus_manifest.json` + validateur
   `manifest.py`. Politique d'Axel (18 déc. 2026) : sources autorisées
   uniquement = synthétique vérifié, fichiers d'Axel, domaine
   public/CC0/MIT/Apache-2.0/BSD ou GPLv3 ; **CC-BY-SA exclue**
   (share-alike sur les poids), CC-BY/Licence Ouverte/PSF bloquées
   aussi. Les 12 fichiers historiques `shion/corpus/*.txt` sont le
   matériel d'Axel (textes/exemples écrits pour UVI, premiers tests)
   sous GPLv3, mais **dépréciés, ne pas entraîner** — modèle ni
   tokenizer — car ils contiennent les anciennes faiblesses/motifs
   dépassés d'UVI. Huit sources externes candidates sont cataloguées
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

- Récupérer proprement des sources autorisées du manifeste
  (domaine public/CC0/permissives/GPLv3) ; corpus historique déprécié,
  jamais entraîné.
- Brancher `train.py` sur des identifiants BPE (aujourd'hui il encode en
  octets) et sur le format messages du synthétique.
- Entraîner Micro sur synthétique vérifié uniquement, mesurer sur la PR #3
  (jamais entraînée) avant toute activation.
