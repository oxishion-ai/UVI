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
   0 recouvrement de traces attendues (29 candidats rejetés sur ce
   critère pendant la génération contre le jeu figé PR #3 `b6be874`,
   tasks_public.jsonl sha256 `48a9284b…`, épinglé dans
   `synthetic.py` ; toute autre source d'empreintes est refusée).
   Corpus régénéré sha256 `0b743835…` : nouveau corpus, distinct du
   corpus historique du run Micro scale (`8a7e9c2d…`, 37 rejets,
   checkpoint 15/40 parse, 0/40 `vm_faithful` non rejoués). Carte de données : `README.md`,
   manifeste : `data/train_v7_manifest.json`. Les empreintes publiques
   d'évaluation sont commitées dans `data/eval_digests.json` : la CI
   (`scripts/check_uvi.py`, invoqué par le workflow qualité ;
   aussi `python -m shion_data.check_regeneration`)
   régénère le jeu, vérifie son empreinte SHA-256 contre le manifeste
   publié, puis installe le JSONL régénéré pour que le test
   manifeste/JSONL tourne au lieu d'être ignoré.
   Limite honnête : le filtrage par empreintes exactes (consigne/trace)
   rejette les recouvrements identiques mais ne prouve pas une
   séparation sémantique ; des familles de générateurs/scénarios
   entières doivent être réservées pour confirmer la généralisation.
2. **Manifeste de corpus** — `corpus_manifest.json` + validateur
   `manifest.py` (allowlist de licences compatibles GPLv3 ; NC/ND/
   CC-BY/CC-BY-SA/Licence Ouverte/PSF = bloqué). Les 12 fichiers
   historiques `shion/corpus/*.txt` y figurent avec empreintes réelles :
   matériel d'Axel sous GPLv3 mais **dépréciés, ne pas entraîner**
   (`usage_status=deprecated_do_not_train`, décision d'Axel du
   18 déc. 2026 : motifs UVI dépassés), modèle ni tokenizer. Huit
   sources externes candidates y sont cataloguées sans téléchargement.
3. **Tokenizer** — `tokenizer_hookup.py` entraîne le ByteBPE de la PR #4
   (`shion/bpe.py`) sur le synthétique **uniquement** (aucune source
   texte par défaut ; corpus historique refusé aussi via `--corpus-glob`
   et `--text-files`, par chemin, nom ou empreinte du manifeste),
   vocabulaire 2 048 ; fusions synthétiques seules dans
   `data/bpe_merges.json`, empreintes des données et des fusions et
   compression held-out dans `TOKENIZER_STATS.md`. (L'ancien artefact
   incluant le corpus historique, compression 6,53×, a été remplacé
   suite à la revue Ylan PR #5.)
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

- Le corpus historique est tranché : déprécié, jamais entraîné. Toute
  source future passe par le manifeste (allowlist stricte).
- Brancher `train.py` sur des identifiants BPE (aujourd'hui il encode en
  octets) et sur le format messages du synthétique.
- Entraîner Micro sur synthétique vérifié, mesurer sur la PR #3
  (jamais entraînée) avant toute activation.

## Limites du filtrage par empreintes

La disjonction vis-à-vis de l'évaluation repose sur des empreintes
exactes de consignes et de traces. Elle ne prouve pas une séparation
des familles de générateurs : Ylan a montré (revue PR #5) des
corrections d'indentation structurellement identiques des deux côtés
après neutralisation des noms et littéraux. Ce n'est pas une fuite des
prompts publics figés, mais toute confirmation de généralisation doit
réserver des familles de générateurs entières (fait dans les lots
ultérieurs v3/v4). La CI régénère le jeu et vérifie l'empreinte
publiée (`python -m shion_data.check_regeneration`, empreintes
publiques de l'évaluation commitées dans `data/eval_digests.json`).
