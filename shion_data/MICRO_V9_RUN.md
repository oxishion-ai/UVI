# Lot mixte v9 — rapport de run

## Protocole et garde-fous

- Conception : `MIXED_V9_DESIGN.md`. Continuation du checkpoint
  v5 de référence (migration déclarée de l'état plat dans le
  lanceur, reprise `phase`), cœur `shion/train.py` validé PR #11
  intact (SHA-256 `b8b18e5a…`), CPU uniquement, corpus historique
  jamais lu, éval jamais entraînée, dev jamais entraîné.
- Pool 3 000 synthétiques vérifiés : 1 200 v5 copie exacte
  (graine fraîche 20261227) + 300 paires contrastives nom imposé
  DEF/CALL (150 paires ne différant que par le nom imposé, graine
  20261230) + 1 500 v8 diversité (250/catégorie, graine
  20261225). Split par groupe entier exact et équilibré :
  train 1 080 + 270 + 1 350, val 120 + 30 + 150.
- Séparation avant entraînement : **0 collision** d'ID, consigne,
  code de référence et groupe contre dev 60 et dev 120 de garde ;
  0 empreinte consigne/trace du filtre éval épinglé (200/178) ;
  0 doublon interne ; **0 écarté à seq_len=256** (max requis
  249 train / 237 val).
- Baseline dev v5 remesurée liée avant entraînement (60 cas,
  réglages/graines exacts, SHA d'état = `--resume` en `phase`,
  empreintes des fichiers d'inférence) ; elle reproduit les
  chiffres v8 et ajoute la conformité au nom imposé : **0/10**.

## Entraînement

- 2 époques complètes sans remise (1 350 micro-lots, lot 4,
  accumulation 2), LR pic 2e-04, pas 12 540 → 13 890 sans
  interruption.
- Validation completion-only : **1,4070 → 0,0799**.

## Dev 60 (formes inédites, AST, décodage identique)

| Décodage | Parse | Run | Trace exacte | Fidélité VM dev | Structural AST | Nom imposé |
|---|---|---|---|---|---|---|
| v5 T=0,2 | 58/60 | 48/60 | 0 | 0 | 20/60 | 0/10 |
| **v9 T=0,2** | **60/60** | **58/60** | **3** | **3** | **60/60** | **10/10** |
| v5 greedy | 55/60 | 47/60 | 0 | 0 | 16/60 | 0/10 |
| **v9 greedy** | **60/60** | **59/60** | **2** | **2** | **60/60** | **10/10** |

La porte dev déclarée avant le run passe (structural strictement
supérieur, parse/run non inférieurs à la baseline) : mesure
figée ouverte. Le nom imposé est copié exactement en DEF et CALL
sur les 10 cas dev à fonction, contre 0/10 en v5.

## Mesure figée 40 IDs (harnais corrigé 1f7957a, T=0,2)

Brut/réparé séparés, fidélité/état/structure séparés :

- **Brut : parse 34/40, run 26/40, `output_match` 0/40,
  `vm_faithful` 0/40, `passed` 0/40, structural 3/19,
  intersection VM+structure 0/40.**
- Système : parse 35/40, run 27/40, `vm_faithful` 0/40,
  structural 3/19, intersection 0/40.
- Écarts bruts : sortie 26, variantes 3, état 5/8, construction
  absente 16/19, parse 6, exécution après parse 8.

## Lecture honnête

- **Exécution partiellement récupérée** contre v8 diversité
  seule (parse 28 → 34, run 16 → 26), sans revenir au niveau v5
  (36/32). Le mélange fait ce qu'il devait sur ce point, à
  moitié.
- **Mais la fidélité est perdue** : `vm_faithful` 2/40 (v8) →
  0/40, et structural figé inchangé à 3/19 (v5 : 5/19) malgré
  le dev parfait et le nom imposé 10/10 en dev. Le transfert
  dev → consignes longues/composées figées reste le goulot :
  26 sorties fausses sur programmes qui s'exécutent.
- Aucun merge, `main` intact, Shion désactivé par défaut. La
  porte d'Axel reste fermée sur ce lot : ni fidélité positive,
  ni structure imposée sur le figé.

Note de réconciliation : le code poussé aligne le format de
liaison sur la tête PR #12 `4c659a2` (bundle d'inférence complet
`inference_files_sha256`, manifeste original adjacent à l'état
repris en `exact`, budget `max_new_tokens` vérifié), en y ajoutant
lignes/compteurs/réglages exacts et la conformité au nom imposé.
Le run ci-dessus a été mesuré avec le format de liaison
antérieur, équivalent sur l'état et les fichiers d'inférence ;
toute reprise future remesurera la baseline au nouveau format.
