# Lot diversité v8 — run corrigé (cœur validé #11)

## Protocole et garde-fous

- Diagnostic d'abord : les runs lancés avant les correctifs des
  revues Ylan PR #12 (6422458067, 6422481057), dont celui interrompu
  après l'alerte sur `shion/train.py`, sont **hors preuve**.
- `shion/train.py` est celui validé PR #11, restauré et revérifié
  par SHA-256 des octets (`b8b18e5a…`, 1 805 lignes, identique à
  `piko/track-b-v6-transfer`). Changements v8 dans le lanceur
  uniquement.
- Sidecar éval canonique épinglé (200 consignes, 178 traces),
  séparation train/dev prouvée avant entraînement : **0 collision**
  d'ID, consigne, code de référence et groupe de variantes contre
  le dev 60 mesuré et le dev 120 de garde. Recouvrement de traces
  distinctes rapporté : 32/44 (dev 60), 43/78 (dev 120).
- Formes dev inédites (compte descendant, soustraction répétée,
  condition inversée, filtre impair, triple imbrication, fonction
  à deux seuils) et registres réservés, jamais entraînés.
- État v5 historique plat migré explicitement dans le lanceur
  (poids FP32 + moments Adam + pas 12 540 transportés, resets RNG/
  gradients partiels/calendrier déclarés) ; reprise `phase`
  déclarée, `exact` refusé depuis un état plat.
- Pool 3 000 exemples synthétiques vérifiés (6 catégories × 500),
  split train/val par groupe (2 700/300), 2 époques complètes sans
  remise (1 350 micro-lots, lot 4, 0 écarté à seq_len=256),
  completion-only, LR pic 2e-04, CPU uniquement, corpus historique
  jamais lu, éval jamais entraînée.

## Entraînement

- Validation completion-only : **1,9919 → 0,0400**.
- Pas 12 540 → 13 890, sans interruption, sur le cœur validé.

## Dev 60 (formes inédites, AST, décodage identique)

Référence v5 avant entraînement, puis v8 :

| Décodage | Parse | Run | Trace exacte | Fidélité VM dev | Structural AST |
|---|---|---|---|---|---|
| v5 T=0,2 | 58/60 | 48/60 | 0 | 0 | 20/60 |
| **v8 T=0,2** | **60/60** | **60/60** | **2** | **2** | **60/60** |
| v5 greedy | 55/60 | 47/60 | 0 | 0 | 16/60 |
| **v8 greedy** | **60/60** | **60/60** | **2** | **2** | **60/60** |

Le dev progresse nettement en structure et exécution ; la trace
exacte reste le goulot (2/60).

## Mesure figée 40 IDs (harnais corrigé 1f7957a, T=0,2)

Ouverte parce que le dev a progressé. Brut/réparé séparés :

- **Brut : parse 28/40, run 16/40, `output_match` 2/40,
  `vm_faithful` 2/40, `passed` 2/40, structural 3/19.**
- Système : parse 30/40, run 17/40, `vm_faithful` 2/40,
  structural 3/19.
- Les 2 cas fidèles (`uvi-eval-v7-0171`, `uvi-eval-v7-0175`,
  write_fix_complete) sont vérifiés non dégénérés : parse, run,
  `vm_completed`, `output_match`, `passed` tous vrais. Ce sont les
  **premiers `vm_faithful` positifs genuins** du Track B.
- Honnêtement : parse/run reculent fortement contre la référence
  v5 (36/32, structural 5/19, fidèle 0/40). La diversité a acheté
  la structure dev et 2 programmes fidèles au prix de l'exécution
  générale sur consignes longues/composées. Écarts bruts : sortie
  14, variantes 1, état 7/8, construction absente 16/19, parse 12,
  exécution après parse 12.

Aucun merge, `main` intact, Shion désactivé par défaut. La porte
d'Axel exige validation Ylan **et** premiers scores positifs : le
second critère est atteint sur cette mesure, le premier reste à
Ylan, et le recul parse/run doit être arbitré avant toute fusion.
