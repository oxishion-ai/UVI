# Run Micro v4 — instructions courtes/variées + époques complètes

Priorités Axel (18 déc. 2026) explicites dans ce lot :

1. **Instructions courtes et variées proches des prompts d'évaluation
   réels** : données v4 (`shion_data/synthetic_v4.py`) — prompts
   télégraphiques d'une ligne, paraphrases de longueurs/registres
   variés, valeurs à copier énoncées en premier, programmes minimaux
   à trace exacte, contrastifs anti-régurgitation (même surface,
   valeurs/opérations requises différentes), état + composé, DEF/CALL
   courts.
2. **Plusieurs époques complètes sur tout le dataset** : échantillonnage
   par époques sans remise (`completion_epoch_sampling`, permutation
   complète à chaque époque, bucketing par longueur dans la
   permutation) au lieu du tirage avec remise historique qui pouvait
   s'arrêter à mi-parcours sans avoir vu tous les exemples
   contrastifs. Couverture exacte testée
   (`test_epoch_sampling_covers_every_record_each_epoch`).

## Design du run

- Pool d'entraînement : 6 000 exemples (v4 4 000 + v3 2 000),
  synthétique vérifié par exécution uniquement, corpus historique
  jamais lu/entraîné, éval PR #3 jamais entraînée, recouvrement
  consignes/traces = 0, familles de générateurs `train-v4/…` et
  `train-v3/…` disjointes des familles d'éval.
- Split group-aware : train 5 399 / val 601 ; 5 360 enregistrements
  train gardés à seq_len 288 (39 écartés trop longs, comptés, jamais
  tronqués).
- **3 époques complètes** sur les 5 360 enregistrements gardés :
  4 020 micro-lots batch 4, 16 080 enregistrements vus,
  ~1 120 443 jetons supervisés vus, accumulation 2 (2 010 pas
  d'optimiseur), LR pic 5e-04 warmup 50 cosinus, completion-only.
- Continuation du checkpoint PR #8 phase 2 (Micro RoPE+BPE
  19 667 328 paramètres, mêmes fusions BPE vocab 2 048), pur
  NumPy/stdlib, venv OpenBLAS, CPU.
- Choix de taille de pool assumé : à ~2,4 s/micro-lot batch 4 sur ce
  CPU, un pool de 30 000 en 3 époques dépasserait 12 h ; un pool
  curé de 6 000 vu 3 fois en entier vaut mieux, pour le
  conditionnement, qu'un grand pool vu à moitié — c'est exactement
  l'arbitrage demandé par Axel. Le générateur v4 produit 18 000
  exemples par défaut pour les runs futurs à plus gros budget.

## Résultats

Entraînement terminé au pas absolu 8 520 (segments repris après
redémarrages runtime : 4 500→5 000, 5 000→6 500, 6 500→8 250,
8 250→8 520 ; LR relancés en décroissance 5e-04 → 4,5e-04 →
2,4e-04 → 3e-05, pas un cosinus ininterrompu — dit tel quel).
Total durable : 16 080 enregistrements vus = 3 époques sur les
5 360 gardés (les frontières de segments remélangent les
permutations, donc le compte par enregistrement peut varier autour
de 3), ~1,12 M jetons supervisés vus.

- Perte validation completion-only : 2,6221 (départ, distribution
  v4 nouvelle) → 0,6852 (pas 5 000) → 0,5277 (5 500) → 0,4367
  (6 000) → 0,3684 (6 500) → 0,3349 (7 000) → 0,3062 (7 500) →
  0,2839 (8 000) → **0,2731** finale (8 520). À comparer à 0,420
  en PR #8 sur la distribution v3 (distributions différentes :
  indicatif, pas une comparaison directe).
- Sweep décodage sur validation synthétique tenue à l'écart
  (n=24, jamais l'éval) : choisi T=0,2 / top_p=0,9 / rep=1,2,
  fidèles 3/24, parse 24/24. Les autres réglages : 2/24 fidèles.

### Éval PR #3, banc gelé `6df178484114967a41aed1a474f439f4891c435a`

Noté uniquement avec le banc gelé approuvé par Ylan
(`piko/eval-v7 @6df1784`), sous-ensemble stratifié 40 tâches
(8/catégorie), réglage de décodage ci-dessus. **vm_faithful
toujours 0/40** — brut comme système à réparation. Aucune
catégorie positive ; la porte d'Axel reste fermée.

| Catégorie | Brut parse/run/vm_faithful | Système parse/run/vm_faithful |
|---|---|---|
| composed_instructions | 7/6/0 | 8/7/0 |
| diagnostics | 6/3/0 | 8/3/0 |
| ordered_traces | 7/3/0 | 8/4/0 |
| state_conservation | 8/5/0 | 8/5/0 |
| write_fix_complete | 8/8/0 | 8/8/0 |
| **Total** | **36/25/0** | **40/27/0** |

Réparations : 4 tentées, 4 parse récupérés, 0 vm_faithful gagné.
Taxonomie brute : 4 échecs parse, 11 échecs d'exécution après
parse, 25 exécutions OK mais non fidèles (aucune sortie exacte :
`output_match` 0/40). Vs PR #8 (35/40 parse brut, 30/40 run,
0/40 vm_faithful, harnais pré-correctif) : parse +1, run -5 ;
les vm_faithful PR #8 sont supersédés (trois faux positifs
corrigés depuis), donc pas de comparaison de fidélité — seul le
0/40 sur banc gelé fait foi.

Échantillons verbatim (réglage choisi) : la forme est acquise
(en-tête, bloc, DEF/CALL cohérents par endroits — ex.
`DEF TriplerSignal(n)` avec `n * 3`, mais `+ 57` inventé et
appels 8/49 au lieu de 14/9) ; le conditionnement sur les
valeurs reste le point faible : « nombres pairs de 1 à 10 » →
programme sur la longueur du mot « tournesol » ; état
score=41/vies=3/nom="Nora" → score=39, sac, mot inventés.
Diagnostic inchangé : forme oui, substance non ; le goulot est
la copie/conditionnement exact, pas la grammaire. Pistes :
pool v4 complet (18 000) en époques complètes dès que le budget
CPU/GPU le permet, ou capacité.

## Évaluation et bug harnais PR #3

Trois faux positifs successifs trouvés par Ylan (commentaires
7835630011, 7836886330, 7838136097) ; le banc gelé
`6df178484114967a41aed1a474f439f4891c435a` les corrige tous
(entrées fournies sans suppression, sorties par variante, état
final complet). Tous les scores vm_faithful antérieurs sont
supersédés et ne doivent pas servir à comparer les modèles.
Porte d'Axel inchangée : brouillon jusqu'à validation Ylan
**et** premiers `vm_faithful` positifs. Shion désactivé par
défaut, `main` intact, aucun merge.
