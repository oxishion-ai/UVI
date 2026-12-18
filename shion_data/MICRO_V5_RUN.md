# Run Micro v5 — curriculum copie exacte + rejeu v4, 3 époques complètes

Contexte : le run v4 (PR #9, banc gelé `6df1784`) parse 36/40,
exécute 25/40, mais `vm_faithful` 0/40 et `output_match` 0/40. La
forme est acquise ; le goulot est la copie exacte des valeurs
énoncées (valeurs inventées, appels 8/49 au lieu de 14/9, score 39
au lieu de 41). Priorités Axel inchangées : instructions courtes et
variées, époques complètes sur tout le pool.

## Données v5 (`shion_data/synthetic_v5.py`)

Curriculum de copie exacte, 12 000 exemples par défaut (graine
20261223), consignes françaises courtes et variées (médiane 96
caractères, max 228, 98,2 % une ligne), 37 sous-catégories,
familles `train-v5/…` disjointes des familles d'éval, chaque
exemple vérifié par exécution (parse, tree-walker == VM == trace
indépendante), corpus historique jamais lu/entraîné, éval jamais
entraînée, recouvrement consignes/traces avec l'éval = 0
(empreintes du banc gelé uniquement) :

- `minimal_pair_number` (2 400) : paires minimales, même gabarit,
  exactement un nombre diffère (opérande, valeur vs seuil, borne de
  boucle, argument d'appel, valeur ajoutée, delta) ; groupes
  contrastifs atomiques de 2, jamais tronqués ni séparés au split.
- `minimal_pair_name` (1 800) : paires minimales, exactement un
  nom/chaîne/étiquette diffère (fonction, personne, mot, étiquette,
  variable, tableau, cible).
- `state_echo` (2 100) : état donné recopié tel quel, affichage
  exact, ou seule la variable nommée modifiée, témoins intouchés.
- `value_first_arithmetic` (1 500) : opérandes énoncés en premier.
- `def_call_exact` (1 500) : nom de fonction imposé recopié
  exactement en DEF/CALL, arguments d'appel donnés.
- `list_append_exact` (1 350) : `TAB.PUSH` des valeurs exactes.
- `loop_bounds_exact` (1 350) : début/fin/pas exacts, trace exacte.

Génération par défaut : 12 000 acceptés, 0 rejet de vérification,
103 doublons retirés, 2 100 groupes contrastifs de 2, SHA-256 du
JSONL (non commité) dans `data/train_v7_v5_manifest.json` :
`472f9106e32f11a5733f09005ccb4596dbdad2a9b6d2d0e5f060b917b5211c89`.

## Design du run (`shion_data/v5_run.py`)

- Pool curé 6 000 : v5 4 500 + rejeu v4 1 500 (la v5 est générée
  en excluant les empreintes consigne/code du rejeu ; dédup croisée
  par groupe : 0 retiré). Split group-aware par version :
  train 5 400 / val 600.
- `seq_len` mesuré sur les longueurs BPE réelles (train+val) :
  256, plus petite valeur (multiple de 16) gardant ≤ 1 % d'écartés
  (médiane 111, max requis 329) ; 5 359 enregistrements train
  gardés, 41 écartés trop longs (38 du rejeu v4, 3 v5), comptés,
  jamais tronqués ; val 596/600 gardés.
- **3 époques complètes visées** sur les 5 359 gardés : chaque
  époque = 1 340 micro-lots batch 4 (lot final partiel de 3 inclus),
  soit 4 020 micro-lots, accumulation 2 (2 010 pas d'optimiseur),
  16 077 enregistrements vus si les 3 passages sont complets et
  ininterrompus (et non 16 080 = 4 020 × 4, qui compterait le lot
  partiel comme plein), ~1 072 415 jetons supervisés vus attendus
  (357 405/époque), completion-only, échantillonnage par époques
  sans remise. Correction de libellé (revue Ylan PR #10) : le plan
  corrigé annonce bornes min/max et époques complètes exactes.
- Continuation du checkpoint v4 3 époques (pas 8 520, Micro
  RoPE+BPE 19 667 328 paramètres, mêmes fusions BPE vocab 2 048),
  LR pic 3e-04, warmup 50 pas d'optimiseur, cosinus vers 0,1 × pic,
  pur NumPy/stdlib, venv OpenBLAS, CPU.
- Choix de taille de pool assumé : à ~2,5 s/micro-lot batch 4 en
  régime propre sur ce CPU, 4 020 micro-lots ≈ 2,8 h ; un pool curé
  vu 3 fois en entier vaut mieux, pour la copie exacte, qu'un grand
  pool vu à moitié. Le générateur v5 produit 12 000 exemples pour
  les runs futurs à plus gros budget.

Tests : `tests/test_synthetic_v5.py` + `tests/test_v5_run.py`
26 verts ; suite complète 1 489 passed, 1 skipped, 13 subtests
(268 s, venv OpenBLAS). Reconstruction PR #10 sur la base #9
validée (garde-fous v4 portés dans `v5_run.py`, revue Ylan
6417220750) : tests ciblés v5 30 verts + sous-ensemble garde-fous
`test_v4_run.py` 7 verts ; suite complète non relancée
(contention CPU du training v6 en cours), aucun nouveau score.

## Résultats

Entraînement terminé au pas absolu 12 540, en segments repris après
redémarrages runtime (dits tels quels, pas un cosinus ininterrompu) :
premier lancement tué à ~83 s avant tout checkpoint, relancé en
entier ; segment 1 : 8 520→9 320 (800 micro-lots, LR 3e-04 warmup
50 cosinus) ; segment 2 : 9 320→11 820 (2 500 micro-lots, LR
relancé 2,78e-04 sans warmup, cosinus vers 0,1×) ; segment 3 :
11 820→12 540 (720 micro-lots, LR relancé 5,7e-05, cosinus
plancher 0,49×, fin ≈ 2,8e-05). Total durable : 4 020 micro-lots.
Correction de libellé (revue Ylan PR #10) : ces 4 020 micro-lots ne
prouvent ni 16 080 enregistrements vus ni 3 passages complets sur
les 5 359 gardés — les segments redémarrés remélangent les
permutations et reprennent en phase, donc le compte réel par
enregistrement n'est pas établi par le seul total de lots (aucun
compteur par enregistrement n'est inventé ici ; un passage complet
ininterrompu vaudrait 1 340 lots et 5 359 enregistrements). Temps mural ≈ 4,4 h,
gonflé par deux redémarrages runtime et une forte contention CPU
d'autres agents sur la VM partagée (fenêtres propres mesurées à
~2,2–2,6 s/micro-lot, fenêtres disputées jusqu'à ~7 s) ; ce n'est
pas le régime propre estimé ci-dessus, et c'est dit tel quel.

- Perte validation completion-only : 2,4922 (départ, distribution
  v5+v4 nouvelle) → 0,3800 (pas 9 020) → 0,3162 (9 320) → 0,2264
  (9 820) → 0,1611 (10 320) → 0,1276 (10 820) → 0,1138 (11 320) →
  0,0989 (11 820) → 0,0974 (12 320) → **0,0951** finale (12 540).
  À comparer à 0,2731 en v4 sur sa distribution (distributions
  différentes : indicatif, pas une comparaison directe).
- Sweep décodage sur validation synthétique tenue à l'écart
  (n=24, stratifié version × catégorie, jamais l'éval) : choisi
  T=0,2 / top_p=0,9 / rep=1,0, **fidèles 14/24**, parse 24/24
  (v4 : 3/24 fidèles au meilleur réglage). Autres réglages :
  greedy 13/24, T=0,2 rep=1,1 14/24, rep=1,2 12/24, T=0,5 11/24,
  ngram=4 4/24. La copie exacte sur distribution synthétique courte
  a donc fortement progressé ; ce n'est pas l'éval.

### Éval PR #3, banc gelé `6df178484114967a41aed1a474f439f4891c435a`

Noté uniquement avec le banc gelé approuvé par Ylan
(`UVI-eval-frozen-6df1784 @6df1784`), sous-ensemble stratifié 40
tâches (8/catégorie), réglage de décodage ci-dessus.
**`vm_faithful` toujours 0/40**, brut comme système à réparation,
et `output_match` toujours 0/40 : aucune sortie exacte. Le harnais
gelé n'expose pas d'indicateur structurel (vérifié sur les clés des
résultats) ; aucun n'est inventé ici.

| Catégorie | Brut parse/run/vm_faithful | Système parse/run/vm_faithful |
|---|---|---|
| composed_instructions | 8/7/0 | 8/7/0 |
| diagnostics | 8/8/0 | 8/8/0 |
| ordered_traces | 7/5/0 | 7/5/0 |
| state_conservation | 7/6/0 | 8/7/0 |
| write_fix_complete | 6/6/0 | 8/8/0 |
| **Total** | **36/32/0** | **39/35/0** |

Réparations : 4 tentées, 3 parse récupérés, 1 échec persistant,
0 `vm_faithful` gagné. Taxonomie brute : 4 échecs parse, 4 échecs
d'exécution après parse, 32 exécutions OK mais non fidèles. Vs v4
(même banc, même sous-ensemble) : parse brut 36→36 (+0), **run brut
25→32 (+7)**, échecs d'exécution après parse 11→4 (−7),
`vm_faithful` 0→0, `output_match` 0→0 ; système parse 40→39 (−1),
run 27→35 (+8), réparations 4→4. Le réglage de décodage diffère
(choisi sur validation synthétique dans les deux cas), donc les
deltas ne sont pas attribuables au seul modèle. Par catégorie en
brut vs v4 : diagnostics parse 6→8, run 3→8 ; ordered_traces run
3→5 ; state_conservation parse 8→7, run 5→6 ; write_fix_complete
parse 8→6 ; composed_instructions parse 7→8, run 6→7.

Échantillons verbatim (mêmes prompts que v4, réglage choisi) : les
prompts longs ou hors gabarit court restent le point faible —
« nombres pairs de 1 à 10 » → fonction inventée `AgraferArdoise`
appelée avec 19 ; `TriplerSignal` 14/9 → `NoterSiguisque` définie
mais `NoterSemaphore(9)` appelée deux fois (`+ 40` inventé) ; état
score=41/vies=3/nom="Nora" → `scone=3`, `nom="Norag"`, affichage de
variables jamais définies. Diagnostic : la copie exacte courte est
acquise sur la distribution d'entraînement (14/24 fidèles en
validation synthétique, run éval +7), mais elle ne transfère pas
encore aux consignes d'éval plus longues/composées — le goulot se
déplace de la copie locale vers le conditionnement sur consigne
longue et la composition. Pistes : mélanger consignes courtes et
longues à valeurs imposées, pool v5 complet (12 000) en époques
complètes dès que le budget CPU/GPU le permet, ou capacité. La
porte d'Axel reste fermée : brouillon jusqu'à validation Ylan **et**
premiers `vm_faithful` positifs. Shion désactivé par défaut,
`main` intact, aucun merge, aucun checkpoint commité
(checkpoint local : `~/workspace/runs/track-b-v5-micro/`).
