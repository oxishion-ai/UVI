# Run Micro v7 — pool équilibré court v5 / long v6 à parité, 3 époques

Contexte : la v6 (PR #11, validée techniquement par Ylan) a dégradé
l'éval par rapport à la v5 : mêmes 40 IDs historiques, parse
36→33, run 32→18, `structural_compliance` 5/19→4/19. Le
`vm_faithful` 1/40 v6 était un faux positif dégénéré
(`uvi-eval-v7-0148`, diagnostics, programme non parsant, trace VM
vide conforme à la sortie attendue vide) : Ylan l'a confirmé non
comptable, le banc corrigé PR #3 @ `1f7957a` exige une preuve
explicite de fin VM, et le rescorage corrigé donne v5 et v6 à
`vm_faithful` 0/40. La porte d'Axel (validation Ylan **et**
premiers `vm_faithful` positifs authentiques) reste fermée.
Shion désactivé par défaut, `main` intact, aucun merge, aucun
checkpoint commité, CPU uniquement (décision Axel : pas de
backend GPU), synthétique vérifié uniquement, corpus historique
`shion/corpus/` jamais lu ni entraîné (do-not-train), éval jamais
entraînée.

## Ablations décodage avant réentraînement

### Checkpoint v6, greedy contre T=0,2 (`v7_ablation.py`)

Mêmes 40 IDs, checkpoint v6 sauvegardé, brut/réparé séparés,
sorties par ID (`v7_decoding_ablation.json` du dossier du run
v6, hors dépôt), d'abord scorées `b6be874` puis rescorées sans
régénération avec le harnais corrigé `1f7957a`
(`v7_ablation_rescore_corrected.json`) :

| Réglage (brut) | Parse | Run | `vm_faithful` corrigé | Structural |
|---|---:|---:|---:|---:|
| greedy (v6) | 33/40 | 18/40 | 0/40 | 4/19 |
| T=0,2/top_p=0,9/rep=1 (v5) | 32/40 | 16/40 | 0/40 | 3/19 |

Système (réparation séparée) : greedy parse 37/40, run 21/40,
structural 4/19 ; T=0,2 parse 36/40, run 19/40, structural
3/19 ; `vm_faithful` 0/40 et `output_match` 0/40 partout en
corrigé (le 1/40 `b6be874` des deux réglages est le même cas
dégénéré 0148, non revendiqué). **Conclusion : la dégradation
v6 n'est pas un effet de décodage** — repasser au réglage v5 ne
récupère rien, c'est le transfert long (pool 4 500 long / 1 500
court) qui a coûté l'exécution.

### Checkpoint v5 au greedy v6 (`v7_v5_greedy.py`, demande Ylan)

Mêmes 40 IDs régénérés depuis le checkpoint v5 sauvegardé, au
greedy exact de la v6, scorés directement par le harnais
corrigé `1f7957a` (provenance par SHA-256 des modules importés),
brut/réparé séparés, sorties par ID
(`v7_v5_greedy_corrected.json`, dossier du run v5, hors dépôt).
Fidélité, état et structure rapportés séparément :

| Mesure (brut) | Parse | Run | `vm_faithful` | Structural | État non conforme |
|---|---:|---:|---:|---:|---:|
| v5 T=0,2 historique | 36/40 | 32/40 | 0/40 | 5/19 | — |
| **v5 greedy corrigé** | **34/40** | **23/40** | **0/40** | **2/19** | **4/8** |
| v6 greedy corrigé | 33/40 | 18/40 | 0/40 | 4/19 | 8/8 |

Par catégorie v5-greedy brut (parse/run) : composed 5/4,
diagnostics 7/6, ordered_traces 8/4, state_conservation 7/5,
write_fix_complete 7/4. Système : parse 39/40, run 27/40,
`vm_faithful` 0/40, structural 2/19, état 3/7. Écarts bruts :
sortie non conforme malgré exécution OK 23, variantes 4, état
4/8, construction imposée absente 17/19, parse 6, exécution
après parse 11.

Lecture : à décodage égal (greedy), la v5 reste devant la v6 en
parse (34 contre 33), run (23 contre 18) et état (4/8 contre
8/8 non conformes), mais derrière en structural (2/19 contre
4/19) ; le greedy coûte aussi à la v5 (run 32→23 vs son T=0,2).
Le décodage explique une part de l'écart v5/v6, pas
l'essentiel : le transfert long a bien dégradé l'exécution et
l'état à réglage égal.

## Design du run v7 (`shion_data/v7_run.py`)

- Pool à **parité** : v5 court 2 000 (graine 20261223) + v6 long
  2 000 (graine 20261224), dédup croisée 0, recouvrement éval
  consignes/traces 0/0. Split group-aware par version :
  train 3 600 (1 800 + 1 800) / val 400. Manifeste combiné :
  `data/train_v7_v5v6_balanced_manifest.json` (SHA-256 des
  JSONL non commités : v5
  `f6625790f95f7cfbbfa0f5b80314a5c183f321a5db751e0533328c33e43aada3`,
  v6
  `67e21d34f0fd2ebca0b882d98f5944b3505b39990954248e13b27829a6b45ecb`,
  train combiné
  `5ac02b7d3037ff88978ba104b936c8fdd4c41e6d434ee3fe20c9c72e67c13a05`).
  Les manifestes v5/v6 autonomes du run (sous-ensembles 2 000)
  ne sont pas copiés : ils écraseraient les manifestes 12 000
  des lots v5/v6 sous le même nom ; leurs statistiques et SHA
  sont dans le manifeste équilibré.
- Garde-fous portés de la PR #10 : filtre éval épinglé par SHA
  (200 tâches toujours), SHA des fusions BPE sous `config` du
  checkpoint, `--resume-mode phase` par défaut en reprise.
- `seq_len` mesuré 272 ; train gardés 3 593/3 600 (7 écartés
  comptés, jamais tronqués), val 396/400 ; 270 044 jetons
  supervisés/époque, completion-only.
- **3 époques complètes planifiées** : 2 695 micro-lots batch 4,
  accumulation 2, 10 780 enregistrements vus, ~810 207 jetons
  supervisés vus. Continuation du checkpoint v6 (pas 16 566,
  Micro RoPE+BPE mêmes fusions), LR pic 2e-04, warmup 50,
  cosinus vers 0,1 × pic, pur NumPy/stdlib, CPU.
- Base de branche : tête v6 locale ; fichiers v7 additifs
  (aucun fichier existant modifié), empilée sur
  `piko/track-b-v6-transfer` (PR #11).

## Résultats

Premier essai (pool 6 000) interrompu par un redémarrage
runtime avant tout checkpoint : écarté, non compté. Run retenu
en deux segments, dits tels quels (pas un cosinus
ininterrompu) : segment 1 : 16 566→18 766 (2 200 micro-lots,
LR 2e-04 warmup 50 cosinus, checkpoint tous les 100), interrompu
par redémarrage runtime au checkpoint 18 766 ; segment 2 repris
depuis ce checkpoint (`--allow-existing-out --resume
…/training_state.npz --steps 495`, LR relancé 3,6e-05 sans
warmup, cosinus vers 0,56 × pic ≈ plancher d'origine 2e-05,
frontière de segment remélange les permutations) :
18 766→**19 261**. Total durable : 2 695 micro-lots = 10 780
enregistrements vus = 3 époques sur les 3 593 gardés.

- Perte validation completion-only : 0,0510 (départ) → 0,0806
  (17 066) → 0,0571 (17 566) → 0,0520 (18 066) → 0,0471
  (18 566) → 0,0462 (reprise 18 766) → **0,0435** finale
  (19 261). Le pic initial confirme le choc de distribution du
  pool équilibré, résorbé ensuite.
- Sweep décodage sur validation synthétique (n=32, jamais
  l'éval) : choisi **T=0,2/top_p=0,9/rep=1**, fidèles 32/32,
  parse 32/32 (greedy 31/32) — validation synthétique saturée,
  à ne pas confondre avec l'éval.

### Éval : mêmes 40 IDs historiques, harnais corrigé `1f7957a`

Sorties du run (décodage choisi ci-dessus) rescorées par
`shion_data/v7_rescore.py` avec le harnais corrigé (preuve
explicite de fin VM, provenance par SHA-256 des modules
`harness.py`/`constrained.py` importés), brut et réparé
séparés, sorties sauvegardées par ID (`v7_rescore.json`,
dossier du run, hors dépôt) :

| Catégorie | Brut parse/run/`vm_faithful` | Système parse/run/`vm_faithful` |
|---|---|---|
| composed_instructions | 7/5/0 | 7/5/0 |
| diagnostics | 4/2/0 | 5/2/0 |
| ordered_traces | 3/1/0 | 6/2/0 |
| state_conservation | 7/1/0 | 8/2/0 |
| write_fix_complete | 7/4/0 | 8/5/0 |
| **Total** | **28/13/0** | **34/16/0** |

`output_match` 0/40, `passed` 0/40, brut comme système.
`structural_compliance` : **2/19** brut et système (composed
2/3, le reste 0). Réparations : 12 tentées, 6 parse récupérés,
0 fidélité gagnée. Le score interne du run sur l'ancien
harnais affichait encore le faux positif 0148 (1/40) : en
corrigé il tombe à 0, **non revendiqué**, comme en v6.

Vs v6-greedy corrigé (33/18/0, structural 4/19) et v5-greedy
corrigé (34/23/0, structural 2/19) — décodage v7 T=0,2 choisi
sur validation, deltas non attribuables au seul modèle : le
pool équilibré **ne récupère pas** l'exécution (run brut 13,
sous v6 et v5), parse 28 en recul, structural 2/19. Écarts
agrégés bruts : sortie non conforme malgré exécution OK 13,
variantes 1, état non conforme 7/8, construction imposée
absente 17/19, échecs parse 12, échecs d'exécution après parse
15. Système : sortie 16, variantes 2, état 6/8, construction
17/19, parse 6, exécution 18.

### Six cas de couverture, à part

Générés au réglage choisi, hors des 40 IDs, présentés à part et
non fusionnés au score : `uvi-eval-v7-0002`, `-0132`, `-0092`,
`-0052`, `-0172`, `-0003`. Brut : parse 5/6, run 3/6,
`vm_faithful` 0/6, structural 1/2. Sorties par ID dans
`v7_rescore.json`.

Échantillons verbatim (mêmes prompts que v4/v5/v6, T=0,2) :
« nombres pairs de 1 à 10 » → `DEF QuimerVVV…` en boucle ;
`TriplerSignal` 14/9 → `DEF NoerSiguiserSaguer…` en boucle ;
état score=41 → `compas=41`, `trortaise=3`, `nom="Noratoe"`,
affichage `nom={nom} trer={trerw}`. Diagnostic honnête : ni la
parité court/long ni 3 époques de plus sur le checkpoint v6 ne
transfèrent à l'éval ; la validation synthétique saturée
(32/32, perte 0,0435) et l'éval (13/40 run, 0 fidèle) divergent
de plus en plus — sur-apprentissage des gabarits synthétiques /
capacité, pas un problème de mélange ni de décodage. Pistes à
trancher par Ylan : données synthétiques plus diverses et
moins gabarisées, capacité, ou arrêt de l'empilement
d'époques sur ce checkpoint. La porte d'Axel reste fermée.
Checkpoint local : `~/workspace/runs/track-b-v7-micro/`.

Tests : `tests/test_v7_run.py` + `tests/test_v7_ablation.py` +
`tests/test_v7_v5_greedy.py` **21 verts** ; suite complète
**1 536 passed, 1 skipped, 13 subtests** (188 s, venv OpenBLAS).
