# Run Micro v6 — transfert longueur/composition + rejeu v5, 3 époques complètes

Contexte : le run v5 (PR #10, banc gelé `6df1784`, rescorage
`b6be874` référence Ylan 7853782208) parse 36/40, exécute 32/40,
`vm_faithful` 0/40, `structural_compliance` 5/19, validation
synthétique 14/24 fidèles. La copie exacte courte est acquise mais
ne transfère pas aux consignes longues composées. La v6 noie les
mêmes exercices dans des consignes longues multi-étapes proches du
format d'éval, sans entraîner sur l'éval.

## Données v6 (`shion_data/synthetic_v6.py`)

12 000 exemples par défaut (graine 20261224), consignes longues
(médiane 369 caractères, min 230, max 545, 71 % une ligne — les
autres portent un bloc d'état), 18 sous-catégories, familles
`train-v6/…` disjointes des familles d'éval, chaque exemple vérifié
par exécution (parse, tree-walker == VM == trace indépendante),
corpus historique jamais lu/entraîné, éval jamais entraînée,
recouvrement consignes/traces avec l'éval = 0/0 (empreintes du banc
gelé uniquement) :

- `long_state_composed` (3 000) : état d'entrée conservé tel quel,
  modification nommée, boucle/seuil/deux modifications, format exact.
- `long_def_call_composed` (3 000) : fonction au nom imposé
  `n * k + c`, deux appels, appels en boucle, verdict sur seuil,
  deux arguments, étiquettes exactes.
- `long_loop_composed` (2 400) : bornes exactes, trace + somme,
  comptage sur seuil, compte à rebours étiqueté, accumulation.
- `long_list_composed` (1 800) : tableau donné, ajouts exacts,
  taille/premier/dernier/somme, état + ajout.
- `long_minimal_pair` (1 800) : paires minimales en consigne longue,
  un seul nombre, nom ou seuil diffère ; groupes atomiques de 2.

Génération par défaut : 12 000 acceptés, 0 rejet de vérification,
11 doublons retirés, SHA-256 du JSONL (non commité) dans
`data/train_v7_v6_manifest.json` :
`599f451c029c26cc33d238063dd7ca53b3c98ee2571c1bc2c342a67c1100674b`.

## Design du run (`shion_data/v6_run.py`)

- Pool curé 6 000 : v6 4 500 + rejeu v5 1 500 (v6 générée en
  excluant les empreintes consigne/code du rejeu ; dédup croisée 0).
  Split group-aware par version : train 5 400 / val 600.
- `seq_len` mesuré : 272 (médiane BPE 176, max requis 302) ;
  5 368 train gardés, 32 écartés comptés jamais tronqués ; val 597/600.
- **3 époques complètes** : 4 026 micro-lots batch 4, accumulation 2,
  16 104 enregistrements vus, ~1 280 964 jetons supervisés vus,
  completion-only, échantillonnage par époques sans remise.
- Continuation du checkpoint v5 (pas 12 540, Micro RoPE+BPE
  19 667 328 paramètres, mêmes fusions), LR pic 3e-04, warmup 50,
  cosinus vers 0,1 × pic, pur NumPy/stdlib, venv OpenBLAS, CPU.
- Base de branche : tête v5 `1cdff88` telle quelle ; la pile PR est
  en reconstruction/validation par Ylan (#8 validée, #9 validée,
  #10 reconstruite `af33ea5`), un restack de cette branche sur la
  #10 reconstruite sera probablement nécessaire — les fichiers v6
  sont additifs (aucun fichier existant modifié).

Tests : `tests/test_synthetic_v6.py` + `tests/test_v6_run.py` +
`tests/test_v6_rescore.py` 26 verts ; suite complète **1 515 passed,
1 skipped, 13 subtests** (190 s, venv OpenBLAS).

## Résultats

Entraînement terminé au pas absolu 16 566, en segments repris après
deux redémarrages runtime (dits tels quels, pas un cosinus
ininterrompu) : segment 1 : 12 540→13 290 (750 micro-lots, LR
3e-04 warmup 50 cosinus) ; segment 2 : 13 290→15 790 (2 500
micro-lots, LR relancé 2,7e-04 sans warmup, cosinus) ; segment 3 :
15 790→16 566 (776 micro-lots, LR relancé 5e-05, cosinus). Total
durable : 4 026 micro-lots = 16 104 enregistrements vus = 3 époques
sur les 5 368 gardés (frontières de segments remélangent les
permutations).

- Perte validation completion-only : 2,0033 (départ, distribution
  v6+v5 nouvelle) → 0,1651 (13 040) → 0,0870 (13 790) → 0,0750
  (14 290) → 0,0629 (14 790) → 0,0521 (15 290) → 0,0485 (15 790)
  → 0,0469 (16 290) → **0,0464** finale (16 566). Distributions
  différentes de v5 (0,0951) : indicatif, pas une comparaison directe.
- Sweep décodage sur validation synthétique (n=32, jamais l'éval) :
  choisi **greedy** (rep=1), **fidèles 20/32**, parse 32/32
  (v5 : 14/24 au meilleur réglage, n différent).

### Éval : mêmes 40 IDs historiques, protocole Ylan 7853782208

Mesure d'abord sur les mêmes 40 IDs que le rescorage v5, brut et
réparé séparés, sorties sauvegardées par ID (`eval.details` du
rapport local, `v6_rescore.json` du rescorage). Rescorage des
sorties sauvegardées avec le harnais `b6be874`
(`shion_data/v6_rescore.py`) : parse/run/output_match/vm_faithful
identiques à la mesure banc gelé, seul l'indicateur structurel
s'ajoute.

| Catégorie | Brut parse/run/vm_faithful | Système parse/run/vm_faithful |
|---|---|---|
| composed_instructions | 6/5/0 | 7/5/0 |
| diagnostics | 5/3/1 | 6/4/1 |
| ordered_traces | 6/5/0 | 8/7/0 |
| state_conservation | 8/2/0 | 8/2/0 |
| write_fix_complete | 8/3/0 | 8/3/0 |
| **Total** | **33/18/1** | **37/21/1** |

`output_match` 0/40, `passed` 0/40, brut comme système.
`structural_compliance` : **4/19** brut et système (v5 : 5/19) —
composed 2/3, diagnostics 2/2, ordered_traces 0/6,
state_conservation 0/4, write_fix_complete 0/4. Réparations :
7 tentées, 4 parse récupérés, 0 fidélité gagnée.

**Arbitrage Ylan (revue PR #11, 18 déc. 2026) : le 1/40 ne compte
pas.** Faux positif reproduit ; le banc corrigé exige une preuve
explicite de fin d'exécution VM (`vm_completed`, PR #3) et ce
candidat y passe à `vm_faithful` faux, tandis qu'un script valide
réellement silencieux reste vrai. Le lanceur v6 a en outre repris
les garde-fous du lanceur #10 validé (filtre d'évaluation épinglé
SHA + 200 même avec `--skip-eval`, SHA BPE lu sous `config`,
`--resume-mode` explicite, plan lot partiel borné). Rescorage v5
et v6 sur le même banc corrigé avant toute comparaison.

**Le `vm_faithful` 1/40 n'est pas revendiqué comme premier score
positif** : c'est `uvi-eval-v7-0148` (diagnostics,
`inline_block_body`), un programme qui ne parse pas
(`BLOCK_HEADER_UNKNOWN`), ne s'exécute pas, `output_match` faux,
`repair_passed` faux, `passed` faux — mais `vm_output_match` vrai
(trace VM vide conforme à la sortie attendue vide) et
`diagnostic_verified` vrai, d'où `vm_faithful` vrai dans le
harnais. À Ylan de dire si ce cas compte ; en l'état, aucun
programme correct n'a été produit, et la porte d'Axel (validation
Ylan **et** premiers `vm_faithful` positifs) reste fermée.

Vs v5 (mêmes 40 IDs, décodage choisi sur validation synthétique
dans les deux cas, greedy ici contre T=0,2 en v5 — deltas non
attribuables au seul modèle) : parse brut 36→33, **run brut
32→18**, structural 5/19→4/19, `vm_faithful` 0→1 (cas ci-dessus),
`passed` 0→0. Le transfert long a donc **dégradé** l'exécution sur
l'éval malgré une validation synthétique longue forte (20/32) :
sur-apprentissage du format long synthétique / oubli partiel du
court, ou effet du décodage greedy — à trancher par Ylan.

Écarts agrégés (brut, protocole Ylan) : sortie non conforme malgré
exécution OK 18, variantes de sortie 0, état non conforme 8/8
tâches d'état vérifiées, construction imposée absente 15/19,
échecs parse 7, échecs d'exécution après parse 15. Système :
sortie 21, état 8/8, construction 15/19, parse 3, exécution 16.

### Six cas de couverture, à part

Générés après coup au réglage choisi, hors des 40 IDs, présentés à
part et non fusionnés au score : `uvi-eval-v7-0002`, `-0132`,
`-0092`, `-0052`, `-0172`, `-0003`. Brut : parse 5/6, run 3/6,
`vm_faithful` 0/6, structural 1/2. Sorties par ID dans
`v6_rescore.json` (dossier du run, hors dépôt).

Échantillons verbatim (mêmes prompts que v4/v5, greedy) : les
prompts courts hors gabarit restent faibles — « nombres pairs de 1
à 10 » → fonction inventée `UsinerRessort` appelée avec 1 ;
`TriplerSignal` 14/9 → `UsinerSemelle` définie, `compterSemelle(14)`
affiché, un seul appel ; état score=41 → `compas=41`, `vioise=3`,
`nom="Noramble"`, boucle ajoutant 6 quatre fois. Diagnostic : la
distribution longue synthétique est apprise (val 0,0464, sweep
20/32) mais ne transfère toujours pas à l'éval, et le run éval
recule. Pistes : mélanger court et long à parité (rejeu v5 plus
lourd), décodage non greedy forcé pour comparer, ou capacité. La
porte d'Axel reste fermée. Shion désactivé par défaut, `main`
intact, aucun merge, aucun checkpoint commité (checkpoint local :
`~/workspace/runs/track-b-v6-micro/`).
