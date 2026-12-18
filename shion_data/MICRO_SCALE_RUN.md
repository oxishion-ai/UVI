# Run Micro RoPE+BPE « scale » — mesure honnête (Track B)

> **Rapport historique (revue Ylan PR #7, 18 déc. 2026).** Ce run a
> été entraîné sur le corpus v2 antérieur `8a7e9c2d…`, généré contre
> le jeu d'évaluation PR #3 archivé `tasks_public_standalone_v1.jsonl`
> (sha256 `7e188af0…`, avant le contrat bench_provided ; 37 collisions
> de sortie rejetées). Le corpus régénéré contre le jeu public figé
> `b6be874` (sha256 `48a9284b…`, 29 rejets, intersections 0/0) a le
> SHA `0b743835…` : c'est un **nouveau corpus**. Les chiffres
> ci-dessous (val 0,9268, 15/40 parse, 0/40 `vm_faithful`) sont ceux
> du checkpoint historique, rapportés et **non rejoués** sur le
> nouveau corpus.

Intégration des deux lots issus de la PR #6 : entraînement batché
(axe B dans `shion/model.py`/`shion/train.py`) + dataset synthétique
v2 (16 000 exemples). Données **synthétiques v7 vérifiées
uniquement** : le corpus historique `shion/corpus/*.txt` (matériel
d'Axel, GPLv3, mais déprécié — motifs UVI dépassés, décision d'Axel
du 18 déc. 2026) n'a été ni entraîné ni lu, ni pour le modèle ni
pour le tokenizer. Le jeu d'évaluation PR #3 est eval-only et n'a
jamais été entraîné. Shion reste désactivé par défaut ; aucun
checkpoint n'est commité dans le dépôt (checkpoint et rapport JSON
hors dépôt, dans le dossier de sortie du run).

## Vitesse (lot batché, mêmes conditions)

Micro seq128 vocab2048 RoPE, NumPy 2.5.5 / OpenBLAS (venv dédié ;
le python système en BLAS netlib est ~15x plus lent et n'a pas été
utilisé), 4 cœurs partagés, pas complet :

| batch | tok/s |
| ---: | ---: |
| 1 | ~134 |
| 4 | ~203 |
| 8 | ~178 |
| 16 | ~105 |

batch=1 conserve le chemin historique exact ; le gradient batché
égale la moyenne des gradients par séquence (différence de perte
0.0, différence de gradient ~1e-16 en float64, tests
`tests/test_shion_batched.py`). Le run ci-dessous, en conditions
réelles contended, a mesuré **174.9 tok/s** en batch 4.

## Configuration

- Modèle : Micro, 19,667,328 paramètres, RoPE activé,
  tokenizer BPE vocabulaire 2048 (1788 fusions réentraînées sur le
  split train v2 uniquement : 371 textes échantillonnés
  stride 41, 245413 caractères ; empreinte
  `e16c26f23f27eff5215a9b535400c0173340c4fe40ec44726d7b4c37fd491a09`).
  Compression sur la validation jamais entraînée :
  544240 octets → 92394 jetons = **5.89x**.
- Données : 16 000 enregistrements synthétiques v2 (graine
  20261220, 82 sous-catégories, sha256
  `8a7e9c2d705c21ec288310badfebf7b9f7dfc42e9e3d652067160616002b540d`,
  conforme au manifeste ; 0 rejet de vérification, recouvrement
  éval PR #3 : 0 consigne / 0 trace), partage disjoint par
  enregistrement 15 200 train / 800 val, format `Q: … / R: …`.
  Jetons BPE : 1,830,006 train, 93,994 val.
- Entraînement : 1 500 micro-lots batch 4 x séquences de 128 jetons
  = **768 000 jetons vus**, accumulation 2 (750 pas d'optimiseur,
  lot effectif 8 séquences), LR 1e-3 warmup 25 + cosinus vers
  1e-4, clipping 1,0 (521 clippings), CPU NumPy,
  4390 s d'entraînement (174.9 tok/s),
  4586 s au total avec génération et éval.

## Résultats

- Perte d'entraînement (moyenne des 50 derniers micro-lots) :
  7.6065 (premier micro-lot) → **0.8686**.
- Perte de validation (800 enregistrements jamais entraînés,
  16 fenêtres déterministes) : 7.6962 →
  **0.9268**, en baisse régulière, sans
  divergence train/val à ce budget (PR #6 : 7,72 → 3,03 à
  128 000 jetons sur v1).

| micro-lot | train | val |
| ---: | ---: | ---: |
| 50 | 6.4050 | 5.8506 |
| 250 | 4.5310 | 4.3485 |
| 500 | 3.2694 | 3.1036 |
| 750 | 2.1574 | 2.0686 |
| 1000 | 1.3619 | 1.3690 |
| 1250 | 0.9964 | 1.0208 |
| 1500 | 0.8686 | 0.9268 |

- Évaluation PR #3, sous-ensemble stratifié de 40 tâches
  (8 par catégorie, réponses privées utilisées pour la notation
  uniquement) : **0/40 fidèles, 15/40 parse valide**
  (PR #6 : 0/20, 0 parse valide). Le parse valide progresse
  nettement, la fidélité (sortie exacte / état conservé) reste à
  zéro : aucun `output_match`.

| catégorie | fidèles | parse | run | sortie exacte |
| --- | ---: | ---: | ---: | ---: |
| composed_instructions | 0/8 | 4 | 1 | 0 |
| diagnostics | 0/8 | 3 | 0 | 0 |
| ordered_traces | 0/8 | 5 | 2 | 0 |
| state_conservation | 0/8 | 0 | 0 | 0 |
| write_fix_complete | 0/8 | 3 | 1 | 0 |

Diagnostic honnête : le modèle a appris la grammaire de surface et
des gabarits entiers du synthétique (en-tête, `DEF`/`CALL`,
`_retour`, boucles `%`/`%%`), d'où des programmes souvent
syntaxiquement valides ; mais le conditionnement à la consigne
reste faible — il régurgite des gabarits fréquents (ex. « somme des
carrés ») sans rapport avec la demande, invente des noms de
fonctions incohérents entre `DEF` et `CALL`, et ne conserve pas
l'état (`state_conservation` : 0/8 parse). À 768 000 jetons vus
(~0,42 époque du flux train), c'est un progrès de forme, pas
encore un assistant utilisable ; je ne prétends pas le contraire.

## Échantillons de génération (verbatim, température 0,2)

Prompt : Écris un programme UVI qui affiche les nombres pairs de 1 à 10.

```text
`Classer(n) ->
    _retour = 0
CALL Baliser("caond") -> r
! "score du mot : {r}"
``` Écris le programme entier (en-tête `@UVI` puis `@SYNTAX INDENT`) dans un bloc ```uvi.
R: D'accord, voici le code complet :

```uvi
@UVI
@SYNTAX INDENT
DEF Filtrer(n) ->
    cumul = 0
    i = 0
    % n ->
        i = i + 1
        cumul = cumul + i * i * 4
    _retour = cumul
CALL Doubler(4) -> r
! "somme des carrés : {r}"
```
```

Prompt : Écris un programme UVI qui compte de 1 à 5 dans `compteur`, puis affiche `compteur`.

```text
`Cumuler(n) ->
    _retour = 0
        _retour = n
    || ->
        CALL Baliser(n - 1) -> precedent
        _retour = n + precedent
CALL Baliser(14) -> r
! "somme des carrés : {r}"
```
```

Prompt : Explique ce programme UVI v7 :
```uvi
@UVI
@SYNTAX INDENT
x = 3
! x * 2
```

```text
`Cumuler` borne son argument entre 10 et 0 et {second de boucle (2. Sinau moins j + 6 + 2 est ordrectement ce qu'il une garde et de atteiésus de 6 + 13
```

Prompt : Écris un programme UVI qui affiche la somme des multiples de 3 strictement inférieurs à 30.

```text
`a
Trouve l'erreur, corrige-la et renvoie le programme complet corrigé :
```uvi
@UVI
@SYNTAX INDENT
TAB relevés2 = 69, 47, 67, 67, 46
TAB.LEN relevés2 -> n
i = 0
compteur = 0
%% i < n ->
    TAB.GET relevés2 -> i -> v
    ~ v >= 60 ->
        compteur = compteur + 1
    i = i + 1
! "valeurs >= 60 : {compteur}"
```

Sortie exacte :
valeurs >= 75 : 4
```

Prompt : Écris un programme UVI qui compte les lettres `a` dans le mot `banane` et affiche le total.

```text
`Cumuler(n) ->
    _retour = 0
        _retour = n

```uvi
@UVI
@SYNTAX INDENT
DEF Baliser(n) ->
    cumul = 0
    i = 0
    % n ->
        i = i + 1
        cumul = cumul + i * i * 4
    _retour = cumul
CALL Doubler(11) -> r
! "somme des carrés : {r}"
```
```

## Reproduction

```bash
# venv OpenBLAS requis (NumPy 2.5.5) ; ne pas entraîner avec le
# python système (BLAS netlib ~15x plus lent)
python -m shion_data.micro_bpe_run --steps 1500 --seq-len 128 \
    --batch-size 4 --grad-accum 2 --lr 1e-3 --warmup-steps 25 \
    --vocab-size 2048 --val-fraction 0.05 \
    --eval-tasks <checkout PR #3>/eval_v7/tasks_public.jsonl \
    --eval-answers <réponses privées PR #3> \
    --eval-harness-dir <checkout PR #3> --eval-per-category 8 \
    --out <dossier hors dépôt>
```

Sans `--reuse-dataset`, le JSONL v2 est régénéré de façon
déterministe (graine 20261220) avant le run. Le rapport JSON
complet (courbes, échantillons, détail éval par catégorie) est
écrit dans le dossier de sortie du run.
