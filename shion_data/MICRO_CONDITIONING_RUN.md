# Run Micro « conditioning » — completion-only + données v3 + décodage

Lot suivant PR #7 (scale : 15/40 parse-valide, 0/40 fidèle, diagnostic
régurgitation de gabarits). Objectif : premiers programmes fidèles sur
instructions jamais vues. **Résultat honnête : parse-valide 15/40 →
35/40 brut (40/40 avec réparation système), mais `vm_faithful` reste
0/40.** La porte d'Axel s'applique : toutes les PR restent en brouillon
jusqu'à validation Ylan **et** premiers scores `vm_faithful` positifs.
Shion reste désactivé par défaut.

> **Arbre reconstruit (revue Ylan PR #8, 18 déc. 2026)** : ce lot est
> réappliqué sur PR #7 validée `fe9524b` (reprise exacte, tokenizer
> synthétique propre, régénération épinglée). Les chiffres ci-dessous
> sont ceux du **run historique d'origine, non rejoués** sur l'arbre
> reconstruit ; aucun nouveau score modèle n'est revendiqué. La
> transition tous-jetons (checkpoint PR #7 finale) → completion-only
> est désormais une **phase explicitement déclarée**
> (`resume_mode="phase"`), distincte d'une reprise exacte ; la reprise
> exacte completion-only + bucketing persiste pool/ordre/curseur du
> sampler et épingle mode + séparation train/val (tests A/B coupures
> 6/7 et au-delà du premier pool, bit à bit).

## Audit d'alignement format entraînement / inférence / éval

- Le format de surface était aligné : entraînement `Q: …\nR: …\n\n`,
  inférence `engine.chat` termine le prompt par `Q: …\nR:` (sans espace
  final), le harnais d'éval passe l'instruction seule (le
  `system_prompt` public n'est pas transmis au backend Micro), donc
  exclure le system prompt de l'entraînement correspond au chemin réel.
- **Le désalignement était dans l'objectif et le fenêtrage** : le run
  PR #7 concaténait les enregistrements en un flux de jetons, tirait
  des fenêtres seq128 aléatoires (souvent au milieu d'un enregistrement
  ou à cheval sur deux), et calculait la perte sur les jetons du prompt
  autant que sur la réponse. Le modèle apprenait la continuation de
  gabarits, pas la complétion conditionnée par l'instruction. À seq128,
  4 702/16 000 enregistrements v2 dépassaient la fenêtre.
- Correctif : un enregistrement = une séquence, préfixe prompt jeton
  pour jeton identique à l'inférence (`[BOS] + "Q: …\nR:"`), complétion
  `" réponse\n\n" + [EOS]` encodée séparément (aucune fusion BPE ne
  traverse la frontière `R:`), perte **completion-only** (masque 0 sur
  prompt et padding), jamais de troncature (les trop longs sont écartés
  et comptés), seq_len 352 (max requis v3 : 341, 0 écarté), bucketing
  par longueur pour limiter le padding.
- Sémantique de perte masquée : moyenne par séquence sur ses jetons
  supervisés, puis moyenne sur le lot — le gradient batché égale la
  moyenne des gradients par enregistrement (équivalence testée), ce
  n'est **pas** la moyenne globale par jeton. La perte de validation
  completion-only n'est pas comparable à la perte tous-jetons 0,93 de
  PR #7.
- Bug trouvé et corrigé au passage : à la reprise d'un checkpoint, le
  planning LR restait collé au plancher (le compteur de pas de
  l'optimiseur dépassait la durée du nouveau segment). Le planning est
  maintenant relatif au segment, avec test de régression. La phase 1
  ci-dessous a tourné **avant** le correctif (LR constant 5e-05 au lieu
  du pic 5e-04 demandé) ; la phase 2 après.
- Encodage BPE réécrit en O(n log n) (tas + liste chaînée), sémantique
  identique à la boucle naïve historique (équivalence testée sur les
  fusions entraînées) : encoder les 24 000 enregistrements passe de
  ~15 min à ~10 s.

## Données v3 (synthétiques, vérifiées par exécution)

`shion_data/synthetic_v3.py`, graine 20261221, 24 000 exemples
(21 600 train / 2 400 val, split group-aware : les groupes contrastifs
ne sont jamais séparés), 46 sous-catégories, 0 rejet de vérification,
207 doublons retirés. JSONL non commité (régénération déterministe,
SHA-256 `07d1ba0f…` dans `data/train_v7_v3_manifest.json`).

| Catégorie | n | Cible |
|---|---:|---|
| contrastive | 6 000 | même squelette, une dimension changée (valeur seuil, étiquettes, nom de fonction, pas de boucle, tableau, mot/personne, opérateur, cible de mise à jour) ; 2 411 groupes (1 234 paires, 1 177 triplets) |
| value_copying | 4 800 | nombres/noms/mots/étiquettes copiés exactement, distracteurs et valeurs écrasées à ignorer |
| state_preservation_drills | 4 800 | état initial copié verbatim, une seule mise à jour, reste intact, format de sortie exact |
| def_call_consistency | 3 600 | nom de fonction venu de la seule instruction, appels ordonnés/multiples/récursifs/deux arguments |
| composed_instruction | 3 600 | boucle+filtre+compte+rapport et autres compositions ordonnées |
| diagnostics_repair | 1 200 | part volontairement faible (réparation maintenue sans diluer le signal) |

Disjonction éval PR #3 : **recouvrement consignes = 0, recouvrement
traces attendues = 0** (empreintes publiques, rejet à la génération).
**Séparation des familles de générateurs** (demande Ylan) : les
familles d'entraînement `train-v3/{catégorie}/{sous-catégorie}` sont
disjointes des familles d'éval (`composed_instructions`,
`state_conservation`, `ordered_traces`, `diagnostics`,
`write_fix_complete`) — gabarits, squelettes et formulations séparés,
les compétences se recouvrent par conception ; le fichier public
d'éval ne sert qu'au rejet par empreinte, en plus de la séparation.
Corpus historique jamais lu ni entraîné ; éval jamais entraîné.

## Entraînement (continuation du checkpoint PR #7, justifiée)

Le modèle PR #7 avait appris la grammaire de surface ; ce lot change
l'objectif, les données et le décodage, donc fine-tuning à LR réduit
avec les mêmes fusions BPE (vocab 2 048, SHA `e16c26f2…`), plutôt que
repartir de zéro. Micro RoPE+BPE, 19 667 328 paramètres, pur
NumPy/stdlib, venv OpenBLAS (NumPy 2.5.5). Budget par phase :
1 500 micro-lots batch 4 × seq ≤352 bucketée, accumulation 2
(750 pas d'optimiseur), 973 244 positions traitées (≥ 768 000 de
PR #7), 433 393 jetons supervisés (complétion seule), 6 000
enregistrements vus. Checkpoint hors dépôt, jamais commité.

| Phase | LR | Perte val completion-only | Éval brut (40) |
|---|---|---|---|
| PR #7 (référence) | — | 0,93 tous-jetons (non comparable) | 15/40 parse, 0/40 `vm_faithful` |
| Phase 1 (avant correctif LR) | 5e-05 constant (bug) | 4,892 → 0,737 | 37/40 parse, 0/40 `vm_faithful` |
| Phase 2 (après correctif) | pic 3e-04, warmup 25, cosinus | 0,737 → 0,420 | 35/40 parse, 0/40 `vm_faithful` |

## Décodage (sweep sur validation synthétique tenue à l'écart, jamais l'éval)

`shion/engine.py` : pénalité de répétition (style CTRL, jetons générés
seulement — les identifiants/littéraux de l'instruction restent
copiables), pénalité de fréquence, interdiction de n-gramme répété,
`temperature <= 0` = greedy strict. Défauts inchangés (échantillonnage
historique reproduit à graine égale, testé). Sweep de 8 réglages sur
24 exemples de validation synthétique : phase 1, tous 0/24 fidèles,
parse 18–23/24, choisi **greedy, rep 1.1** (23/24 parse) ; phase 2,
tous 0/24 fidèles et 24/24 parse sauf ngram=4 (17/24), choisi par
départage **T=0.2, top_p=0.9, rep=1** (réglage PR #7). Réparation
système : une seule tentative après échec de **parsing** uniquement
(le diagnostic du parseur est renvoyé, aucune sortie attendue ne fuite,
pas de best-of guidé par le score) ; score système rapporté séparément
du score brut, jamais fusionnés.

## Éval PR #3, sous-ensemble stratifié 40 (8/catégorie), phase 2

Terminologie Ylan : `vm_faithful` = VM sans trap, trace VM propre
conforme, état VM conforme ; il conditionne `passed` et est rapporté
**séparément** du parse-valide.

| Catégorie | Brut parse | Brut run | Brut `vm_faithful` | Système parse | Système `vm_faithful` |
|---|---:|---:|---:|---:|---:|
| composed_instructions | 8/8 | 8/8 | 0/8 | 8/8 | 0/8 |
| diagnostics | 6/8 | 5/8 | 0/8 | 8/8 | 0/8 |
| ordered_traces | 8/8 | 7/8 | 0/8 | 8/8 | 0/8 |
| state_conservation | 8/8 | 6/8 | 0/8 | 8/8 | 0/8 |
| write_fix_complete | 5/8 | 4/8 | 0/8 | 8/8 | 0/8 |
| **Total** | **35/40** | **30/40** | **0/40** | **40/40** (5 réparations) | **0/40** |

Phase 1 pour comparaison : brut 37/40 parse, 11/40 run, 0/40
`vm_faithful` ; système 38/40 parse (3 réparations), 0/40
`vm_faithful`. Aucune sortie exacte dans les deux phases.

## Échantillons verbatim (phase 2, décodage choisi)

Prompt : « Écris un programme UVI qui affiche les nombres pairs de 1 à 10. »

```uvi
@UVI
@SYNTAX INDENT
budget = 32 + 5
! "budget={budget}"
```

Prompt : fonction `TriplerSignal` ×3, appels 14 puis 9 → le modèle
produit une boucle `% 7` incrémentant `points` (non initialisé),
sans rapport avec l'instruction. Prompt état `score=41, vies=3,
nom="Nora"`, +6 à `score` → il invente `score = 29`, `mesure`,
`mot = "murmure"` et une fonction `CompterEtape`. Parse-valide,
exécutable, mais **pas conditionné** par l'instruction sur ces
prompts courts hors gabarit d'entraînement.

## Diagnostic

Le completion-only + données v3 ont fait passer la forme : parse
15/40 → 35–37/40, exécution 30/40 en phase 2, réparation système
40/40 parse. Le fond ne suit pas encore : `vm_faithful` 0/40, aucune
sortie exacte, conditionnement faible sur instructions courtes hors
des formulations d'entraînement (attracteurs de gabarits courts type
`x = a + b; ! "x={x}"`). Pistes pour le lot suivant, à valider avec
Ylan : formulations d'instruction beaucoup plus variées et courtes
dans les données, plus d'époques (12 000 enregistrements vus sur
21 600 en deux phases), et/ou capacité. Aucune conclusion de qualité
n'est tirée tant que `vm_faithful` reste à zéro.

## Reproduction

```bash
~/workspace/venvs/shion-openblas/bin/python -u -m shion_data.conditioning_run \
  --steps 1500 --seq-len 352 --batch-size 4 --grad-accum 2 \
  --lr 3e-4 --warmup-steps 25 --dataset-count 24000 --val-batches 128 \
  --merges shion_data/data/bpe_merges_synthetic.json \
  --resume <checkpoint PR #7>/training_state.npz \
  --out <hors dépôt> \
  --eval-tasks ../UVI-eval-v7/eval_v7/tasks_public.jsonl \
  --eval-answers <réponses privées PR #3> \
  --eval-harness-dir ../UVI-eval-v7 \
  --eval-per-category 8 --sweep-examples 24 --max-new-tokens 160
```

Durée mesurée par phase : ~5 034 s (données ~49 s, entraînement
~4 300 s, sweep ~537 s, éval ~139 s). Aucune dépense, aucun GPU,
aucune clé, `main` intact, rien de fusionné.
