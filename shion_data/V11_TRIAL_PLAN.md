# Essai borné v11 — plan publié avant lancement (Ylan 7869807020)

Aucun entraînement n'a été lancé. Ylan relit ce plan avant tout run.
Panel dev v10 (manifeste `71f36896…`), critères préenregistrés
(y compris les 30 noms imposés) et banc figé : **inchangés**.
Comptes et empreintes publiés, ni réponses ni poids.

## Un seul essai borné

- Continuation du checkpoint v5 (phase déclarée), CPU uniquement.
- Pool **3 000** exemples synthétiques vérifiés par exécution
  (tree-walker + VM, trace exacte), corpus historique jamais lu,
  panel/éval jamais entraînés.
- Split **train 2 700 / val 300 par groupe entier**.
- **2 époques** complètes sans remise, lot 4, accumulation 2,
  seq_len 384 : **1 350 micro-pas, 675 pas d'optimiseur,
  5 400 enregistrements vus**, LR pic 2e-04.
- 0 exemple écarté à seq_len=384 exigé (dry-run : max requis 357).
- Un seul run : aucun réajustement après mesure dev sans nouveau
  plan relu par Ylan. Mesure candidat uniquement via l'évaluateur
  épinglé sur le manifeste panel ; porte stricte préenregistrée
  (intersection VM+structure ≥4 et > baseline 0, fidélité/
  structure/nom imposé/parse/run ≥ baseline 0/16/0/71/45) avant
  toute ouverture du figé.

## Effectifs et proportions fixés

| Catégorie | Effectif | Part |
|---|---:|---:|
| state_variation_loop | 600 | 20 % |
| threshold_variation_def | 600 | 20 % |
| diagnostic_alt | 450 | 15 % |
| nested_state_label_alt | 450 | 15 % |
| trace_order_alt | 450 | 15 % |
| def_loop_state_alt | 450 | 15 % |

## Séparation par gabarits et groupes

Changer noms et nombres ne suffit pas : les 6 gabarits de
programmes `train-v11/*` (× 3 variantes de formulation) sont
structurellement distincts des 6 familles du panel `dev-v10/*`
(descendant + accumulateur soustractif ; DEF à trois branches
imbriquées et trois appels sous/égal/dessus ; défaut unique dans
une boucle ; imbrication + condition intérieure + libellé par tour
externe ; paires avant/après ; WHILE dans DEF à deux appels).

Contrôles du dry-run, tous à zéro collision contre le panel :
signatures **normalisées** du code et de la consigne (identifiants,
nombres et chaînes effacés — deux programmes ne différant que par
noms/nombres ont la même signature), collisions exactes
consigne/code/trace/groupe, et empreintes éval épinglées
(200 tâches). Split par groupe entier : aucun groupe des deux
côtés.

## Variations d'entrées (état et seuil)

- `state_variation_loop` : 300 paires, même gabarit et même
  groupe, entrée initiale variée (fond de réserve, départ).
- `threshold_variation_def` : 300 paires, seuil varié, appels
  sous / **à égalité** / au-dessus des seuils.

Les paires sont acceptées ou rejetées entières et restent dans le
même côté du split.

## Dry-run (comptes et empreintes, `data/v11_trial_plan_manifest.json`)

- Tentatives 3 094, acceptés 3 000, **0 rejet de vérification**,
  94 doublons internes écartés, 0 rejet éval/panel/normalisé.
- Groupes : 2 400 (train 2 160, val 240).
- Tokens BPE (fusions v5) : max requis 357 ≤ 384, 0 écarté.
- Empreintes agrégées du pool (SHA-256 des listes triées) :
  consignes `7301824b…`, codes `df743d1c…`, traces `8c75e40f…`,
  code normalisé `08dbcf70…`, consigne normalisée `b4582858…`
  (valeurs complètes dans le manifeste commité).

Régénération : `python -m shion_data.synthetic_v11_trial`
(graines figées dans le plan). Rien fusionné, Shion désactivé,
rejeu v8 toujours en attente côté porte d'Axel.
