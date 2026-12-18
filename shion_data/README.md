# shion_data — données synthétiques d'entraînement UVI v7

**TRAINING-ONLY.** Ce jeu sert à entraîner Shion (Track B). Il ne
doit jamais servir d'évaluation : le jeu d'évaluation v7 (PR #3,
`eval_v7/`) est eval-only et strictement disjoint de celui-ci
(voir « Disjonction » ci-dessous). Ne pas mélanger les deux.

## Provenance et licence

- 100 % synthétique : gabarits paramétrés de `synthetic.py`,
  aucune donnée externe, aucune sortie de modèle propriétaire.
- Licence : GPL-3.0, celle du dépôt.
- Grammaire : UVI v7 indentée (`@UVI` / `@SYNTAX INDENT`, blocs
  de quatre espaces), moteur de référence commit
  `0eaa05354ddd0c9e5468069829239da1c79537aa`.
- Graine de génération : 20261220 (déterministe ;
  la v1 du générateur utilisait 20261219 pour 4 000 exemples).
- Générateur : `synthetic.py` v2, 82 sous-catégories (formes composées : boucles imbriquées, accumulateurs et
  compteurs filtrés, fonctions à garde / plusieurs paramètres /
  récursives, tableaux construits et filtrés, chaînes scannées
  et jointes, conditions composées).

## Contenu

`data/train_v7.jsonl` : 16000 exemples, un
enregistrement JSON par ligne : `id`, `category`, `subcategory`,
`grammar`, `messages` (system/user/assistant ; la réponse contient
un bloc ```uvi, sauf `explain_code` qui ajoute l'explication et la
sortie exacte), `expected_output`, `prompt_sha256`,
`code_sha256`, `expected_output_sha256`, `generator_version`,
`source`, `license`.

| Catégorie | Exemples |
| --- | ---: |
| write_program | 4800 |
| fix_bug | 3200 |
| complete_function | 2800 |
| explain_code | 2400 |
| edit_proposal | 2800 |

- `write_program` : écrire un programme complet depuis une consigne.
- `fix_bug` : corriger un programme fautif (le code cassé échoue
  ou produit une autre sortie, contrôlé à la génération).
- `complete_function` : compléter une fonction marquée TODO.
- `explain_code` : expliquer un programme et donner sa sortie exacte.
- `edit_proposal` : appliquer une modification demandée en
  conservant les autres lignes telles quelles.

## Vérification

Chaque exemple accepté est vérifié par exécution avec le moteur
v7 courant : parse sans nœud inconnu, sortie du tree-walker =
sortie de la VM bytecode = trace attendue calculée
indépendamment en Python. Les candidats qui échouent sont
rejetés et comptés dans `data/train_v7_manifest.json`, jamais
corrigés en silence. Déduplication par empreinte de consigne et
par empreinte de code.

## Disjonction vis-à-vis de l'évaluation (PR #3)

À la génération, les empreintes publiques du jeu
d'évaluation (`eval_digests.json`,
200 tâches) ont été chargées et
tout candidat dont le `prompt_sha256` OU le
`expected_output_sha256` figurait dans le jeu d'évaluation a
été rejeté. L'empreinte de trace sert de proxy pour le code
de référence de l'évaluation, dont les réponses sont privées.
Résultat vérifié : recouvrement consignes = 0, recouvrement traces = 0.

Corpus historique remplacé : le run Micro « scale » (checkpoint hors dépôt, 15/40 parse, 0/40 `vm_faithful` rapportés, non rejoués) a été entraîné sur un corpus v2 antérieur (sha256 `8a7e9c2d705c21ec288310badfebf7b9f7dfc42e9e3d652067160616002b540d`), généré contre le jeu d'évaluation PR #3 archivé `tasks_public_standalone_v1.jsonl` (sha256 `7e188af0…`, avant le contrat bench_provided ; 37 collisions de sortie rejetées, contre 29 contre le jeu figé `b6be874`). Le corpus ci-dessus, régénéré contre le jeu figé, est un nouveau corpus : les chiffres historiques ne s'y appliquent pas.

Limite honnête : ce filtrage par empreintes exactes rejette les
recouvrements identiques (consigne/trace), mais ne prouve pas une
séparation sémantique — un scénario quasi identique avec d'autres
valeurs passerait. Des familles de générateurs/scénarios entières
doivent être réservées (jamais entraînées) pour confirmer la
généralisation sur un jeu inédit.

## Régénérer

Depuis la racine du dépôt (les empreintes publiques d'évaluation
commitées dans `data/eval_digests.json` sont utilisées par défaut ;
`--eval-tasks <tasks_public.jsonl>` relit la PR #3 directement) :

```bash
python3 -m shion_data.synthetic
```

`--seed N` change la graine, `--count N` met les quotas des
cinq catégories à l'échelle proportionnellement (défaut :
16000 exemples), `--v1-jsonl CHEMIN` mesure
le recouvrement avec un JSONL v1 existant.

Cela réécrit `data/train_v7.jsonl`,
`data/train_v7_manifest.json` et ce README. À graine égale, le
fichier JSONL régénéré est identique (empreinte SHA-256 dans le
manifeste). Le JSONL généré (34.9 Mo) n'est pas commité dans le
dépôt : le générateur déterministe + l'empreinte du manifeste
suffisent à le reproduire et à le vérifier byte pour byte.

Régénération obligatoire avant `pytest` : `python3 -m shion_data.check_regeneration` régénère, vérifie l'empreinte contre le manifeste et installe le JSONL ; le test manifeste de la suite exige sa présence (pas d'ignoré sur copie fraîche).

## Runs d'entraînement Micro (mesures honnêtes)

- `MICRO_BPE_RUN.md` : premier run PR #6 (v1, 4 000 exemples,
  128 000 jetons, éval PR #3 0/20, 0 parse valide).
- `MICRO_SCALE_RUN.md` : run « scale » historique (corpus v2 antérieur
  `8a7e9c2d…`, entraînement batché batch 4, 768 000 jetons, éval PR #3
  0/40 fidèles, 15/40 parse valide, non rejoués sur le corpus régénéré
  ci-dessus). Commande de reproduction dans le rapport ; checkpoint
  hors dépôt, jamais commité.
- `MICRO_CONDITIONING_RUN.md` : lot conditioning (données v3
  24 000 exemples contrastifs/copie/état/DEF-CALL, perte
  completion-only alignée sur l'inférence, décodage balayé sur
  validation synthétique, réparation système rapportée séparément).
  Parse-valide éval PR #3 35/40 brut (40/40 système), mais
  `vm_faithful` 0/40 : porte brouillon maintenue. Chiffres
  historiques du run d'origine, non rejoués sur l'arbre reconstruit
  (revue Ylan PR #8).
