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
d'évaluation (`tasks_public.jsonl`,
200 tâches) ont été chargées et
tout candidat dont le `prompt_sha256` OU le
`expected_output_sha256` figurait dans le jeu d'évaluation a
été rejeté. L'empreinte de trace sert de proxy pour le code
de référence de l'évaluation, dont les réponses sont privées.
Résultat vérifié : recouvrement consignes = 0, recouvrement traces = 0.

Recouvrement avec le jeu v1 (4000 exemples, rapporté à titre d'information, non bloquant) : consignes = 16, traces = 2218, codes = 87.

## Régénérer

Depuis la racine du dépôt (le chemin du jeu d'évaluation public
est nécessaire pour la disjonction) :

```bash
python3 -m shion_data.synthetic \
    --eval-tasks ../UVI-eval-v7/eval_v7/tasks_public.jsonl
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

## Runs d'entraînement Micro (mesures honnêtes)

- `MICRO_BPE_RUN.md` : premier run PR #6 (v1, 4 000 exemples,
  128 000 jetons, éval PR #3 0/20, 0 parse valide).
- `MICRO_SCALE_RUN.md` : run « scale » (v2, 16 000 exemples,
  entraînement batché batch 4, 768 000 jetons, éval PR #3
  0/40 fidèles, 15/40 parse valide). Commande de reproduction
  dans le rapport ; checkpoint hors dépôt, jamais commité.
- `MICRO_CONDITIONING_RUN.md` : lot conditioning (données v3
  24 000 exemples contrastifs/copie/état/DEF-CALL, perte
  completion-only alignée sur l'inférence, décodage balayé sur
  validation synthétique, réparation système rapportée séparément).
  Parse-valide éval PR #3 15/40 → 35/40 brut (40/40 système),
  mais `vm_faithful` 0/40 : porte brouillon maintenue.
