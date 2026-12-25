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
- Graine de génération : 20261219 (déterministe).

## Contenu

`data/train_v7.jsonl` : 4000 exemples, un
enregistrement JSON par ligne : `id`, `category`, `subcategory`,
`grammar`, `messages` (system/user/assistant ; la réponse contient
un bloc ```uvi, sauf `explain_code` qui ajoute l'explication et la
sortie exacte), `expected_output`, `prompt_sha256`,
`code_sha256`, `expected_output_sha256`, `source`, `license`.

| Catégorie | Exemples |
| --- | ---: |
| write_program | 1200 |
| fix_bug | 800 |
| complete_function | 700 |
| explain_code | 600 |
| edit_proposal | 700 |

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

Limite : ce filtrage par empreintes exactes ne prouve pas une
séparation des familles de générateurs (programmes structurellement
identiques après neutralisation des noms/littéraux possibles des deux
côtés, revue Ylan PR #5). Réserver des familles entières pour toute
confirmation de généralisation.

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

Cela réécrit `data/train_v7.jsonl`,
`data/train_v7_manifest.json` et ce README. À graine égale, le
fichier JSONL régénéré est identique (empreinte dans le
manifeste). Le JSONL généré (8,3 Mo) n'est pas commité dans le
dépôt : le générateur déterministe + l'empreinte du manifeste
suffisent à le reproduire et à le vérifier byte pour byte.
