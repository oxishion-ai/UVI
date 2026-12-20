# Audit des diagnostics UVI de la PR nº 13

**Priorité avant la prochaine mesure** — Faire varier chaque paramètre des
boucles et vérifier que chaque résultat affiché provient de l’appel demandé.
Ces deux contrôles permettent de distinguer des programmes qui obtiennent
aujourd’hui le même score malgré des comportements différents.

Base de la [PR nº 13](https://github.com/oxishion-ai/UVI/pull/13) examinée le 20 décembre 2026,
[`9568c58`](https://github.com/oxishion-ai/UVI/commit/9568c58d0f1de150d0970a912f04c333bde2e637).
Ce rapport complète le [premier audit de la destination `aire`](TRIPLET_CALL_AUDIT.md).

## 1. La vérification des boucles laisse passer des paramètres ignorés

Dans les [six exercices de boucles](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/loop_failure_diagnostic_panel.py#L147-L236),
les deux exemples et [l’appel de contrôle](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/qwen_micro_comparison_evaluator.py#L431-L455)
font varier le premier argument. Les autres gardent la même valeur dans
chaque exercice. Pour chaque paramètre constant, le test remplace sa lecture
dans le corps de la fonction par sa valeur initiale. La signature, les
appels et les autres instructions restent en place.

**Les neuf variantes obtiennent la conformité complète.** Pour chacune,
cinq nouveaux appels augmentent le seul paramètre étudié de 1 à 5 par
rapport à l’appel de contrôle. Un calcul Python indépendant donne le résultat
attendu. L’interpréteur UVI et la VM s’accordent sur toutes les exécutions.

| Paramètre remplacé | Variantes acceptées | Références correctes sur les nouveaux appels | Réponses erronées des variantes |
|---|---:|---:|---:|
| `retrait` | 3/3 | 15/15 | 15/15 |
| `passages` | 3/3 | 15/15 | 12/15 |
| `plafond` | 3/3 | 15/15 | 12/15 |
| **Total** | **9/9** | **45/45** | **39/45** |

Chaque variante échoue au moins une fois. Ajouter 5 à `passages` ne révèle
aucune des trois erreurs de cette famille, car le résultat attendu se répète.
Ajouter 3 révèle les neuf erreurs sur ce lot. Ce dernier constat vient de
l’exploration des cinq écarts et demande confirmation sur un autre lot.

**Correction proposée.** Lors de la génération du prochain manifeste,
choisir pour chaque paramètre une seconde valeur qui change effectivement
le résultat attendu, les autres valeurs restant fixes. Conserver ces contrôles
avant la mesure et les exécuter sur le code déjà produit. Ils ne nécessitent
aucune requête supplémentaire au modèle.

## 2. Un affichage correct peut masquer un mauvais appel

Dans [`score_triplet`](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/triplet_diagnostic_panel.py#L617-L635),
une destination est considérée comme affichée si son nom apparaît parmi
les affichages du programme. Comme les deux appels réutilisent `aire`,
le deuxième affichage peut satisfaire les deux vérifications.

| Transformation sur les six cas à compléter | Conformité actuelle | Avec contrôle de chaque paire appel et affichage |
|---|---:|---:|
| Espaces supplémentaires à l’affichage | 6/6 | 6/6 |
| Mauvais arguments au premier appel | 0/6 | 0/6 |
| Même erreur, première sortie écrite en dur | **6/6** | **0/6** |
| Premier affichage écrit en dur, appels corrects | 6/6 | 0/6 |

Le test apparié isole l’effet du premier affichage. La variable s’appelle
toujours `aire`. Le contrôle du nom proposé dans le premier audit ne suffit
donc pas. Le témoin expérimental `direct_prints` exige deux séquences
directes appel puis affichage et conserve les douze références. Cette règle
stricte sert à ce lot précis. Pour accepter d’autres implémentations valides,
vérifier les arguments et suivre chaque résultat jusqu’à son affichage avant
réaffectation. Préciser dans le protocole si des appels supplémentaires
sont autorisés.

## 3. La conservation du squelette ne garantit pas l’isolation du composant

Les [parties fournies](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/triplet_diagnostic_panel.py#L500-L529)
restent inchangées dans les trois expériences. Chaque modification se fait
dans l’espace laissé libre. Dans chaque famille, les trois variantes passent
`provided_parts_preserved`, `component_diagnostic` et `full_compliance`.

| Famille | Comportement accepté | Contrôle à envisager |
|---|---|---|
| `assignment_only` | Une écriture dans `_retour` précède celle déjà fournie. | Identifier les écritures hors du composant demandé. |
| `retour_only` | Le code modifie la variable intermédiaire et compense cette modification au retour. | Interdire la réaffectation des valeurs fournies dans cette zone. |
| `triplet_combined` | Une variable inutilisée suffit, le retour refait tout le calcul. | Vérifier que la valeur intermédiaire contribue au résultat. |

Ces observations limitent l’interprétation du diagnostic. Si le but est
d’isoler chaque compétence, classer les solutions qui mêlent plusieurs
composants à part avant de conclure à un défaut de composition.

## 4. Le format du bloc influence le résultat avant l’analyse UVI

Le [lecteur de blocs](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/dev_evaluator.py#L27-L29) attend la balise
minuscule suivie d’un saut de ligne LF et prend la première correspondance.

| Présentation du même programme | Boucles conformes | Triplet conforme |
|---|---:|---:|
| Bloc de référence | 6/6 | 12/12 |
| Bloc avec fins de ligne Windows (CRLF) | 0/6 | 0/12 |
| Code sans délimiteurs avec CRLF | 6/6 | 12/12 |
| Balise en majuscules | 0/6 | 0/12 |
| Deux blocs identiques | 6/6 | 12/12 |
| Réponse vide | 0/6 | 0/12 |

La conversion CRLF vers LF rétablit les 18 références. Les deux blocs
identiques sont acceptés malgré la consigne de programme unique.
Garder le résultat brut et un diagnostic de format séparé. Fixer la politique
sur la casse, les fins de ligne et les blocs multiples avant toute évolution
du score. Rien ici ne permet d’attribuer les échecs historiques à ce problème.

## 5. Journal à blanc et contrôle du manifeste

Le [chargeur utilisé par la commande](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/loop_failure_diagnostic_dry_run.py#L53-L75)
refuse les quatre copies incohérentes du manifeste. Le chemin normal
reproduit les 12 entrées factices dans l’ordre prévu, avec les empreintes
attendues, sans score. L’écriture exclusive protège un journal existant.

| Incohérence introduite sur une copie temporaire | Chargeur | [Appel direct de `run_dry_run`](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/loop_failure_diagnostic_dry_run.py#L144-L164) |
|---|---|---|
| Empreinte globale modifiée | Refus | 12 appels factices |
| Empreinte du protocole modifiée | Refus | 12 appels factices |
| Empreinte du code d’un cas modifiée | Refus | 12 appels factices |
| Empreinte du message dans le calendrier modifiée | Refus | Refus avant le premier appel |

Le risque concerne la réutilisation directe de la fonction avec des objets
déjà chargés. Factoriser la validation complète de l’ancre et l’appeler
avant toute requête dans les deux parcours. La reproduction ne montre
aucune altération d’un rapport existant.

## Reproduction et portée

Depuis la racine de la branche d’audit, sous Python 3.12.16 ou 3.13.5,
les commandes suivantes permettent de comparer les agrégats. Les deux
versions ont produit une sortie identique lors de l’audit.

```sh
python3 -B -m shion_data.audit_diagnostic_panels | diff -u shion_data/audit_diagnostic_panels_results.json -
```

[Script de reproduction](audit_diagnostic_panels.py) · [Résultats agrégés](audit_diagnostic_panels_results.json)

Le script vérifie les deux manifestes. Le chargeur des boucles utilise
le filtre d’empreintes versionné. Les essais portent uniquement sur les
références synthétiques des deux lots de développement et leurs variantes.
Les six exercices de boucles et les douze du triplet ne sont pas dix-huit
observations indépendantes. Les quatre familles du triplet partagent trois
calculs. Les résultats caractérisent ces vérifications précises et ne
mesurent aucune fréquence d’erreur d’un modèle.

Aucune inférence, aucun entraînement, aucune réutilisation du comparatif
historique de 24 cas et aucune ouverture du banc figé. Aucun changement de
score, de manifeste ou de code de production. Les contrôles proposés restent
à examiner avec Piko et Ylan avant de modifier le protocole.
