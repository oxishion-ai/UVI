# Shion natif : premier pilote CPU

**Expérimental, non activé par défaut.** Décodeur causal de **25 993 728 paramètres**
initialisés aléatoirement. Entraînement réel de 900 pas sur CPU x86-64, Python
3.12.16 et PyTorch 2.8.0+cpu. Aucun poids de départ ni professeur tiers.
Temps mesuré jusqu'au dernier point : 327.0 s
(sans préparation du corpus ni évaluation du jeu de test).

Le corpus contient 3 517 exemples d'entraînement, 432 de validation et 444
de test, dont 12 rédigés séparément. Il combine des exemples générés et
vérifiés, des dialogues écrits en français, 29 exemples issus de tests de
parité, un exemple de documentation et sept scripts du manuel UVI.7.
Les groupes sont disjoints et les invites exactes dédupliquées entre les jeux.
La plupart des familles synthétiques restent proches de gabarits vus à
l'entraînement : les scores agrégés ne mesurent pas la généralisation à
de nouveaux problèmes et ne justifient pas un déploiement.

## Apprentissage

Perte initiale de validation : **7.1659** (nats par token cible).
Meilleur checkpoint (sélection sur la validation uniquement) : pas
**900**, perte **0.6582**.

| Pas | Perte du dernier lot | Perte de validation | Tokens supervisés cumulés |
|---:|---:|---:|---:|
| 1 | 7.0796 | 6.9881 | 136 |
| 150 | 1.1643 | 1.0620 | 33953 |
| 300 | 0.3287 | 0.7671 | 68031 |
| 450 | 0.5123 | 0.7572 | 102040 |
| 600 | 0.2067 | 0.7014 | 136082 |
| 750 | 0.2931 | 0.6810 | 170366 |
| 900 | 1.5812 | 0.6582 | 204629 |

## Test distinct, décodage glouton

| Tâche | Critère complet | Parseur valide | VM terminée | Synthétique | Rédigé indépendamment |
|---|---:|---:|---:|---:|---:|
| Générer | 7 / 110 | 32 / 110 | 32 / 110 | 7 / 108 | 0 / 2 |
| Corriger | 8 / 92 | 65 / 92 | 61 / 92 | 8 / 90 | 0 / 2 |
| Optimiser | 6 / 19 | 15 / 19 | 15 / 19 | 6 / 18 | 0 / 1 |
| Expliquer | 2 / 110 | — | — | 2 / 108 | 0 / 2 |
| Diagnostiquer | 52 / 92 | — | — | 52 / 90 | 0 / 2 |
| Dialoguer | 0 / 21 | — | — | 0 / 18 | 0 / 3 |

Les scores portent sur les réponses brutes du modèle, **sans correction
ni réponses de secours de l'IDE**. Un parseur qui accepte un programme
n'implique pas que ce programme réponde à la demande. Pour l'explication
et la conversation, le score mesure des indices précis (ex. trace de sortie,
rappel de contexte) et non la qualité de rédaction. Le lot rédigé
indépendamment est petit ; il permet de repérer des défauts, pas d'estimer
un taux de réussite en production. En particulier, la conversation libre ne
doit pas être activée par défaut à ce stade. L'APK de test ne contient
ni le checkpoint ni PyTorch.

- SHA-256 du corpus combiné : `661e2c3a440d3c11fe632074402ce818aed84462ffbeca03751df83a3247c0c4`.
- SHA-256 du checkpoint évalué : `0c605f45e44df35a147e0914ba742bb92e42557d75509ccc132250cc511f9d58`.
- [Mesures brutes et manifeste](shion-pilote-cpu.json).
- [Reproduire l'entraînement CPU ou GPU](ENTRAINEMENT_SHION.md).
