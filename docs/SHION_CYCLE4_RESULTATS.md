# Shion : résultats du Cycle 4

**Expérimental, désactivé par défaut.** 800 pas CPU à partir des poids natifs
du Cycle 3, sans modèle ni service tiers. Checkpoint choisi en validation au
pas **800**. Durée totale avec validations : 742.3 s.

## Tests hors entraînement

| Mesure | Cycle 3 | Cycle 4 avec composant retiré | Cycle 4 complet |
|---|---:|---:|---:|
| Gelé d’origine : génération fidèle | 93/110 | 100/110 | 99/110 |
| Gelé d’origine : accepté par le parseur | 108/110 | 108/110 | 108/110 |
| Gelé d’origine : dialogue | 0/21 | — | 0/21 |
| Externe Cycle 2 : génération fidèle | 0/8 | — | 0/8 |
| Externe Cycle 2 : dialogue | 0/12 | — | 0/12 |
| Externe Cycle 3 : génération fidèle | 0/11 | — | 0/11 |
| Externe Cycle 3 : dialogue | 0/12 | — | 1/12 |
| Nouveau externe : génération fidèle | 0/12 | 0/12 | 0/12 |
| Nouveau externe : accepté par le parseur | 0/12 | 1/12 | 0/12 |
| Nouveau externe : dialogue | 1/6 | 0/6 | 0/6 |

Les deux variantes du Cycle 4 utilisent exactement les mêmes poids. Pour le
code, la variante sans plan génère de l'UVI directement. Pour le dialogue,
on retire uniquement les faits d'appui, pas l'historique de la conversation.
Les anciens jeux externes sont des régressions. Le nouveau lot comprend
12 demandes de génération et 6 dialogues, tous écartés de l'entraînement et
du choix du checkpoint. Les scores de dialogue vérifient des faits précis,
pas la fluidité générale. Un script analysable peut échouer au contrôle
fonctionnel. Aucun oracle n'injecte de réponse attendue dans le modèle.

## Autres tâches sur le test gelé

| Tâche | Cycle 3 | Cycle 4 |
|---|---:|---:|
| Diagnostic | 73/92 | 77/92 |
| Correction | 56/92 | 55/92 |
| Optimisation | 16/19 | 16/19 |
| Explication | 4/110 | 5/110 |

## Apprentissage

| Pas | Perte de génération | Perte de dialogue | Moyenne |
|---:|---:|---:|---:|
| 0 | 3.7308 | 1.7803 | 2.7556 |
| 1 | 3.7145 | 1.7692 | 2.7418 |
| 200 | 0.4010 | 1.1052 | 0.7531 |
| 400 | 0.1707 | 1.0290 | 0.5999 |
| 600 | 0.0712 | 0.9766 | 0.5239 |
| 800 | 0.0429 | 0.9854 | 0.5142 |

- Checkpoint du Cycle 4 SHA-256 : `da0c3abb3bd1dc801082da77a897c6c461c697873a8c3ff29a2a5eedb543e06a`.
- [Mesures brutes et empreintes des jeux](shion-cycle4-cpu.json).
- [Protocole reproductible](SHION_CYCLE4.md).
