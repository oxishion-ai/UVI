# Shion : bilan du Cycle 2 sur CPU

**Checkpoint expérimental, non activé par défaut.** 1 200 pas de continuation
sur CPU, à partir du checkpoint Shion du Cycle 1. Aucun modèle ou service
tiers. Les poids sont ceux du checkpoint sélectionné en validation au pas
**1200**. Le jeu d'entraînement contient 5 458 exemples et
le jeu de validation 696, après séparation par groupes et déduplication.
Les deux tests restent hors entraînement et sélection.

## Même jeu gelé que le Cycle 1 (444 cas)

| Tâche | Cycle 1 | Cycle 2 |
|---|---:|---:|
| Génération fidèle | 7/110 | 96/110 |
| Dialogue (surtout rappel de contexte) | 0/21 | 0/21 |
| Diagnostic | 52/92 | 72/92 |
| Correction | 8/92 | 48/92 |
| Optimisation | 6/19 | 16/19 |
| Explication | 2/110 | 2/110 |

Génération acceptée par le parseur UVI, indépendamment de la fidélité :
**32/110 → 107/110**.
Un script syntaxiquement valide n'est pas forcément le programme demandé.
Le Cycle 1 a été rejoué pour les deux tâches prioritaires et pour le lot
externe ; ses autres scores ci-dessus sont ceux du bilan précédent.

## Nouveau lot indépendant (20 cas)

| Tâche | Cycle 1 | Cycle 2 |
|---|---:|---:|
| Génération fidèle | 0/8 | 0/8 |
| Dialogue UVI | 0/12 | 0/12 |

Ce lot couvre des programmes composés et des dialogues UVI à plusieurs
tours. Il est trop petit pour estimer un taux de réussite en production.
Le dialogue est noté selon des faits et marqueurs précis ; il ne s'agit pas
d'une note de fluidité humaine. Le pipeline candidat associe seulement
les nombres déjà écrits dans la demande à des marqueurs locaux ; le réseau
décide où les utiliser. L'évaluation ne réessaie pas, ne corrige pas et
n'injecte jamais la réponse attendue.

## Apprentissage

| Pas | Perte de génération | Perte de dialogue | Moyenne |
|---:|---:|---:|---:|
| 0 | 3.7420 | 4.8304 | 4.2862 |
| 1 | 3.7194 | 4.8271 | 4.2732 |
| 200 | 0.8868 | 1.9175 | 1.4022 |
| 400 | 0.3830 | 1.3802 | 0.8816 |
| 600 | 0.2046 | 1.2261 | 0.7153 |
| 800 | 0.1101 | 1.1248 | 0.6175 |
| 1000 | 0.0632 | 1.0822 | 0.5727 |
| 1200 | 0.0458 | 1.0973 | 0.5716 |

Les pertes utilisent la validation du Cycle 2 uniquement : elles ne sont
pas directement comparables à la perte globale publiée au Cycle 1.
Le maximum de pas prévu a été exécuté ; les scores de test n'ont pas servi
à choisir le checkpoint. Durée mesurée avec validations intercalées :
1099.9 s.

- Checkpoint du Cycle 2 SHA-256 : `53ebeba995e9c553395d2d5599b18198ee5765310d62cfacbd6069cd35cef842`.
- [Mesures brutes et empreintes des jeux](shion-cycle2-cpu.json).
- [Protocole reproductible](SHION_CYCLE2.md).
