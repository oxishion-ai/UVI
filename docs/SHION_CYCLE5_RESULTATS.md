# Shion : résultats du Cycle 5 (CPU)

Checkpoint natif expérimental, toujours désactivé par défaut. Aucune dépendance à un LLM tiers.

**Entraînement :** 720 pas, meilleur checkpoint au pas 720. Perte moyenne de validation 0.6321 → 0.5248. Cette perte sert à sélectionner le checkpoint sur validation ; elle ne mesure pas la généralisation.

## Même lot inédit, deux checkpoints

| Indicateur | Cycle 4 | Cycle 5 |
|---|---:|---:|
| Syntaxe valide avec contraintes | 0/33 | 0/33 |
| Génération fidèle avec contraintes | 0/33 | 0/33 |
| Syntaxe valide sans contraintes | 0/33 | 0/33 |
| Génération fidèle sans contraintes | 0/33 | 0/33 |
| Dialogue : réponses satisfaisant les critères automatiques | 0/34 | 0/34 |

Le taux de syntaxe inclut les refus comme échecs. La fidélité exige une trace correcte dans la VM réelle et les constructions demandées, pas seulement une compilation réussie. La note de dialogue utilise les critères gelés, pas une appréciation humaine. Plusieurs cas appartiennent à une même famille.

## Repères précédents et suites

| Jeu évalué, Cycle 5 | Syntaxe | Fidélité | Dialogue |
|---|---:|---:|---:|
| legacy | 100/110 | 98/110 | 1/21 |
| cycle2_external | 0/8 | 0/8 | 0/12 |
| cycle3_external | 1/11 | 0/11 | 0/12 |
| cycle4_external | 0/12 | 0/12 | 0/6 |

Contrôle local : 1220 tests, zéro ignoré, bootstrap C2 == C3 et 15 passages du banc VM par scénario.

Empreinte SHA-256 du checkpoint : `20955b7cc3089c66309b075e6d5c0ae6e287a78bfee6db2c93ba6c7241853f0f`.

Voir [le protocole](SHION_CYCLE5.md) et [les mesures brutes](shion-cycle5-cpu.json).
