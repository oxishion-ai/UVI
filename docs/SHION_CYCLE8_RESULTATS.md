# Shion : résultats du Cycle 8 (CPU)

Checkpoint expérimental désactivé par défaut. Aucun modèle, poids, ni distillation externe.

Entraînement : 660 pas, sélection au pas 660 sur perte de validation 1.2744 → 0.3618.

| Jeu / modèle en mode actif | Syntaxe | VM terminée | Fidélité | Dialogue |
|---|---:|---:|---:|---:|
| Repère C5, Cycle 7 publié | 9/33 | 9/33 | 0/33 | 0/34 |
| Repère C5, Cycle 8 | 18/33 | 18/33 | 0/33 | 0/34 |
| Lot C7, Cycle 7 publié | 11/30 | 11/30 | 0/30 | 0/30 |
| Lot C7, Cycle 8 | 15/30 | 15/30 | 0/30 | 0/30 |
| Lot inédit C8, Cycle 7 réévalué | 13/30 | 13/30 | 0/30 | 0/30 |
| Lot inédit C8, poids de départ Cycle 6 | 18/30 | 18/30 | 0/30 | 0/30 |
| Lot inédit C8, Cycle 8 | 18/30 | 18/30 | 0/30 | 0/30 |
| Ablation C8 sans aide de copie, mêmes cas et poids | 19/30 | 19/30 | 0/30 | 0/30 |

Une syntaxe valide et une VM qui termine ne garantissent pas la fidélité. Pour certains cas du lot C8, le score exige aussi l’état final ou des propriétés AST demandées. Le dialogue utilise des critères automatiques gelés, sans juge LLM.

Garde locale : 1239 tests, aucun ignoré, C2 == C3 et 15 passages du banc par scénario.
SHA-256 du checkpoint : `70d80b839bdfa61b7993544e99a2d21204db50615146d36c0d6b52ae4a7515f1`.

Voir [protocole](SHION_CYCLE8.md) et [mesures brutes](shion-cycle8-cpu.json).
