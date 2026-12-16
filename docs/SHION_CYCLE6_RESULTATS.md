# Shion : résultats du Cycle 6 (CPU)

Checkpoint expérimental, désactivé par défaut. Aucun modèle, poids, ni distillation externe.

Entraînement contrastif : 800 pas, sélection au pas 600 sur perte de validation 1.3608 → 0.4765.

| Jeu / modèle en mode actif | Syntaxe | Fidélité | Dialogue |
|---|---:|---:|---:|
| Repère C5, Cycle 5 publié (glouton) | 0/33 | 0/33 | 0/34 |
| Repère C5, poids C5 + faisceau | 8/33 | 0/33 | 0/34 |
| Repère C5, Cycle 6 | 30/33 | 0/33 | 0/34 |
| Lot inédit C6, poids C5 + faisceau | 7/36 | 0/36 | 0/36 |
| Lot inédit C6, Cycle 6 | 25/36 | 0/36 | 0/36 |

| Ablation gloutonne, lot inédit | Syntaxe | Fidélité |
|---|---:|---:|
| Poids C5 | 0/36 | 0/36 |
| Poids C6 | 1/36 | 0/36 |

Les refus comptent comme des échecs. Les réponses de dialogue sont vérifiées par critères automatiques gelés, pas par une note humaine.
Le Cycle 6 a atteint la limite de recherche sur 17/210 appels de génération évalués.

Garde locale : 1226 tests, zéro ignoré, C2 == C3 et banc de 15 répétitions.
SHA-256 du checkpoint : `831b97664039ef8829d348b45d7ac5e71517d718108f20aac715a5fcd9166bb8`.

Voir [protocole](SHION_CYCLE6.md) et [mesures brutes](shion-cycle6-cpu.json).
