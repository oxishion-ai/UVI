# Shion : résultats du Cycle 7 (CPU)

Checkpoint expérimental désactivé par défaut. Aucun modèle, poids, ni distillation externe.

Entraînement : 660 pas, sélection au pas 660 sur perte de validation 0.6326 → 0.4617.

| Jeu / modèle en mode actif | Syntaxe | VM terminée | Fidélité | Dialogue |
|---|---:|---:|---:|---:|
| Repère C5, Cycle 6 publié | 30/33 | 16/33 | 0/33 | 0/34 |
| Repère C5, Cycle 7 | 9/33 | 9/33 | 0/33 | 0/34 |
| Lot C6, Cycle 6 publié | 25/36 | 16/36 | 0/36 | 0/36 |
| Lot C6, Cycle 7 | 18/36 | 18/36 | 0/36 | 0/36 |
| Lot inédit C7, poids C6 + admission | 20/30 | 20/30 | 0/30 | 0/30 |
| Lot inédit C7, Cycle 7 | 11/30 | 11/30 | 0/30 | 0/30 |

| Sans admission, lot inédit | Syntaxe | VM terminée | Fidélité |
|---|---:|---:|---:|
| Poids C6 | 21/30 | 16/30 | 0/30 |
| Poids C7 | 22/30 | 8/30 | 0/30 |

Les refus comptent comme des échecs. Le dialogue est évalué par critères vérifiables gelés, pas par un jugement humain.
Contrôle sémantique : 438 candidats admis sur 589 exécutions isolées durant les 240 générations évaluées. La trace attendue n’entre pas dans le filtre de génération.

Garde locale : 1231 tests, aucun ignoré, C2 == C3 et 15 passages du banc par scénario.
SHA-256 du checkpoint : `df3f061ee2b0ea4052544134c724e673dd674bd01e5104f8cd37bcbb0010b1eb`.

Voir [protocole](SHION_CYCLE7.md) et [mesures brutes](shion-cycle7-cpu.json).
