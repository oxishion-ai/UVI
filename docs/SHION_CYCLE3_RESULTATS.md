# Shion : bilan du Cycle 3 sur CPU

**Expérimental, désactivé par défaut.** Le checkpoint a été entraîné pendant
1 000 pas à partir du checkpoint natif du Cycle 2. Aucun poids de départ ni
service tiers n'a été ajouté. Meilleur checkpoint selon la validation :
pas **1000**. Durée totale avec validations intercalées :
986.3 s.

## Comparaisons sur trois jeux hors entraînement

| Jeu et mesure | Cycle 2 | Cycle 3 sans masque | Cycle 3 guidé |
|---|---:|---:|---:|
| Test gelé d’origine : génération fidèle | 96/110 | 93/110 | 93/110 |
| Test gelé d’origine : script accepté par le parseur | 107/110 | 107/110 | 108/110 |
| Test gelé d’origine : dialogue | 0/21 | — | 0/21 |
| Régression externe du Cycle 2 : génération fidèle | 0/8 | 0/8 | 0/8 |
| Régression externe du Cycle 2 : script accepté par le parseur | 0/8 | 0/8 | 0/8 |
| Régression externe du Cycle 2 : dialogue | 0/12 | — | 0/12 |
| Nouveau lot indépendant : génération fidèle | 0/11 | 0/11 | 0/11 |
| Nouveau lot indépendant : script accepté par le parseur | 1/11 | 0/11 | 1/11 |
| Nouveau lot indépendant : dialogue | 0/12 | — | 0/12 |

Les deux colonnes du Cycle 3 utilisent les mêmes poids. Sans masque, la
représentation apprise est toujours décodée en espaces ; seuls le
préfixe imposé et les contraintes de transition du retrait sont retirés.
Le masque n'intervient pas en dialogue. Le lot externe du Cycle 2
reste un test de régression ; le troisième lot contient 11 nouveaux
programmes composés et 12 nouveaux cas de dialogue. Ce dernier reste
petit et ne suffit pas à valider un assistant général.

Les réponses code doivent passer le vrai parseur puis la VM isolée et
satisfaire les sorties et constructions attendues. La note de dialogue
vérifie des faits et, lorsqu'elles sont annotées, des contradictions. Elle
ne mesure pas à elle seule une conversation naturelle. Aucun test n'a
été utilisé pour choisir les poids, corriger ou relancer une réponse.

## Autres tâches sur le test gelé

| Tâche | Cycle 2 | Cycle 3 |
|---|---:|---:|
| Diagnostic | 72/92 | 73/92 |
| Correction | 48/92 | 56/92 |
| Optimisation | 16/19 | 16/19 |
| Explication | 2/110 | 4/110 |

## Apprentissage

| Pas | Perte de génération | Perte de dialogue | Moyenne |
|---:|---:|---:|---:|
| 0 | 3.9246 | 2.8597 | 3.3922 |
| 1 | 3.9116 | 2.8464 | 3.3790 |
| 200 | 0.3250 | 1.3582 | 0.8416 |
| 400 | 0.1560 | 1.1557 | 0.6558 |
| 600 | 0.0606 | 1.1522 | 0.6064 |
| 800 | 0.0390 | 1.1519 | 0.5955 |
| 1000 | 0.0294 | 1.1261 | 0.5777 |

- Checkpoint du Cycle 3 SHA-256 : `ee1ff8ae8b725d1f18c948850b0f0a39dfe4876bfa513eac52630e62731ac584`.
- [Mesures brutes et empreintes des jeux](shion-cycle3-cpu.json).
- [Protocole reproductible](SHION_CYCLE3.md).
