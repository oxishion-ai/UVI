# Intégration isolée : transport de sauvegarde du diagnostic Shion

Base : `f9a1308469e6fb842089c669540a1f3154c4187b` (Lot C validé).
Deux modules de transport repris à l’identique de la PR #13
(`88aa863e4770a30fd5a6ce95af515c7ce2c92fe3`) :
`shion_data/while_backup_mailbox.py` et
`shion_data/library-supervisor.js`.
Aucun runner réel, poids, corpus, manifestes, ancien moteur ni autre
dépendance de la pile PR #13 ne sont intégrés.

Avant toute exécution réelle, une décision séparée doit autoriser
le lot de développement nouveau et son protocole, ainsi que l'intégration
du runner au vérificateur courant. Le 7B reste une référence externe.
Aucun entraînement ou activation de Shion n'est introduit ici.

Contrat : 180 s maximum par requête ; 300 s d'attente de l'instantané
côté superviseur, strictement supérieur à 180 s ; 90 s d'attente d'un
accusé côté boîte. Les phases prévol, intention avant requête, résultat
après requête et final exigent une copie privée indépendante et relue
octet pour octet avec SHA-256, puis un accusé exclusif. Sans accusé
valide, aucune requête supplémentaire. Aucune reprise automatique.
Les instantanés synthétiques n'utilisent ni données d'évaluation ni modèle.

Tests locaux sans génération :
```sh
python -m pytest -q tests/test_while_backup_mailbox_isolated.py
node --test tests/test_library_supervisor.cjs
```

Le test Node simule le délai de 180 s, refuse une fenêtre de surveillance
trop courte, une expiration ou une empreinte divergente. Les témoins
Python vérifient le séquencement, l'expiration de 90 s, l'intégrité de
l'accusé et l'exclusivité. Ces contrôles ne valident pas la qualité du
modèle ni un lot d'évaluation réel.
