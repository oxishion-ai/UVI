# Prototype neuronal Shion : orientation des questions UVI

> Archive du routeur expérimental ; ce composant n’est plus utilisé par le client Shion.

Shion s’appuie sur un réseau à une couche cachée tanh, avec des entrées
lexicales hachées et une sortie softmax (12 551 paramètres). L’inférence
ne contacte aucun serveur. Les poids JSON n’exécutent pas de code.
Ce module **ne génère aucune réponse** et ne doit jamais décider d'une
permission hôte, d'une exécution ou d'un accès aux fichiers.

```sh
python -m pip install numpy
python -c "from shion.uvi_intent import IntentModel; print(IntentModel.load().predict('comment lancer bootstrap verify'))"
OPENBLAS_NUM_THREADS=1 python -m shion.train_uvi_intent --report shion/uvi_intent_evaluation.json
python -m pytest -q tests/test_shion_uvi_intent.py
```

`Prediction.intent` montre le sujet probable ou `None` si le modèle
s'abstient ; `score` est une sortie softmax, pas une probabilité validée
que la réponse soit correcte. Le corpus contient des exemples français
rédigés pour cette démonstration ; aucun historique privé ou texte généré
par un fournisseur n'a été utilisé.

| Répartition | Taille | Résultat |
|---|---:|---|
| Entraînement supervisé | 60 | 48 exemples UVI et 12 hors domaine |
| Calibration du seuil | 18 | 17 bonnes décisions ; seuil 0,45 |
| Évaluation tenue à part | 28 | 23 bonnes décisions ; 3 abstentions sur des requêtes UVI, 1 mauvaise catégorie et 1 faux positif hors domaine |

Évaluer à nouveau sur de vraies questions anonymisées avant de généraliser l’usage.
Le seuil n'est pas une barrière de sécurité : une formulation hors domaine
proche d'un mot connu peut être mal classée. L'évaluation ne prouve pas une
généralisation au-delà de ce jeu d'essai.

## Remplacement conversationnel local, distinct de ce prototype

La conversation utilise un générateur préentraîné, distinct de ce réseau.
Voir [la configuration locale](../docs/SERVEUR_LOCAL_CPU.md).

Avant un éventuel LoRA, donner au générateur uniquement les passages
pertinents de la documentation du dépôt ; comparer sans et avec recherche,
et sans et avec le classifieur. Un entraînement LoRA ne doit être tenté
qu'avec un corpus UVI vérifié par l'interpréteur ou la VM et un jeu de
validation indépendant, par famille de tâches. Ne pas exécuter
automatiquement le code proposé par le modèle.
