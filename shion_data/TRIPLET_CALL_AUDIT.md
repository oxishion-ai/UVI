# Audit de la destination des appels du lot triplet

Sur les six exercices où les appels sont à écrire, `score_triplet` accepte
les six réponses qui remplacent `aire` par `autre` dans les appels et les
affichages. Le résultat numérique reste correct. La consigne exige pourtant
de ranger chaque résultat dans `aire`. Le même écart apparaît avec le
nom `total_test` et quand seul le premier appel est modifié.

## Reproduire depuis la racine du dépôt

```sh
python3 -B -m shion_data.audit_triplet_calls
python3 -B -m shion_data.audit_triplet_calls --check
```

La première commande affiche les agrégats JSON et vérifie les témoins
ainsi que le filtre proposé. La seconde renvoie en plus le code de sortie
`1` si le correcteur en place accepte au moins un renommage interdit.
Sur la [base testée](https://github.com/oxishion-ai/UVI/commit/9568c58d0f1de150d0970a912f04c333bde2e637),
les codes de sortie sont respectivement `0` et `1`. Une fois la contrainte
intégrée, les deux commandes devraient renvoyer `0`.

Le [script](audit_triplet_calls.py) régénère le lot localement et compare
le manifeste et son empreinte au [fichier versionné](data/triplet_diagnostic_panel_manifest.json).
Rejeu sous Python 3.12.16, empreinte du manifeste
`5d6e48d2ee00085742529104ea6e420d77cdd490d2efd748199ae2093076fc4d`.

## Résultats sur les références modifiées localement

| Variante | Cas | Fidélité VM | Conformité actuelle | Avec filtre `aire` |
|---|---:|---:|---:|---:|
| Références | 12 | 12 | 12 | 12 |
| Espaces supplémentaires dans les affichages | 6 | 6 | 6 | 6 |
| Deux destinations renommées en `autre` | 6 | 6 | 6 | 0 |
| Deux destinations renommées en `total_test` | 6 | 6 | 6 | 0 |
| Première destination seule renommée en `autre` | 6 | 6 | 6 | 0 |
| Affichage d’une autre variable sans changer les appels | 6 | 0 | 0 | 0 |
| Arguments permutés dans les deux appels | 6 | 6 | 6 | 6 |
| Premier appel dupliqué sans affichage supplémentaire | 6 | 6 | 6 | 6 |

Les douze références couvrent quatre familles de trois exercices. Les
variantes concernent uniquement `call_only` et `triplet_combined`, qui
partagent les mêmes trois calculs. Dans les deux autres familles, les
appels font déjà partie du squelette protégé. Chaque variante réutilise
les mêmes six exercices. Les nombres mesurent le comportement du
correcteur sur des transformations déterministes. Ils ne mesurent pas
la fréquence de ces erreurs chez un modèle.

## Décision proposée avant toute mesure

Le [contrôle actuel de call_form](https://github.com/oxishion-ai/UVI/blob/9568c58d0f1de150d0970a912f04c333bde2e637/shion_data/triplet_diagnostic_panel.py#L629-L635)
vérifie que chaque destination figure parmi les expressions affichées.
Il accepte donc un renommage cohérent. Le filtre expérimental conserve
les contrôles existants et exige en plus que chaque appel de premier
niveau ait pour destination `aire` dans l’arbre syntaxique de ce lot.

1. Pour ce lot, intégrer la destination imposée à `call_form` et conserver
   les trois variantes de renommage comme tests négatifs. Pour les lots
   futurs, dériver ce nom de la consigne structurée.
2. Préciser séparément si les deux couples d’arguments doivent être repris
   exactement et si deux appels sont exigés au total. La multiplication
   masque ici la permutation. Un appel dont le résultat est écrasé avant
   l’affichage laisse également la sortie inchangée. Le [protocole actuel](TRIPLET_DIAGNOSTIC_PLAN.md)
   demande au moins deux appels. Ces deux cas restent des points à trancher.
3. En cas de changement de règle, versionner le protocole et le manifeste,
   puis refaire le test à blanc avant toute mesure.

Cet audit laisse le correcteur, le manifeste et les scores officiels
intacts. Il n’utilise aucun modèle, aucun exemple du banc figé et aucun
des 24 cas historiques. Aucun entraînement ni activation de Shion.
