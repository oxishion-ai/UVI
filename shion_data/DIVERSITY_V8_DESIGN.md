# Lot diversité v8 — conception (recommandation Ylan, PR #12)

## Diagnostic

- v5 reste la référence (parse 36/40, run 32/40, `vm_faithful` 0/40,
  structural 5/19 au décodage T=0,2). v6 (long) et v7 (parité)
  reculent : rajouter des époques au même corpus ne sert plus.
- Le pool v5+v6 ne contient **aucune boucle ni condition** : 0
  occurrence de `%` (répétition), `%%` (WHILE) ou `~` (condition)
  dans les 4 000 exemples du pool v7, alors que la construction
  imposée est absente dans 17/19 tâches structurales mesurées.
  C'est un trou de diversité, pas un manque d'époques.

## Lot

- Générateur distinct `synthetic_v8_diversity.py`, familles
  `train-v8-diversity/*` : `while_count`, `repeat_accumulate`,
  `if_else_label`, `loop_filter` (condition dans boucle),
  `nested_repeat`, `def_with_if`. Registres/domaines nouveaux.
- 100 % synthétique vérifié par exécution (tree-walker == VM ==
  trace indépendante), disjoint de l'éval figée par empreintes
  épinglées (`eval_guardrails`, garde-fous PR #11 portés), corpus
  historique jamais lu, éval jamais entraînée, CPU uniquement.

## Protocole (Ylan)

1. **Dev d'abord** : jeu de développement distinct (graine
   20261226, registres formel/récit réservés, jamais entraîné),
   mesuré sur le checkpoint v5 de référence à décodage identique
   (T=0,2/top_p=0,9/rep=1) et au greedy — `v8_dev_measure.py`.
2. Entraînement seulement ensuite, en continuation du checkpoint
   v5 (pas v7), pool diversité distinct, époques complètes bornées
   CPU, reprise exacte.
3. Re-mesure dev à décodage identique ; la prochaine mesure figée
   (40 IDs, harnais corrigé) seulement si le dev progresse.
4. Aucun merge, `main` intact, Shion désactivé, porte d'Axel
   fermée jusqu'au premier vrai `vm_faithful` positif.
