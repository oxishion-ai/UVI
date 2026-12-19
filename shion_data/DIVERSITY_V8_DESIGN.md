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

## Correctifs revues Ylan PR #12 (6422458067, 6422481057)

- Sidecar éval canonique : octets SHA-256 épinglés, 200 consignes
  et exactement 178 traces distinctes, sinon refus.
- Plan de lots borné : 21 exemples/lot 4/3 époques = 18 lots/63.
- Séparation train/dev prouvée avant entraînement : IDs préfixés
  `v8dev-`/`v8div-`, 0 collision d'ID, consigne, code de référence
  et groupe de variantes (dev 60 mesuré + dev 120 de garde) ;
  formes dev inédites (compte descendant, soustraction répétée,
  condition inversée, filtre impair, triple imbrication, fonction
  à deux seuils) en plus des registres réservés ; tentatives de
  génération plafonnées par catégorie.
- Score structurel dev sur l'AST (nœuds, imbrication réelle,
  fonction définie et appelée), fidélité VM dev restituée
  séparément des traces et de la structure. Référence v5 remesurée
  dans ce protocole avant tout entraînement.
- Lanceur v8 : mesure dev de référence exigée, découpage train/val
  par groupe, reprise déclarée `phase` (v5 -> v8) / `exact` (même
  phase, empreinte dataset), BPE et chemins vérifiés avant
  écriture, écartés à seq_len=256 mesurés avant entraînement.
- Le run diagnostic lancé le 19 déc. 08:09 UTC, interrompu au pas
  12 640 avant ces correctifs, est **hors preuve** : aucun chiffre
  de dev n'en sera tiré.
