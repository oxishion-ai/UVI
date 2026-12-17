# Jeu d'évaluation UVI v7 — EVAL-ONLY

> **Ne pas utiliser pour l'entraînement.** Ce jeu est le second
> protocole d'évaluation indépendant demandé sur l'issue #1 : régénéré
> contre la grammaire indentée v7, strictement séparé des données
> d'entraînement, sans lancement LoRA.

## Protocole

- **Commit de référence** : `0eaa05354ddd0c9e5468069829239da1c79537aa`
  (`uvi/v7-dev` au moment de la génération ; voir `manifest.json`).
- **Grammaire** : indentée v7 uniquement. Chaque programme attendu
  commence par `@UVI` / `@SYNTAX INDENT`, blocs indentés de quatre
  espaces.
- **200 tâches**, réparties ainsi (tableaux et boucles présents sans
  dominer) :
  - `composed_instructions` : 50 — consignes composées enchaînant
    calcul, condition, fonction, tableau ou chaîne, une seule trace ;
  - `state_conservation` : 40 — état d'entrée fourni, seule la
    modification demandée est permise, la trace finale prouve que le
    reste est intact (lignes à préserver vérifiées telles quelles) ;
  - `ordered_traces` : 40 — l'ordre exact des affichages est le
    critère (boucles imbriquées, étiquettes de seuil, appels
    séquentiels, compte à rebours) ;
  - `diagnostics` : 40 — code fautif à diagnostiquer (type de
    diagnostic du moteur + ligne dans le corps, première ligne après
    l'en-tête = ligne 1) puis à corriger ;
  - `write_fix_complete` : 30 — écrire / corriger / compléter en
    syntaxe v7.
- **Vérification par exécution** : chaque tâche acceptée a un programme
  de référence qui parse sans nœud inconnu, s'exécute dans le
  tree-walker **et** dans la VM bytecode avec la même sortie, et dont
  la sortie égale exactement la trace attendue calculée
  indépendamment en Python. Pour les diagnostics, le code cassé produit
  bien le type et la ligne de diagnostic attendus dans le moteur.
- **Séparation entraînement/évaluation** : empreintes SHA-256 des
  consignes disjointes de celles du dataset d'entraînement phase 2
  (1 500 exemples, grammaire main/phase 1) et de son jeu held-out —
  recouvrement mesuré : 0. Aucune tâche de ce jeu ne doit entrer dans
  un entraînement, une distillation ou un réglage de prompt ciblé.
- **Réponses attendues non publiées** : `tasks_public.jsonl` contient
  les consignes et les empreintes SHA-256 des traces attendues (et des
  diagnostics), pas les programmes de référence ni les traces en clair,
  conformément au protocole convenu sur l'issue #1 (protocole, commit
  de référence et agrégats partagés ; pas les réponses attendues ni les
  poids). La graine de génération n'est pas dans le dépôt ; le
  générateur est déterministe à graine donnée et `manifest.json`
  contient les agrégats et les empreintes du jeu.

## Fichiers

- `generator.py` — gabarits paramétrés + vérification par exécution.
  Régénération : `python -m eval_v7.generator --seed <graine>
  --reference-commit <sha> --out-public <tâches>
  --out-private <réponses, à ne pas committer> --out-manifest
  <manifeste>`.
- `harness.py` — notation par exécution de n'importe quel backend
  `complete(prompt, remember=False) -> str`. La trace produite est
  comparée par empreinte ; le critère diagnostic (type + ligne) n'est
  vérifié que si le fichier privé des réponses est fourni
  (`--answers`), sinon il est rapporté comme non vérifié.
  Exemple : `python -m eval_v7.harness --tasks
  eval_v7/tasks_public.jsonl --backend stub`.
- `tasks_public.jsonl` — les 200 tâches publiques (consignes +
  empreintes).
- `manifest.json` — agrégats de génération : comptes par catégorie et
  sous-catégorie, tentatives/rejets, empreintes du jeu.

## Provenance et licence

100 % synthétique : gabarits paramétrés de `generator.py`, générés
localement, aucune donnée externe, aucune sortie de modèle
propriétaire. Licence : celle du dépôt (GPL-3.0) pour le code de
génération et les tâches produites.

## Baselines mesurées à la génération

- Oracle (programme de référence comme réponse) : 200/200 — le
  harnais accepte une réponse correcte dans chaque catégorie.
- Stub (réponse vide) : 0/200.
- Shion-Nano (modèle local livré, sous-ensemble stratifié d'1 tâche
  sur 5) : voir le commentaire de l'issue #1 pour le score mesuré.
