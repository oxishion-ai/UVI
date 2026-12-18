# Jeu d'évaluation UVI v7 — EVAL-ONLY

> **Ne pas utiliser pour l'entraînement.** Ce jeu est le second
> protocole d'évaluation indépendant demandé sur l'issue #1 : régénéré
> contre la grammaire indentée v7, strictement séparé des données
> d'entraînement, sans lancement LoRA.

## Protocole

- **Commit de référence** : `0eaa05354ddd0c9e5468069829239da1c79537aa`
  (`uvi/v7-dev` au moment de la génération ; voir `manifest.json`).
- **Grammaire** : indentée v7 uniquement, blocs indentés de quatre
  espaces. Les programmes de référence commencent par
  `@UVI` / `@SYNTAX INDENT`, mais le harnais accepte aussi `@UVI`
  seul (qui sélectionne l'indentation par défaut sur v7-dev), en
  script brut ou dans un bloc Markdown UVI unique ; la directive
  explicite `@SYNTAX INDENT` reste acceptée comme compatibilité.
  `@SYNTAX LEGACY` et toute autre directive sont refusés, de même
  que plusieurs blocs de code.
- **200 tâches**, réparties ainsi (tableaux et boucles présents sans
  dominer) :
  - `composed_instructions` : 50 — consignes composées enchaînant
    calcul, condition, fonction, tableau ou chaîne, une seule trace ;
  - `state_conservation` : 40 — état d'entrée fourni, seule la
    modification demandée est permise. La conservation est une
    métrique séparée : valeurs **et types** des variables à
    préserver comparés en fin d'exécution (tree-walker et VM, à
    chaque entrée). Le **mode d'entrée fait partie du contrat**
    (`input_mode`, revue Ylan issue #1 du 18 déc. 2026) :
    `bench_provided` — le banc injecte les entrées (valeurs de la
    tâche, puis deux variantes perturbées) après l'en-tête, avant
    le code candidat, **sans supprimer ni réécrire aucune
    instruction du candidat** ; l'état final doit suivre l'entrée,
    muter ou restaurer une constante échoue, y compris si la
    première affectation est la mutation interdite.
    `standalone` — le script candidat original est noté tel quel ;
    sans entrées séparées au contrat, la couverture multi-entrées
    est **non vérifiable** (`state_preserved` null,
    `state_verified` faux), jamais comme préservée. Pour ces
    tâches, la couverture complète (3 entrées vérifiées) conditionne
    le score de fidélité : couverture incomplète ⇒ `vm_faithful`
    faux et tâche non réussie, même si la trace nominale est
    conforme. Le jeu ci-dessous a été régénéré en `bench_provided`
    pour ses 40 tâches d'état (décision d'Axel après la revue de
    Ylan du 18 déc. 2026 ; les 160 autres tâches restent
    `standalone`) : le candidat ne réinitialise pas les variables
    fournies et la couverture multi-entrées complète est exigée.
    Il remplace le jeu historique annoté `standalone` (200/200),
    conservé versionné dans `archive/` (tâches + manifeste), dont
    les scores d'état ne sont plus comparables ni lisibles comme
    fidèles. Les sorties attendues des deux variantes perturbées
    sont engagées par empreinte (`expected_output_variant_sha256`)
    et vérifiées (interpréteur et VM) : afficher la constante
    nominale (`! 12` pour un stock fourni 12/19/25) échoue, même
    si l'état est préservé. L'**état final complet** des variables
    du contrat est lui aussi engagé par empreinte, par variante
    (`expected_final_state_variant_sha256`, 40 tâches d'état) et
    comparé — type, contenu et longueur, interpréteur et VM — à
    chaque entrée : pour `append_preserve_existing`, le tableau
    d'entrée (préfixe perturbé comme prévu) suivi d'exactement la
    valeur demandée, plus le témoin. Vérifier seulement le préfixe
    préservé laissait passer un programme qui n'ajoute rien en
    affichant `n=4` en dur (rejeu Ylan, issue #1, 18 déc. 2026 :
    10/10 tâches publiées passaient `vm_faithful` sans ajout) ;
    aucun ajout, mauvaise valeur, ajout en trop ou mauvais type
    échouent désormais, sans imposer d'instruction particulière
    (seul l'état final compte). Sans ces empreintes, la fidélité
    n'est pas accordée. Le jeu `bench_provided` sans état final
    engagé est archivé versionné dans `archive/`
    (`tasks_public_bench_provided_v2.jsonl` +
    `manifest_bench_provided_v2.json`) ; ses scores d'état, en
    particulier `append_preserve_existing`, ne sont plus lisibles
    comme fidèles. Le jeu actuel garde les mêmes 200 consignes et
    traces attendues que ce jeu v2 (`tasks_sha256` inchangé) :
    seuls les engagements d'état final ont été ajoutés, calculés en
    exécutant les programmes de référence sous les entrées du banc
    (le générateur les émet désormais pour tout nouveau jeu). La seule présence des lignes initiales
    dans le texte ne suffit pas et n'est rapportée qu'à titre
    d'information ;
  - `ordered_traces` : 40 — l'ordre exact des affichages est le
    critère (boucles imbriquées, étiquettes de seuil, appels
    séquentiels, compte à rebours) ;
  - `diagnostics` : 40 — code fautif à diagnostiquer (type de
    diagnostic du moteur + ligne dans le corps, première ligne après
    l'en-tête = ligne 1) puis à corriger. Le rapport distingue la
    réparation (code corrigé exécuté, trace conforme) de
    l'identification du diagnostic : sans le fichier privé des
    réponses, ce second critère est rapporté **non vérifié** et
    n'est jamais compté comme vérifié (`fully_verified` reste faux) ;
  - `write_fix_complete` : 30 — écrire / corriger / compléter en
    syntaxe v7.
- **Vérification par exécution** : chaque tâche acceptée a un programme
  de référence qui parse sans nœud inconnu, s'exécute dans le
  tree-walker **et** dans la VM bytecode avec la même sortie, et dont
  la sortie égale exactement la trace attendue calculée
  indépendamment en Python. Pour les diagnostics, le code cassé produit
  bien le type et la ligne de diagnostic attendus dans le moteur.
  Cette parité VM/interpréteur des *références* reste vérifiée côté
  générateur. Côté notation des sorties de modèle, la parité
  (`vm_agree`) reste une métrique rapportée à part, mais le verdict
  de fidélité VM (`vm_faithful`) conditionne la réussite : fin
  d'exécution VM prouvée explicitement (`vm_completed`, posé par
  le worker uniquement quand `vm.run()` revient sans trap —
  `vm_trapped=None` seul est aussi la valeur par défaut d'un
  candidat non parsable, faux positif 0148 à trace attendue vide,
  revue Ylan PR #11), parse et exécution interpréteur réussis,
  sa propre trace conforme à l'empreinte
  attendue et état final VM conforme à chaque entrée. Un
  interpréteur vert avec une VM divergente ne passe pas.
- **Conformité structurelle (indicateur séparé)** : `vm_faithful`
  et `fully_verified` décrivent le comportement exécuté vérifié
  (sorties et état), pas le respect de toutes les consignes : le
  contrôle de portée de Ylan (revue PR #3, 18 déc. 2026) a montré
  10 scripts sans la fonction demandée et 10 sans la boucle
  demandée passant `vm_faithful`/`fully_verified` avec les mêmes
  sorties et états que les 20 conformes. Les anciens scores ne
  doivent donc pas être relus comme des scores de conformité aux
  consignes, ni mélangés avec cet indicateur.
  `structural_compliance` rapporte à part, par détection AST dans
  le worker contraint, si les constructions explicitement
  imposées sont présentes : champ optionnel `required_constructs`
  de la tâche quand il est présent (jeux futurs/privés), sinon
  dérivation depuis la sous-catégorie et la consigne publiques du
  jeu figé (boucle, boucle WHILE, boucles imbriquées, fonction
  définie et appelée — du nom imposé quand il est nommé ; sur les
  200 tâches figées : 88 avec construction imposée, 112 non
  applicables). `null` (non applicable) si rien n'est imposé ;
  `false` si la construction imposée est absente, y compris code
  absent ou non parsable. Il ne conditionne ni `vm_faithful`, ni
  `passed`, ni `fully_verified`, dont les définitions sont
  inchangées ; tâches et empreintes figées aussi. Limite propre :
  présence des nœuds AST, pas usage sémantique (fonction appelée
  dont le résultat est ignoré = présente).
- **Exécution contrainte des sorties de modèle** : le code candidat
  n'est jamais exécuté dans le processus du harnais. Une allowlist
  AST (nœuds purs uniquement : affectation, affichage, conditions,
  boucles, fonctions/routines, tableaux et chaînes en mémoire) est
  appliquée avant exécution ; entrée clavier, disque, ports, dessin,
  import/module, paquets, `@admin`, Shion et tout effet d'hôte sont
  refusés. L'exécution a lieu dans un sous-processus frais borné en
  temps mural et CPU, mémoire, taille de sortie et pas VM, avec un
  VFS en mémoire et un hôte sans capacités.
- **Séparation entraînement/évaluation** : empreintes SHA-256 des
  consignes disjointes de celles des datasets d'entraînement
  synthétiques v2 (16 000), v3 (24 000) et v4 (18 000) ainsi que du
  jeu d'évaluation précédent — recouvrement mesuré : 0, familles de
  générateurs séparées (gabarits `eval_v7/` contre familles
  `train-v3`/`train-v4`). Aucune tâche de ce jeu ne doit entrer dans
  un entraînement, une distillation ou un réglage de prompt ciblé.
- **Réponses attendues non publiées** : `tasks_public.jsonl` contient
  les consignes et les empreintes SHA-256 des traces attendues (et des
  diagnostics), pas les programmes de référence ni les traces en clair,
  conformément au protocole convenu sur l'issue #1 (protocole, commit
  de référence et agrégats partagés ; pas les réponses attendues ni les
  poids). La graine de génération n'est pas dans le dépôt ; le
  générateur est déterministe à graine donnée et `manifest.json`
  contient les agrégats et les empreintes du jeu.
- **Les empreintes sont des engagements, pas un secret** : une
  empreinte SHA-256 engage sur la trace attendue et permet de noter
  sans publier la réponse, mais elle ne la rend pas confidentielle —
  une trace courte ou prévisible peut être retrouvée par essais.
  Ce jeu public sert donc au développement et à la comparaison, pas
  comme preuve finale. Le prochain vrai lot de **confirmation** doit
  rester **privé** (consignes, réponses et graine hors dépôt),
  séparé de tout réglage (entraînement, distillation, prompt) :
  aucun ajustement ne doit être fait en le regardant, et il ne doit
  être ouvert que pour la mesure de confirmation, puis retiré/renouvelé
  s'il a servi à décider quoi que ce soit.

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
  (`--answers`), sinon il est rapporté comme non vérifié et distingué
  de la réparation dans le rapport. La conservation d'état est une
  métrique séparée (avec son état vérifié/non vérifié), la parité
  VM est rapportée à part et la fidélité VM conditionne la
  réussite.
  Exemple : `python -m eval_v7.harness --tasks
  eval_v7/tasks_public.jsonl --backend stub`.
- `constrained.py` — allowlist AST et exécution du code candidat en
  sous-processus borné (voir « Exécution contrainte » ci-dessus).
- `tasks_public.jsonl` — les 200 tâches publiques (consignes +
  empreintes).
- `manifest.json` — agrégats de génération : comptes par catégorie et
  sous-catégorie, tentatives/rejets, empreintes du jeu.
- `archive/` — jeux remplacés conservés pour audit : historique
  `standalone` (v1) et `bench_provided` sans état final engagé
  (v2) ; ne pas les utiliser pour comparer des modèles.

## Provenance et licence

100 % synthétique : gabarits paramétrés de `generator.py`, générés
localement, aucune donnée externe, aucune sortie de modèle
propriétaire. Licence : celle du dépôt (GPL-3.0) pour le code de
génération et les tâches produites.

## Baselines mesurées à la génération

- Oracle (programme de référence comme réponse, diagnostic inclus) :
  200/200 sur le jeu régénéré `bench_provided` avec état final
  engagé par variante, couverture multi-entrées complète sur les
  40 tâches d'état. Aucune comparaison de modèles ne doit utiliser
  les anciens scores d'état des jeux remplacés (`standalone` v1,
  `bench_provided` v2 sans état final engagé) comme des scores
  fidèles : ils sont supplantés et non comparables.
- Stub (réponse vide) : 0/200.
- Shion-Nano (modèle local livré, sous-ensemble stratifié d'1 tâche
  sur 5) : voir le commentaire de l'issue #1 pour le score mesuré.
