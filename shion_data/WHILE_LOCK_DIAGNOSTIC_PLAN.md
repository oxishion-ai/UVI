# Plan diagnostic du verrou WHILE

Feu vert Axel (2026-12-20) après le diagnostic triplet :
conformité complète 3/12 → 11/12 avec rappel groupé,
`_retour` 3/3 et combiné 3/3 ; DEF+WHILE reste 0/3 malgré
parse 3/3. Le dernier cas CALL est secondaire. Aucun
réentraînement à l'aveugle, 7B référence externe hors UVI,
`main` intacte, Shion désactivé.

## Lot distinct préenregistré

12 cas neufs, 3 par famille, aucun recyclage des 24 cas
initiaux, des 6 cas boucles ni des 12 cas triplet
(séparation en signatures normalisées prompt et code
vérifiée contre ces lots, le panel v10, le lot contrat 48
et le générateur v11) :

- `while_boundary_steps_named` : borne `>=` incluse, nombre
  de retraits complets ;
- `while_threshold_crossing_named` : montée par pas jusqu'au
  franchissement strict du seuil, retour du total ;
- `while_growth_steps_named` : doublements jusqu'à atteindre
  ou dépasser la cible, retour du nombre de tours ;
- `while_remainder_named` : même progression que la borne,
  retour du reste et non des tours.

Références vérifiées interpréteur + VM, nom/signature
imposés, deux appels affichés discriminants, contrôles
`parameter_controls` par paramètre (base hors exemples,
variation discriminante, fail-closed).

## Conditions appariées

Deux bras par cas, ordre alterné figé au manifeste,
24 générations maximum :

1. rappel groupé déjà connu (syntaxe DEF/WHILE/`_retour`/
   `CALL`) ;
2. même rappel + invariant WHILE explicite : condition
   d'arrêt exacte et borne, variable de condition modifiée
   à chaque tour, accumulateur, variable renvoyée,
   progression vers la sortie.

Même 7B externe uniquement, décodage épinglé greedy,
plafond 192 tokens, contexte 2048, 1 slot, no warmup,
seed 1234, timeout 180 s/cas, limite murale 90 minutes,
aucune reprise ni réparation.

## Diagnostic premier écart

Score brut inchangé (parse, exécution, fidélité VM,
structure scopée, nom, signature, conformité complète,
contrôles par paramètre), plus diagnostic statique séparé
`while_diagnostic` : WHILE dans la DEF imposée, opérateur
et variables de condition, variable de condition modifiée
dans le corps, accumulateur modifié, variable de retour,
classe de premier écart (`condition_wrong`,
`condition_var_not_updated`, `accumulator_wrong`,
`return_wrong`, arrêt d'exécution, trace fausse malgré
forme correcte, conforme). Diagnostics format/syntaxe/VM
séparés du brut comme sur les lots précédents ; compteurs
scheduled/attempted/completed/not_sent par bras et famille,
paires incomplètes explicites, destination réservée avant
backend et provenance `fake_backend` honnête sont exigés
du lanceur, à prouver à blanc.

Lecture préenregistrée : échec sans invariant et succès
avec = invariant/borne non spontané ; échec des deux bras
avec condition et mises à jour correctes = composition
sémantique/VM ; arrêts = progression non garantie ; trace
fausse malgré forme correcte = calcul/borne. Douze cas de
développement, pas de généralisation.

Manifeste hashes seuls :
`shion_data/data/while_lock_diagnostic_panel_manifest.json`,
ancre `67bc97fac8a82a41352dc60a836a5771cefbfe85c825dbd8c2992db3be55b541`
figée avant génération.

**Aucune génération avant revue Ylan** de ce plan, du
scorer diagnostic et du lanceur à blanc. Aucun
entraînement, banc figé fermé, rien fusionné, Shion
désactivé.
