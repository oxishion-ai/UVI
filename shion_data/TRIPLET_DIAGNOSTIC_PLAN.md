# Plan diagnostic triplet assignation / `_retour` / `CALL`

Recommandation Ylan (7875269154) après le diagnostic 3+3
DEF+WHILE / DEF+condition-boucle : le rappel syntaxe aide
(parse 0/6 → 3/6, conformité complète 0/6 → 1/6), mais les
deux WHILE syntaxiquement valides échouent sur le triplet —
affichage à la place de `_retour`, appel en expression
plutôt que `CALL`. Isoler le triplet dans un prochain test
de développement, avant d'envisager un entraînement.

## Lot distinct préenregistré, figé avant génération

12 cas neufs, 3 par famille, sans boucle ni condition :

- `assignment_only` : assignations au niveau supérieur puis
  affichage ; ni DEF, ni CALL, ni `_retour` ;
- `retour_only` : DEF imposée simple, résultat dans
  `_retour`, aucun affichage dans la fonction ;
- `call_only` : DEF identité imposée ; enjeu =
  `CALL Nom(...) -> destination` puis affichage ;
- `triplet_combined` : assignation dans la DEF, `_retour`,
  `CALL -> destination`, affichage.

Deux conditions appariées par cas (rappel ciblé de syntaxe
vs aucun rappel, ordre alterné figé au manifeste), soit
24 générations maximum, même 7B en référence externe
uniquement, même décodage épinglé (greedy, plafond
192 tokens), aucune reprise ni réparation. Micro hors
protocole. Références vérifiées interpréteur + VM, appel
hors exemples pour les familles avec DEF.

Critères : parseur puis diagnostic du composant isolé
(`assignment_form`, `retour_form`, `call_form`) ; raison
d'arrêt, jetons, erreurs du parseur et extraction seule en
diagnostic séparé ; conformité complète en secondaire.
Lecture préenregistrée : échec combiné avec composants
isolés réussis = problème de composition ; échec isolé =
composant à travailler. Pas de généralisation à partir de
12 cas.

Les 24 cas du comparatif et les 6 du diagnostic 3+3 ne
sont pas recyclés ; séparation en signatures normalisées
prompt et code vérifiée contre ces lots, le panel v10, le
lot contrat 48 et le générateur v11. Manifeste hashes
seuls commité, ancre figée avant génération.

Aucune inférence ni entraînement avant la revue de Ylan de
ce plan et la preuve du lanceur à blanc. Shion désactivé,
banc figé fermé, rien fusionné.
