# Plan diagnostic triplet assignation / `_retour` / `CALL`

Recommandation Ylan (7875269154) après le diagnostic 3+3
DEF+WHILE / DEF+condition-boucle, revue de lecture
6426697054 : isolation causale avant tout test à blanc,
aucun entraînement, Shion désactivé, banc figé fermé. Ce
lot ne débloque pas le lot de boucles `9137138`, corrigé
séparément (rappels `%%`/`%`, scorer, ancre régénérée).

## Isolation causale (squelette commun, même calcul/arité)

12 cas neufs = 3 groupes appariés × 4 familles. Dans chaque
groupe, les quatre familles partagent nom, signature
`DEF Nom(largeur, hauteur)` (arité 2), calcul (produit +
marge dans `surface`), appels, trace attendue et appel hors
exemples ; la référence est identique. Seul le trou du
squelette diffère, les parties non testées sont déjà
écrites, et le même squelette est fourni dans les deux bras
rappel/sans rappel d'une paire :

- `assignment_only` : `_retour` et `CALL` écrits ;
  assignations dans la DEF à écrire ;
- `retour_only` : assignations et `CALL` écrits ;
  `_retour` à écrire ;
- `call_only` : DEF complète écrite ; `CALL -> aire` et
  affichages à écrire ;
- `triplet_combined` : en-tête seul donné ; corps, `CALL`
  et affichages à écrire.

Deux conditions appariées par cas (rappel ciblé de syntaxe
vs aucun rappel, ordre alterné figé au manifeste), soit
24 générations maximum, même 7B en référence externe
uniquement, même décodage épinglé (greedy, plafond
192 tokens), aucune reprise ni réparation. Micro hors
protocole. Manifeste hashes seuls commité, ancre
`e079ce062a545bba0990b873db96d6dc9d9e61ef3cd14cf0de722629d0b979ce`
figée avant génération. Séparation en signatures
normalisées prompt et code contre les lots précédents.

## Contrat du scorer, fixé avant le test à blanc

`score_triplet` (module du lot) :

- `assignment_form` : assignations intermédiaires dans le
  corps de la DEF imposée, jamais au niveau supérieur —
  vaut aussi pour le combiné ;
- `retour_form` : `_retour` assigné dans la DEF imposée,
  aucun affichage dans la fonction ;
- `call_form` : au moins deux `CALL` imposés au niveau
  supérieur avec destination affichée, aucun appel en
  expression ;
- `full_compliance` (toutes familles) : parse + run +
  fidélité VM appel hors exemples inclus + nom exact +
  signature exacte + les trois formes + aucune construction
  interdite (boucle/condition/DEF supplémentaire/
  UnknownNode). Deux sorties littérales sans assignation
  échouent même si les valeurs sont justes.

Test à blanc seulement : 24 paires planifiées avec
références, négatifs assignation au niveau supérieur,
sorties littérales, construction interdite, affichage au
lieu de `_retour`, appel en expression. Aucune inférence
ni entraînement avant revue Ylan de ce plan corrigé.
Lecture : composants isolés réussis et combiné échoué sur
le même calcul/arité = indice de composition ; composant
isolé échoué = composant à travailler. Pas de
généralisation à partir de 12 cas.
