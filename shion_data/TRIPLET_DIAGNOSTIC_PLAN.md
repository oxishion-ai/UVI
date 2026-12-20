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
`af88b7c62376b969db74f313f42ba40555183dc8dce4cc1ce2dc8615a32c0d02`
figée avant génération (régénérée après l'audit
7878142035, voir ci-dessous ; cas et calendrier inchangés,
seul `protocol_sha256` change). Séparation en signatures
normalisées prompt et code contre les lots précédents.

## Contrat du scorer, fixé avant le test à blanc

`score_triplet` (module du lot) :

- `assignment_form` : assignations intermédiaires dans le
  corps de la DEF imposée, jamais au niveau supérieur —
  vaut aussi pour le combiné ;
- `retour_form` : `_retour` assigné dans la DEF imposée,
  aucun affichage dans la fonction ;
- `call_form` : au moins deux `CALL` imposés au niveau
  supérieur, destination imposée par la consigne (`aire`)
  affichée, aucun appel en expression ; toute autre
  destination échoue même affichée avec trace juste
  (audit 7878142035) ;
- `provided_parts_preserved` (Ylan 6426774743) :
  contrainte d'isolation notée — instructions fournies
  hors trous préservées en signatures AST (mise en forme
  tolérée, ordre et portée conservés, nœuds
  supplémentaires seulement dans les trous) ; une
  réécriture (ex. commutation des opérandes d'une
  assignation fournie sur `retour_only`) est classée
  `provided_parts_rewritten`, non conforme, et conditionne
  `component_diagnostic` et `full_compliance` même si les
  valeurs sont justes ; aucun effet de composition ne
  s'infère de cas non conformes ;
- `full_compliance` (toutes familles) : parse + run +
  fidélité VM appel hors exemples inclus + nom exact +
  signature exacte + les trois formes +
  `provided_parts_preserved` + aucune construction
  interdite (boucle/condition/DEF supplémentaire/
  UnknownNode). Deux sorties littérales sans assignation
  échouent même si les valeurs sont justes.

Test à blanc seulement : 24 paires planifiées avec
références, négatifs assignation au niveau supérieur,
sorties littérales, construction interdite, affichage au
lieu de `_retour`, appel en expression, et réécriture des
parties fournies sur chacun des trois bras isolés
(`assignment_only`/`retour_only`/`call_only`, dont la
commutation d'opérandes sur `retour_only`). Ancre
régénérée après ce correctif de protocole/scorer, avant
toute génération : seul `protocol_sha256` change dans le
manifeste, cas et calendrier inchangés. Aucune inférence
ni entraînement avant revue Ylan de ce plan corrigé.
Lecture : composants isolés réussis et combiné échoué sur
le même calcul/arité = indice de composition ; composant
isolé échoué = composant à travailler. Pas de
généralisation à partir de 12 cas.

## Parcours à blanc de bout en bout (Ylan 6426847982)

Rejeu Ylan `9568c58` : 36/36 tests ciblés, préservation des
parties fournies validée ; suite = prouver le parcours à
blanc triplet de bout en bout séparément, avant toute
génération. Module distinct
`shion_data/triplet_diagnostic_dry_run.py` (aucun mode réel) :
il transporte le calendrier apparié du manifeste (12 cas,
24 requêtes, ordre exact, rappel/sans rappel alterné) vers
un backend factice uniquement, score chaque réponse factice
avec `score_triplet` et produit lignes, journal et agrégats
famille x condition sans contenu brut (empreintes des
prompts transmis, raison d'arrêt/jetons factices, classe
d'erreur parseur assainie, extraction seule séparée).
`fake_backend=true`, `generation_performed=false`,
`model_score=false` : les scores émis sont ceux des
réponses factices injectées, pas un score modèle. Preuves
à blanc : références injectées conformes 24/24, réponse
vide factice 0/24, réécriture d'une assignation fournie sur
`retour_only` rejetée de bout en bout
(`provided_parts_rewritten`, composant et conformité faux),
calendrier incohérent refusé avant tout appel, écriture
exclusive et sorties protégées refusées. Aucune inférence
ni entraînement avant revue Ylan de ce parcours ; figé
fermé, Shion désactivé.

## Destination imposée du CALL (audit 7878142035)

Faux positif reproduit sur `9568c58` : sur les 6 cas
`call_only`/`triplet_combined`, renommer `aire` en `autre`
ou `total_test` (appels et affichages), ou renommer la
seule première destination et son affichage, donnait 6/6
en conformité complète malgré la consigne. Correctif :
`call_form` exige la destination imposée extraite de la
consigne (« résultat rangé dans `aire` », fail-closed si
absente) sur chaque `CALL` de niveau supérieur ; les trois
variantes échouent désormais 6/6 chacune
(`call_form`/`component_diagnostic`/`full_compliance`
faux, parse/run/VM toujours vrais), références 12/12
conservées, test de régression commité pour le rejeu
indépendant. Ancre régénérée avant toute mesure :
`af88b7c62376b969db74f313f42ba40555183dc8dce4cc1ce2dc8615a32c0d02`
(cas, prompts et calendrier inchangés, seul
`protocol_sha256` change). Deux points de protocole
restent à décider séparément, non tranchés ici : l'ordre
des arguments et l'acceptation d'un appel supplémentaire
sans affichage. Aucune génération ni entraînement ;
banc figé fermé, Shion désactivé.

## Révision après la contre-vérification Astra (20 décembre)

Ce paragraphe remplace les passages historiques sur l’ordre des appels et le
manifeste. Les deux appels doivent avoir les arguments prescrits dans
l’ordre, chaque appel est suivi de l’affichage de `aire` ; aucune action
de niveau supérieur en plus de ces deux paires. Le correcteur utilise des
arguments attendus structurés et ancrés au manifeste, sans lire le script
de référence pour les retrouver. Des arguments absents ou invalides
ne peuvent pas satisfaire `call_form`.

- Dans le trou assignation, seules des affectations locales utiles au
  résultat sont admises : aucune écriture de paramètre ni de `_retour`.
- Dans le trou retour, seule l’unique copie directe du résultat intermédiaire
  fourni est admise. Une réaffectation suivie d’une compensation est refusée.
- Dans le combiné, le retour unique et final lit directement l’intermédiaire
  calculé. Le correcteur vérifie que les affectations locales participent à
  cette chaîne, sans prétendre prouver une équivalence algébrique générale.
- Le verdict `component_isolated` est indépendant de la fidélité VM
  et exigé pour la conformité et le diagnostic du composant. Une sortie
  correcte sans isolation ne compte donc pas comme réussite de la compétence.

Les références passent toujours. Trois variantes par famille concernée
(écriture de retour dans l’assignation, compensation dans le retour,
intermédiaire inutilisé) sont maintenant des tests négatifs. Les six cas
d’inversion des arguments restent rejetés même si la VM donne la bonne
valeur. Les nouvelles consignes demandent explicitement le retour direct
de l’intermédiaire ; elles sont refigées avant toute mesure. Aucun exemple du
comparatif historique 24 n’est utilisé pour générer de nouvelles réponses.

Pour le diagnostic modèle, distinguer avant de comparer : sortie tronquée,
récupération du bloc (diagnostic de format séparé, jamais une réparation
silencieuse), première erreur parseur, puis respect de la compétence et
fidélité VM. Une réussite de l’interpréteur ou de la VM ne suffit pas à
attribuer une maîtrise, et un échec lié au banc ne doit pas compter comme
un échec du modèle. La génération n’est pas lancée par cette révision.
