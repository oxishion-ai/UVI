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
`b6b95e2cba107f994a98cb4d695f37acbdfa6b4b8026926ae2e3be69e7fcdf36`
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
`b6b95e2cba107f994a98cb4d695f37acbdfa6b4b8026926ae2e3be69e7fcdf36`
(cas, prompts et calendrier inchangés, seul
`protocol_sha256` change). Deux points de protocole
restent à décider séparément, non tranchés ici : l'ordre
des arguments et l'acceptation d'un appel supplémentaire
sans affichage. Aucune génération ni entraînement ;
banc figé fermé, Shion désactivé.

## Lien appel -> affichage (audit 7878220965)

Second faux positif reproduit : premier appel incorrect
avec première sortie écrite en dur passait 6/6 sur
`call_only`/`triplet_combined`, le second `! aire`
suffisant au test d'appartenance. Correctif : `call_form`
exige que chaque `CALL` de niveau supérieur soit
immédiatement suivi de l'affichage de sa destination,
avant toute réaffectation ; la variante échoue désormais
6/6 (`call_form`/`component_diagnostic`/`full_compliance`
faux, parse/run/VM vrais), références 12/12 conservées,
test de régression commité. Effet de bord assumé, à
confirmer en revue : un appel supplémentaire sans
affichage immédiat échoue aussi `call_form`. Ancre
régénérée avant toute mesure :
`b6b95e2cba107f994a98cb4d695f37acbdfa6b4b8026926ae2e3be69e7fcdf36`
(cas et calendrier inchangés, seul `protocol_sha256`
change). Aucune génération ni entraînement ; banc figé
fermé, Shion désactivé.

## Intégration Ylan + isolation §3 (20 déc. 2026, feu vert Axel)

Astra a retiré sa piste AST (aucun défaut reproductible ;
voir `shion_data/AST_DIAGNOSTIC_REVIEW.md`). Un seul
commit d'intégration sur PR #13, sans fusion de
branches :

- **Contrôle strict de Ylan retenu** (`3788343`) :
  `call_form` exige exactement deux paires
  CALL/affichage de niveau supérieur, nom et destination
  imposés, **arguments exacts dans l'ordre demandé**,
  aucune autre action de niveau supérieur. Arguments
  permutés (trace juste, produit commutatif), appel
  supplémentaire et affichage en dur échouent. Référence
  absente du record : refus fail-closed propre au lieu
  d'une exception non contrôlée. Les deux points laissés
  ouverts plus haut (ordre des arguments, appel
  supplémentaire) sont ainsi tranchés.
- **Isolation du composant (audit §3, Ylan 7878547813)** :
  pas d'écriture de `_retour` dans le trou assignation,
  pas de réaffectation dans le trou retour, `_retour`
  combiné dépendant de la variable intermédiaire
  demandée (référencée, sans refaire le calcul depuis
  les paramètres). Les 9 variantes (3 par famille) sont
  des négatifs committés : formes brutes et
  préservation vraies, `component_isolation` faux,
  violation classée en diagnostic séparé,
  `component_diagnostic` et `full_compliance` faux.
  Le parcours à blanc transporte les deux champs.
- Ancre manifeste résultante :
  `a42b418e96c17f048280ff4939425fb0a53fcf2b5a819cb161155ce9f4711be7`
  (cas, prompts et calendrier inchangés ; seul
  `protocol_sha256` change). Les ancres citées dans les
  sections antérieures sont historiques et remplacées
  par celle-ci.
- Hors intégration, à décider avant toute mesure :
  politique de format des blocs (audit §4, diagnostics
  de format séparés des scores bruts) et validation
  d'ancre de l'appel direct `run_dry_run` (audit §5).

## Portage e866577 + §4/§5 (Ylan 6427648929, Axel 20 déc.)

Astra en pause pendant cette phase (contre-audit ciblé
en fin d'étape seulement). Le scorer intégré à `36cb212`
acceptait encore 9 contrôles supplémentaires ; contrat
`e866577` porté avant tout prévol :

- chaîne d'intermédiaires vivante (`_live_intermediates`) :
  réécriture de paramètre sans effet, affectation morte
  écrasée et intermédiaire inutilisée rejetées ;
- retour = copie directe unique de l'intermédiaire
  (`_copy_target`) : double écriture de `_retour` rejetée ;
- arguments CALL structurés ancrés
  (`expected_call_args`, empreinte au manifeste), plus
  d'extraction du corrigé ; absence = refus fail-closed ;
- les 9 contrôles supplémentaires sont des négatifs
  committés, références 12/12 ;
- consigne alignée : renvoyer directement la valeur déjà
  calculée, sans la recalculer au retour.
- Ancre manifeste régénérée avant toute mesure :
  `7c182ea10692802f2762c30bd5d7985bffef6178c19d19bd6637cf3674d4c6e6`
  (remplace `a42b418e…`).
- §4 format : diagnostic séparé du score brut
  (`format_diagnostic` : CRLF, nombre de clôtures/blocs,
  blocs multiples, casse de clôture, prose hors bloc) ;
  le brut reste celui d'`extract_code` tel quel.
- §5 ancre : `validate_anchor` à l'appel direct des
  lanceurs à blanc (triplet et boucles) et du point
  d'entrée réel boucles, avant tout appel backend.

Aucune génération avant le rejeu de Ylan de ce commit ;
ensuite diagnostic format/syntaxe/VM sur le nouveau lot,
sans recycler les 24 cas, avant tout entraînement.

Aucune génération ni entraînement ; reprise du
diagnostic des causes d'échec sur les familles non
maîtrisées seulement après rejeu de Ylan de ce commit,
sans recycler les 24 cas et avant tout nouvel
entraînement. Banc figé fermé, Shion désactivé, 7B
référence externe uniquement.

## Journal fin partagé (Ylan 6427729108)

Même journal que le lot boucles, transporté par le parcours
à blanc triplet : premier identifiant d'erreur UVI assaini
brut et normalisé (unique bloc CRLF/casse, diagnostic
seul), `format_only_recoverable_parse` et
`vm_behavior_class` (arrêt/désaccord VM/trace/contrat).
Extraction et score brut inchangés, aucun message
journalisé. Cas et calendrier inchangés ; seul
`protocol_sha256` change. Nouvelle ancre manifeste :
`5f9eb3ae6389882cafb08f202749141cc63d6a824b1082777b22a6fb7d1653fe`
(remplace `7c182ea1…`). Aucune génération avant rejeu Ylan.

## Lanceur réel distinct préparé (Ylan 7879196153)

Diagnostic boucles terminé 12/12 par Ylan (rappel :
parse 0/6→6/6, exécution 0/6→4/6, conformité complète
0/6→3/6 ; condition imbriquée 3/3 avec rappel,
DEF+WHILE 0/3 malgré 3/3 syntaxiquement valides ; causes
exactes des arrêts inconnues, texte non conservé).
Aucune relance du lot boucles. Étape triplet : prévol et
lanceur réel relus séparément avant toute génération.

Module distinct `shion_data/triplet_diagnostic_real.py`
(préparation seulement, exercé à blanc) : calendrier
apparié du manifeste (12 cas, 24 requêtes, ordre exact,
rappel/sans rappel alterné), transport llama-server CPU
local épinglé réutilisé du lot boucles (GGUF
Qwen2.5-Coder-7B Q4_K_M, llama.cpp b13525/a902b6a89,
1 slot, contexte 2048, no warmup, GPU désactivé,
127.0.0.1 seul, greedy plafond 192 tokens, seed 1234,
timeout 180 s/cas, limite murale 90 min vérifiée avant
chaque requête, 24 générations, aucune reprise ni
réparation, checkout complet propre et provenance exacte
vérifiés avant toute requête). Diagnostics et journal
sans contenu brut : empreintes des prompts transmis,
raison d'arrêt, jetons, diagnostics format/syntaxe/VM
séparés du score brut, lignes `score_triplet` et
agrégats appariés famille x condition, rapport scellé
par empreinte. Destination réservée en exclusif avant
chargement du panel, ouverture du backend et tout appel
runner ; sorties protégées (manifestes, rapports à blanc
et boucles, panel 24) refusées. CLI `--preflight-qwen`
(sans génération ni serveur) et `--run-qwen-triplet`,
chacun exigeant sa confirmation explicite ; sans
confirmation, refus avant tout chargement. Ancre triplet
inchangée `5f9eb3ae…`. Aucune génération avant revue
séparée de Ylan de ce lanceur et son prévol ; anciens 24
et banc figé fermés, aucun entraînement, Shion désactivé,
7B référence externe uniquement.
