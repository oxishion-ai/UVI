# Plan diagnostic échecs DEF+WHILE / DEF+condition-boucle

Feu vert Axel (2026-12-19) après le comparatif CPU unique
Qwen2.5-Coder-7B / Micro v5 (24+24) : Micro conformité
complète 0/24 ; Qwen 9/24, dont 0/6 parse sur DEF+WHILE et
0/6 sur DEF+condition-boucle.

Décisions d'Axel : 7B uniquement référence externe ; les
24 cas ne sont pas recyclés ; analyse des échecs avant tout
nouvel entraînement ; Shion désactivé, banc figé fermé.

## Alignement sur le préenregistrement Ylan (7875155140)

Notre premier plan (16 cas, deux backends) est remplacé,
avant toute inférence, par le protocole préenregistré par
Ylan :

- lot dev inédit **3 cas DEF+WHILE + 3 cas
  DEF+condition-boucle** (gabarits distincts des 24 ;
  lot distinct de celui de Ylan, dont l'empreinte de plan
  local `ef2c6e1b…` est notée — cas non partagés) ;
- **deux conditions appariées par cas** : rappel ciblé de
  syntaxe vs aucun rappel, **ordre alterné** par cas, figé
  au manifeste (12 générations au total) ;
- même 7B externe, même décodage, plafond **192 tokens**,
  aucune reprise ni réparation ;
- critères : **parseur et conformité complète** d'abord,
  puis raison d'arrêt, jetons, erreurs du parseur et
  extraction seule en diagnostic séparé ;
- aucun contenu brut, corrigé ni poids publié ; les 24 cas
  précédents ne sont pas rejoués.

Micro est hors de ce protocole aligné (diagnostic 7B
d'abord) ; aucun run Micro n'est décidé ici. Références
vérifiées interpréteur + VM, appel hors exemples inclus,
nom/signature exacts imposés. Manifeste hashes seuls
commité, ancre figée avant génération. Séparation en
signatures normalisées prompt et code contre les 24, le
panel v10, le lot contrat 48 et le générateur v11.

Aucune inférence ni entraînement avant la revue de Ylan de
ce plan aligné et la preuve du lanceur à blanc.

## Correction Ylan 6426651989 (avant toute génération)

- Rappels transmis corrigés : boucle WHILE `%% condition ->`
  et répétition `% n ->` (les chaînes littérales portaient
  `%%%%` / `%% n`, doublés à tort). Test du texte final
  transmis ajouté, pas seulement des empreintes.
- Scorer du comparatif : branchement explicite des deux
  catégories du lot (`def_while_countdown_named`,
  `def_condition_loop_cap_named`), catégorie inconnue
  refusée fail-closed ; métrique inchangée. Vérification à
  blanc des 12 paires avec références et négatifs
  (nom/signature, condition hors boucle, retour/trace
  faux) seulement — aucune requête modèle.
- Nouvelle ancre manifeste régénérée avant génération :
  `a1265e7fc1d5b34b03719e64fb394d6051bd113ab56fcefb325c1fa11a16911a`.
- Interprétation : extension indépendante, pas une
  réplication stricte du rappel court 7875269154 (le rappel
  ajoute aussi `_retour` et `CALL`) ; contraste interne
  valable, attribution à un élément précis impossible,
  scores A/B des deux lots non fusionnables.
- Plan triplet : rappels sans aucun `%`, non affectés par
  ce correctif ; son scorer reste à fixer selon la revue
  de lecture 6426697054 avant tout test à blanc triplet.

## Lanceur à blanc (Ylan 6426774743, pas d'inférence)

Feu vert pour préparer un lanceur à blanc de bout en bout,
pas pour l'inférence : le `run_backend` existant reste
celui de l'ancien panel 24 et ne transporte pas le
calendrier apparié du nouveau lot. Module distinct
`shion_data/loop_failure_diagnostic_dry_run.py` (aucun mode
réel) : il transporte le calendrier apparié du manifeste
vers un backend factice uniquement et produit un journal
factice des 12 requêtes ordonnées par manifeste, avec
empreinte SHA-256 du prompt réellement transmis (système
distinct, rappel du bras seulement), raison d'arrêt et
jetons factices, sans aucun score réel (scorer jamais
appelé, réponse factice portant un score refusée).
Fail-closed : manifeste/calendrier incohérent refusé avant
tout appel factice ; sortie distincte
(`loop_failure_diagnostic_dry_run_fake_journal.json`),
écriture exclusive refusée si le fichier existe — l'ancien
rapport scellé n'est jamais écrasé. Tests factices
uniquement. Aucun lancement réel ni entraînement avant
nouveau feu vert Ylan ; figé fermé, Shion désactivé. Ancre
manifeste inchangée par ce lot :
`a1265e7fc1d5b34b03719e64fb394d6051bd113ab56fcefb325c1fa11a16911a`.
