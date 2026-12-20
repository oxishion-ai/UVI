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
  `4688d8f6ca534cc6c70668582c41d4aa8313c731ff0a7ccf8182ecdd7f493d4d`.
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
`4688d8f6ca534cc6c70668582c41d4aa8313c731ff0a7ccf8182ecdd7f493d4d`.

## Point d'entrée réel distinct (Ylan 6426847982, pas de génération)

Rejeu Ylan `9568c58` : 36/36 tests ciblés, feu vert
technique pour le lanceur factice boucles et le contrôle de
préservation triplet ; ce n'est ni un feu vert à la
génération ni un score modèle. Suite préparée ici, testée
à blanc uniquement : module distinct
`shion_data/loop_failure_diagnostic_real.py` transportant le
même calendrier apparié du manifeste (12 requêtes, ordre
exact, rappel/sans rappel alterné) vers le 7B externe via un
transport llama-server CPU local distinct (il rend aussi
raison d'arrêt et jetons de complétion, que le transport du
panel 24 ne journalise pas). Identités et budget épinglés
identiques au comparatif : artefact GGUF
Qwen2.5-Coder-7B-Instruct Q4_K_M (SHA/taille épinglés),
llama.cpp b13525/a902b6a89, 1 slot, contexte 2048, no
warmup, GPU désactivé, 127.0.0.1 seul, décodage greedy
plafond 192 tokens, seed 1234, timeout par cas 180 s,
limite murale 90 minutes vérifiée avant chaque requête,
12 générations, aucune reprise ni réparation, checkout
complet propre exigé, provenance exacte vérifiée avant toute
requête. Diagnostics et journal sans contenu brut :
empreintes des prompts transmis, raison d'arrêt, jetons,
classe d'erreur parseur assainie (jamais le message),
extraction seule en diagnostic séparé, lignes de score et
agrégats appariés famille x condition, rapport scellé par
empreinte. Écriture exclusive, sorties protégées refusées.
CLI : `--preflight-qwen` (sans génération ni serveur) et
`--run-qwen-loop`, chacun exigeant sa confirmation
explicite ; sans confirmation, refus avant tout chargement.
Aucune génération n'a été lancée par cette préparation,
aucun score modèle produit ; mesure seulement après revue
Ylan de ce point d'entrée. Ancre manifeste inchangée :
`4688d8f6ca534cc6c70668582c41d4aa8313c731ff0a7ccf8182ecdd7f493d4d`.

## Appels hors exemples par paramètre (audit 7878220965)

Faux positif : exemples et contrôle ne faisaient varier
que le premier argument ; les 9 variantes remplaçant un
autre paramètre (`retrait`, `passages`, `plafond`) par la
constante des exemples étaient déclarées conformes.
Correctif avant toute mesure : un appel hors exemples
par paramètre, chaque variation ne changeant qu'un
paramètre par rapport au second appel et changeant
réellement le résultat attendu (vérifié à la génération,
refus si aucune variation efficace) ; le scorer exécute
tous ces appels et exige chaque résultat. Les 9 variantes
constantes échouent désormais, références 6/6 conservées,
test de régression commité. Ancre régénérée :
`4688d8f6ca534cc6c70668582c41d4aa8313c731ff0a7ccf8182ecdd7f493d4d`
(prompts, codes et calendrier inchangés ; seuls
`protocol_sha256` et les empreintes `semantic_check`
des 6 cas changent). Aucune génération ni entraînement ;
banc figé fermé, Shion désactivé.

## Intégration des contrats de Ylan (20 déc. 2026, feu vert Axel)

Astra a retiré sa piste AST (aucun défaut reproductible,
convergence Piko/Ylan/Astra ; voir
`shion_data/AST_DIAGNOSTIC_REVIEW.md`). Un seul commit
d'intégration sur PR #13, sans fusion de branches,
reprend verbatim le contrat scorer de Ylan
(`ylan/ast-audit-diagnostic-guards` @ `3788343`) :
`parameter_controls` — base hors exemples plus une
variation discriminante par paramètre, validée
fail-closed au scoring (complet, un seul paramètre
touché, résultat différent de la base), base et contrôles
exécutés séparément sur le candidat d'origine, sans
requête modèle supplémentaire. Il remplace le schéma
`extra_calls` de la section précédente (même faux positif
fermé, contrat plus strict). Les 9 mutants « paramètre
ignoré » sont rejetés, références 6/6. Ancre manifeste
résultante, identique à celle de la branche de Ylan :
`fd7d1c0349b4bb845f8e46a034b9bcd9f8aa5dc7e13a7fedb773f03dbc0a3938`
(consignes, codes et calendrier inchangés ; seuls
`protocol_sha256` et les empreintes `semantic_check`
changent par rapport à l'ancre précédente). Les ancres
citées dans les sections antérieures sont historiques et
remplacées par celle-ci. Aucune génération ni
entraînement ; reprise du diagnostic des causes d'échec
seulement après rejeu de Ylan de ce commit. Banc figé
fermé, Shion désactivé, 7B référence externe uniquement,
24 cas non recyclés.

## Rejeu 93b5940 : réservation + journal fin (Ylan 6427729108)

Rejeu indépendant : 97/97 ciblés, CLI factices 12/12, les 9
contrôles supplémentaires rejetés. Deux points du lanceur
fermés avant l'unique mesure, sans relancer le 7B :

1. **Destination réservée avant backend** : la CLI réelle
   crée le fichier de résultats en exclusif et garde le
   descripteur pendant la mesure, avant chargement du panel,
   ouverture du backend et tout appel runner. Sortie
   existante ou protégée = refus avec témoin testé zéro
   appel (loader/factory/runner injectés). Si la mesure
   échoue ensuite, la réservation vide reste : autre
   destination exigée, pas de relance silencieuse.
2. **Journal fin, diagnostic séparé** : premier identifiant
   d'erreur UVI assaini du code extrait tel quel
   (`raw_first_syntax_error_id`, code structuré seul, jamais
   le message) et de l'unique bloc normalisé CRLF/casse
   (`normalized_first_syntax_error_id`, diagnostic seul) ;
   `format_only_recoverable_parse` distingue bloc mal
   formaté récupérable et vraie erreur de syntaxe, sans
   changer extraction ni score brut ; `vm_behavior_class`
   distingue arrêt d'exécution, désaccord VM, trace
   différente et contrat non respecté via les métriques
   existantes. Deux erreurs distinctes (ex.
   `BLOCK_HEADER_UNKNOWN`, `EXPR_UNCLOSED_PAREN`) ne sont
   plus regroupées sous le seul `parser_error`.

Cas, consignes et calendrier inchangés ; seul
`protocol_sha256` change. Nouvelle ancre manifeste :
`82645550f8d6ee4b2c772a9d637c8cdf2a8b84eba002551a55d6d33f96f82744`
(remplace `fd7d1c03…`). Aucune génération avant le rejeu de
Ylan de ce commit ; 24 cas non recyclés, banc figé fermé,
Shion désactivé.
