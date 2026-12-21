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
variation discriminante, fail-closed). Isolation de la
borne (Ylan 6431676191) : chaque cas atteint l'égalité
exacte sur les appels affichés et la base sémantique ;
le mutant strict/inclusif (`>=`→`>`, `<`→`<=`) est
rejeté 12/12, références conservées. Zéro tour
(Ylan 6431807684) : entrée dédiée condition fausse au
départ par exercice, sonde ajoutée sans remplacement du
candidat ; pré-exécuter le corps une fois avant le WHILE
échoue 12/12, références conservées. Un tour
(Ylan 6431960870) : appel à exactement un tour par
exercice — reste/retraits `(2*pas-1,pas)`, montée
`(cible-1,cible,pas)`, doublement `(cible-1,cible)` —
le mutant conditionnel deux copies du corps avant le
WHILE, correct à zéro tour, échoue 12/12 ; égalité et
variations par paramètre gardées, ID de la sonde en
échec signalé (`semantic_failed_probe`).

Séquencement corrigé : ce lot apparié est le seul futur
essai réel ; les 4 cas indépendants de Ylan servent de
témoins, sans lancer de modèle. Aucun doublon.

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
forme correcte, conforme). Opérandes structurés à
symétrie contrôlée (`pas <= reste` ≡ `reste >= pas`,
12/12 équivalents acceptés), forme candidate de
progression plutôt que simple écriture (neutre `+0`/`-0`
rejeté, variable et accumulateur séparément ; écriture
contradictoire qui annule la progression signalée et
ferme l'indice, jamais « progression démontrée » — seul
le rejeu avec les codes d'arrêt réels établit la cause),
mauvais opérande
de seuil et retour avant la boucle rejetés ; indice
statique séparé d'une cause confirmée, expression de
retour jamais recopiée. Journal : code VM et code
tree-walker séparés, position du premier écart de
sortie. Diagnostics format/syntaxe/VM
séparés du brut comme sur les lots précédents ; compteurs
scheduled/attempted/completed/not_sent par bras et famille,
paires incomplètes explicites, destination réservée avant
backend et provenance `fake_backend` honnête sont exigés
du lanceur, à prouver à blanc. Témoin à blanc
(Ylan 6432484048, rejeu 52/52 zéro/un tour validés) :
`while_lock_diagnostic_dry_run.py`, aucun mode réel,
journal par sonde sémantique (`base`, `parameter_N`,
`zero_turn`, `one_turn`) avec classe
`both_engines_execution_stop` /
`tree_walker_execution_stop` / `vm_execution_stop` /
`vm_output_disagreement` / `trace_mismatch` /
`not_parsed` / `compliant`, codes VM et tree-walker
assainis séparés et premier écart de sortie — un arrêt
des deux moteurs et une sortie fausse sur la seule sonde
`zero_turn` ne partagent plus `contract_mismatch` sans
codes. Rejeu 79/79 (Ylan 6432550894) : premier écart
indexé sur les deux moteurs, VM seule divergente incluse
(arrêt VM ou sortie VM fausse, tree-walker conforme),
et destination du CLI à blanc réservée en exclusif avant
chargement du panel et tout appel — sortie existante ou
protégée refusée avec zéro appel, témoin injectable.

Lecture préenregistrée : échec sans invariant et succès
avec = invariant/borne non spontané ; échec des deux bras
avec condition et mises à jour correctes = composition
sémantique/VM ; arrêts = progression non garantie ; trace
fausse malgré forme correcte = calcul/borne. Douze cas de
développement, pas de généralisation.

Passage réel simulé (Ylan 6432595148, rejeu `90a1d9d`
81/81 à blanc, mode réel absent donc non validé) :
`while_lock_diagnostic_real.py`, lanceur réel distinct
exercé backend injecté seulement — arrêt partiel avec
tentatives (`attempt=1`), réponses mesurées
(dénominateur `n`), échecs techniques (exception,
réponse non conforme, motif d'arrêt non reconnu),
non-envoyés d'échéance (`attempt=0`) et paires
complètes décomptés séparément, paires incomplètes
listées hors effet apparié ; même réservation exclusive
avant chargement du panel et activation du backend
(sortie existante/protégée = zéro activation) ; motifs
d'arrêt reconnus seulement (`stop`, `length`), motif
brut jamais journalisé ; provenance factice imposée à
toute injection, rapport réel réservé au backend llama
étiqueté. Aucune inférence dans ce passage.

Deux points avant de charger le 7B (Ylan 6433033131,
rejeu `78f37e1` 87/87, compteurs d'arrêt partiel et
motifs assainis confirmés), traités sans génération :
(1) validation finale ancre/calendrier du runner avant
ouverture du backend au CLI — ancre invalide fournie par
le chargeur simulé = 0 activation, 0 appel ; (2) budget
mural effectif sur la requête en cours — timeout
transport plafonné au budget restant (et au timeout
épinglé par cas, refusé au-delà dans le transport),
réponse ou échec rendus après l'échéance comptés
`wall_clock_overrun` distincts (tentée, non mesurée, pas
un échec technique, texte écarté), reste non-envoyé, et
rapport partiel durable écrit (fsync) dans la
réservation avant chaque appel (entrée `in_flight`) puis
après chaque entrée, récupérable si le processus est
interrompu — un timeout externe seul ne laisse plus la
réservation vide. Témoins simulés : ancre invalide CLI,
dépassement en vol (plafonds 180 s puis 100 s, réponse à
5 450 s non mesurée), timeout en vol, interruption
pendant la 3e requête (partiel : 2 mesurées, 1 en cours,
21 non-envoyées).

Publication atomique du rapport (Ylan 6433141594, rejeu
`ea42bc9` 91/91, validations avant démarrage et réponse
hors délai confirmées), traitée sans génération : un
SIGKILL pendant la deuxième sauvegarde (après
`truncate()`, réécriture en place) effaçait le précédent
instantané pourtant fsync. Chaque instantané partiel et
le rapport final sont désormais écrits dans un
temporaire voisin exclusif (même répertoire), flush +
fsync, `os.replace` atomique sur la destination
réservée, fsync du répertoire ; échec ou SIGKILL pendant
l'écriture du temporaire = dernier instantané publié
intact à la destination (temporaire nettoyé en échec
ordinaire, orphelin distinct et jamais relu après
SIGKILL, pas de relance depuis un fichier partiel).
Réservation exclusive avant chargement du panel et
activation du backend inchangée (destination
existante/protégée = zéro activation/appel). Témoins :
publications successives partiel puis final, échec
simulé pendant la 2e publication (1er instantané intact
octet pour octet), SIGKILL réel d'un processus pendant
la 2e publication (1er instantané intact et lisible).

Sauvegarde hors-cloud par requête (Axel, 2026-12-21,
avant tout nouvel essai CPU), traitée sans génération :
aucun envoi externe ni service — crochet d'export local
seulement, vers un répertoire externe/monté fourni par
l'opérateur (`--checkpoint-export-dir` ou
`UVI_WHILE_CHECKPOINT_EXPORT_DIR`, divergence entre les
deux refusée), obligatoire pour une génération réelle,
optionnel mais pleinement appliqué en passage simulé.
Chaque instantané publié à la destination (`in_flight`
avant l'appel, après chaque entrée, rapport final
inclus) est exporté en octets identiques (empreinte
`report_sha256` revérifiée) de façon atomique
(temporaire voisin, fsync fichier + répertoire,
`os.replace`), sous
`<destination>.checkpoint-NNNN.json` avec sidecar
`.sha256` (format sha256sum), relecture de vérification
et manifeste `<destination>.checkpoint-manifest.json`
republié en dernier (point de validation), séquence
monotone, aucun écrasement ni mélange de runs
(checkpoints du même préfixe déjà présents = refus).
Répertoire refusé avant réservation de la destination,
chargement du panel et activation du backend s'il est
dans le checkout (liens résolus), confondu avec la
destination ou la contenant, inexistant (montage absent :
pas de création silencieuse sur le disque local) ou non
inscriptible (sonde d'écriture fsync, aussi au prévol).
Échec d'export = arrêt avant la requête suivante, jamais
de poursuite silencieuse (`in_flight` en échec = requête
jamais envoyée ; échec après une entrée = cette entrée
reste locale seulement, les suivantes ne partent pas).
Limite honnête : le code ne peut pas prouver que le
chemin fourni est réellement hors du cloud/de la VM —
seuls l'extériorité au checkout, la distinction d'avec
la destination et l'écriture durable vérifiée par
empreinte sont garanties ; l'opérateur doit fournir un
montage réellement externe. Aucun texte brut du modèle
dans le rapport ni le manifeste d'export (compteurs et
empreintes seulement). Témoins simulés : export nominal
49 checkpoints (24 `in_flight` + 24 après entrée + final,
séquence et sidecars vérifiés), refus chemin dans le
checkout / confondu avec la destination / inexistant /
mélange de runs / génération réelle sans export (zéro
activation, destination non réservée), échec d'export
simulé avant la 2e requête et après la 1re entrée (arrêt,
aucun appel suivant), variable d'environnement.

Manifeste hashes seuls :
`shion_data/data/while_lock_diagnostic_panel_manifest.json`,
ancre `639a9ca854e117316908c1cb96494bf604af5a85932adf63f9f8c2175c43970b`
figée avant génération (seul `protocol_sha256` a changé
pour l'export checkpoint, cas et calendrier identiques).

**Aucune génération avant revue Ylan** de ce plan, du
scorer diagnostic, du lanceur à blanc, du passage réel
simulé, des deux points 6433033131, de la publication
atomique 6433141594 et de l'export checkpoint hors-cloud
par requête. Aucun entraînement, banc figé
fermé, rien fusionné, Shion désactivé.
