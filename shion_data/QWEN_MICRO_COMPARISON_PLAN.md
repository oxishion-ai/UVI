# Comparaison CPU Qwen2.5-Coder-7B / Micro v5 — fiche de plan

Proposition Ylan 7873872605. **Aucun modèle lancé ni entraîné,
aucune génération, banc figé fermé.** Cette fiche est soumise à
revue avant toute inférence. Qwen est une référence expérimentale
externe, pas une dépendance du runtime UVI/Shion. Le vérificateur
hors prompt sert seulement au diagnostic du premier écart ; il ne
répare rien et n'augmente aucun score. L'ancien 3/12 n'est pas
réutilisé comme score comparable.

## Disponibilité locale vérifiée le 19 déc. 2026 vers 21 h 09 (Paris)

- CPU : 4 vCPU AMD EPYC, AVX/AVX2/AVX-512/FMA/F16C présents.
- RAM nominale : environ 7,8 Gio, mais seulement environ
  0,27 Gio `MemAvailable` au moment du contrôle ; swap libre
  environ 0,82 Gio, explicitement non compté comme RAM.
- Disque libre : environ 141 Gio.
- Poids Qwen : **absents** des emplacements locaux inspectés
  (`~/workspace`, `~/.cache`) : aucun GGUF ni dossier de poids
  Qwen trouvé. Seule la recette historique
  `training/config_qwen25_coder_7b.json` existe dans l'ancien
  checkout Phase 2 ; elle ne contient pas de poids.
- Runtime : ni `llama-cli`, ni `llama-server`, ni Ollama, ni
  `llama_cpp`, ni Transformers/PyTorch installés.
- Micro v5 : checkpoint local présent, identité épinglée
  `5fe06082…`, tokenizer `0232448a…`.

Conclusion de disponibilité locale : le comparatif **n'est pas
lançable ici en l'état** (poids/runtime absents, RAM locale
insuffisante au contrôle). Côté revue, Ylan a préparé sans
charger de modèle le GGUF officiel
`qwen2.5-coder-7b-instruct-q4_k_m.gguf` (4 683 073 536 octets,
SHA-256 `509287f78cb4d4cf…800894d3c`) et llama.cpp CPU
build `b13525`, commit `a902b6a89`, avec environ 8,9 Gio
disponibles au contrôle. Aucun téléchargement ni chargement
n'a été fait dans l'environnement Piko.

## Lot dev distinct figé avant génération

`shion_data/qwen_micro_comparison_panel.py`, manifeste hashes
seuls `data/qwen_micro_comparison_panel_manifest.json`, ancre
`ce1c7841…` (actualisée avant toute génération, Ylan
6426155594, 7874170020/7874181765 puis
7874278462/7874326465 ; les anciennes ancres décrivaient le
score à trois critères, puis le protocole sans artefact/runtime
épinglés, puis sans les paramètres réels finaux) :

- 24 cas, 4 familles × 6 : DEF+WHILE nommé, DEF+imbrication
  nommé, DEF+boucle+condition nommé, diagnostic DEF nommé.
- Tous les cas imposent un nom et une signature exacts (24/24)
  et une construction AST ; références vérifiées parseur +
  interpréteur + VM, traces calculées indépendamment.
- Contrôle sémantique par appel supplémentaire hors des appels
  affichés, pour refuser une sortie seulement mémorisée sur les
  valeurs nominales ; le nom exact reste mesuré séparément.
- Disjoint du banc figé par empreintes épinglées prompt+trace,
  et disjoint en signatures de prompt normalisées du panel v10,
  du lot d'ablation contrat 48 et du générateur v11
  (tests reproductibles, même normaliseur).
- 24 consignes distinctes, 4 gabarits normalisés : mesure
  ciblée, pas de généralisation. Jamais entraîné.

## Protocole reproductible et budget borné

- Une génération par cas et par backend : 24 Micro + 24 Qwen,
  **48 générations maximum**, aucun réessai, aucune réparation,
  aucun scaffold/contrat dans le prompt, aucun entraînement.
- Même ordre de cas des deux côtés. Micro reçoit la consigne
  utilisateur dans son format historique Q/R. Qwen reçoit le
  `SYSTEM_PROMPT` UVI épinglé par SHA-256 dans le manifeste du
  protocole + la même consigne, via son propre gabarit de chat,
  sans few-shot. Cette différence de contexte est déclarée :
  Micro a été entraîné sur UVI, Qwen est une base externe.
- Micro v5 : identité checkpoint/tokenizer épinglée ci-dessus,
  T=0,2, top_p=0,9, pénalité de répétition 1,0, fréquence 0,
  ngram 0, 160 tokens max, graine 1234.
- Qwen2.5-Coder-7B-Instruct GGUF Q4_K_M épinglé ci-dessus,
  `llama-server` CPU b13525/a902b6a89 sur `127.0.0.1`, port
  local éphémère ou explicite, GPU désactivé, **un seul slot
  (`--parallel 1`) de 2 048 tokens, pas de warmup
  (`--no-warmup`)** — paramètres réels du prévol Qwen côté
  revue (Ylan 7874326465 : journal 1 slot de 2 048 tokens,
  `/health` OK, alias annoncé en 8,1 s, serveur arrêté, aucune
  requête de génération) : T=0, top_p=1,
  top_k=1, pénalité de répétition 1,0, 192 tokens max,
  graine 1234, contexte 2 048, 4 threads, timeout 180 s par
  cas. Messages système et utilisateur distincts transmis à
  `/v1/chat/completions`, réglages du manifeste à chaque cas,
  journal par ID/statut seulement, aucun texte publié.
- Budget mural : **90 minutes maximum par exécution séparée**,
  appliqué par le lanceur avant chaque cas : au-delà, aucun cas
  supplémentaire n'est généré, les cas restants comptent en
  panne d'infrastructure et le comparatif est non comparable.
  La durée murale et la limite sont dans le rapport scellé ;
  l'agrégateur refuse une durée déclarée hors limite. Un
  timeout compte comme échec du cas, sans relance. Si un
  prévol échoue, arrêt sans score partiel comparable.
- **Même checkout complet des deux côtés** : empreinte SHA-256
  sur le chemin et le contenu de chaque fichier suivi du
  checkout, portée par la provenance des deux rapports et
  exigée identique par l'agrégateur ; les entrées réelles
  refusent un arbre suivi non propre (modifications ou
  fichiers non suivis) avant tout chargement. Pas de copie
  partielle de fichiers.
- Prévols fail-closed avant chargement : ancre du lot,
  identité Micro, SHA-256 des poids Qwen, version llama.cpp,
  RAM disponible ≥ 6,0 Gio pour Qwen (swap exclu), aucun accès
  au banc figé.

## Métriques et lecture préenregistrées

Critère principal, par cas puis agrégé /24, figé avant toute
génération sous **`full_compliance`** : **fidélité VM dev ET
structure scopée à la fonction imposée ET nom exact
défini+appelé ET signature exacte**, sur le même cas. Le
triple original (VM + structure globale + nom) est conservé
en diagnostic seulement (`triple_intersection`). Pour
DEF+boucle+condition, la condition doit être réellement
imbriquée dans la répétition (`condition_in_loop`), pas
seulement présente dans la fonction ; répétitions imbriquées
spécifiées de même par constats AST nommés (`nested_loops`).
Rapportés séparément, jamais fusionnés : parse, run, fidélité
VM, structure globale et scopée, nom exact, signature,
contrôle sémantique, triple diagnostic, `full_compliance` ;
agrégats appariés par famille et perdus/gagnés Micro→Qwen.
Aucun prompt, corrigé, poids ou sortie brute publié.

Exécutions séparées sans transférer de poids privés : Micro
chez Piko, Qwen dans l'environnement de revue, même
manifeste/scorer/réglages déclarés, rapports par ID sans
texte brut pour agrégation (`run_backend` +
`merge_separate_reports`, fail-closed). L'agrégateur refuse
les rapports factices et verrouille schéma, producteur,
manifeste, protocole, scorer, réglages, provenance backend,
journal par ID, agrégat recalculé, implications des
métriques (dont `full_compliance` malgré parse/run faux) et
empreinte du rapport. Panne d'infrastructure distinguée d'un
échec de génération (`infra_failure`, rend le comparatif non
comparable) ; pas de comparaison de vitesse entre machines.
Les entrées réelles séparées sont préparées et exigent une
confirmation explicite plus leurs prévols ; aucune génération
n'a eu lieu.

Lecture : ce comparatif dit seulement si une base code externe
quantifiée, avec le contexte UVI déclaré, dépasse la baseline
Micro v5 sur ce lot ciblé. Il ne valide ni une intégration, ni
un entraînement, ni une ouverture du banc figé, ni une fusion.

## Lanceur prouvé à blanc (Ylan 6426116848)

`shion_data/qwen_micro_comparison_evaluator.py` prouve le chemin
24 Micro + 24 Qwen au backend factice, même ordre de cas,
réglages par backend transmis et uniformes, aucun réessai
(une exception backend compte comme échec du cas). Le mode réel
refuse fail-closed tant que l'amendement n'est pas relu :
artefact Qwen épinglé par SHA-256 (Ylan a retrouvé le GGUF
officiel Q4_K_M, 4 683 073 536 octets, même empreinte que
l'essai historique ; aucun téléchargement fait ici), version
llama.cpp, RAM disponible ≥ 6,0 Gio au prévol.

Entrées réelles préparées (Ylan 7874170020/7874181765),
testées sans modèle : `--run-micro` vérifie l'identité v5
exacte avant construction du moteur ; `--run-qwen` vérifie
nom/taille/SHA/magic du GGUF, version `llama-server` et RAM
avant démarrage local, avec `--parallel 1 --ctx-size 2048
--no-warmup`. `--merge` agrège les deux rapports
réels séparés. Sans `--confirm-real-generation`, les entrées
réelles refusent avant tout chargement.

Prévol Micro réel sans génération (`--preflight-micro
--confirm-real-preflight`, Ylan 7874326465) : même checkout
complet propre, identité checkpoint/tokenizer exacte, moteur
construit (poids globaux + fusions BPE chargés/vérifiés),
config épinglée, chaque couche lue une fois, réglages du
manifeste exacts, puis arrêt — aucune génération, aucun
forward, aucun prompt. Le lanceur final est ainsi épinglé ;
le comparatif attend le feu vert séparé.

Contrôles séparés dans le scoring, testés hors exemples :
nom imposé défini+appelé, signature exacte (paramètres et
ordre, une seule définition), structure AST de la famille, et
appel supplémentaire avec des arguments absents des appels
affichés, sur la fonction réellement définie. La fidélité VM
dev inclut cet appel : une trace nominale mémorisée échoue.
Références 24/24 sur tous les contrôles ; fonction cohérente
renommée, paramètre renommé, structure absente à logique
correcte et sorties nominales mémorisées échouent chacun au
contrôle visé, sans masquer les autres.
