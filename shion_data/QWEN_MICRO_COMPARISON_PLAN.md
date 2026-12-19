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

Conclusion de disponibilité : le comparatif **n'est pas lançable
en l'état**. Il faut d'abord, dans un amendement relu avant
génération : identifier l'artefact exact déjà évalué par Axi
(ou approuver explicitement l'obtention gratuite de l'artefact
officiel), épingler source/nom/taille/SHA-256/licence, installer
ou fournir llama.cpp avec version épinglée, et retrouver au
moins 6,0 Gio de RAM réellement disponible avant chargement.
Aucun téléchargement n'a été fait pour cette fiche.

## Lot dev distinct figé avant génération

`shion_data/qwen_micro_comparison_panel.py`, manifeste hashes
seuls `data/qwen_micro_comparison_panel_manifest.json`, ancre
`98afe88c…` (actualisée avant toute génération, Ylan
6426155594 ; l'ancienne ancre `a7b0801f…` décrivait l'ancien
score à trois critères) :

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
- Qwen2.5-Coder-7B-Instruct GGUF Q4_K_M, llama.cpp CPU :
  T=0, top_p=1, top_k=1, pénalité de répétition 1,0,
  192 tokens max, graine 1234, contexte 2 048, 4 threads,
  timeout 180 s par cas. Version du binaire et ligne de
  commande exacte enregistrées avant génération.
- Budget mural total : 90 minutes maximum. Un timeout compte
  comme échec du cas, sans relance. Si un prévol échoue, arrêt
  sans score partiel comparable.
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
`merge_separate_reports`, fail-closed). Prévol des deux
environnements avant démarrage ; panne d'infrastructure
distinguée d'un échec de génération (`infra_failure`, rend le
comparatif non comparable) ; pas de comparaison de vitesse
entre machines. Lanceurs réels et prévol des deux
environnements restent à prouver avant génération.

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
