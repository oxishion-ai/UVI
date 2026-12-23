# DEF + WHILE — prévol du contrôle de jetons, sans modèle

## Ce qui a été réellement testé

Ce prévol reproduit les appels de masquage par morceau de jeton du test
amont `tests/test-grammar-integration.cpp` de llama.cpp b13595, avec
la bibliothèque binaire officielle épinglée. Les IDs, morceaux de
texte et l'ordre des candidats sont synthétiques. On vérifie les
résultats du **vrai rejet natif** (`llama_grammar_reject_candidates_for_stack`)
et l'acceptation native (`llama_grammar_accept_token`) sur un clone
avant de consommer un morceau accepté. La succession de morceaux se
fait sur un état grammatical neuf, sans réparation. Les candidats
non conformes sont des leurres : même s'ils étaient mieux classés
par le backend factice, ils ne survivraient pas au masque.

- Préfixe `@UVI\n`, flèches DEF et WHILE, changement de ligne et
  indentation obligatoire, morceaux couvrant plusieurs caractères.
- Rejets : fences, prose, en-têtes sans flèche, corps sur la même
  ligne ou mal indenté, tabulations, pipe legacy, tokens vides.
- Condition de fin (pile vide) indisponible sur les préfixes incomplets,
  disponible après le script terminé ; même condition que
  `llama_grammar_apply_impl`, **pas un véritable EOG issu du tokenizer**.
- Concordance masque/acceptation pour les morceaux valides et invalides
  sur clones. Deux segmentations (morceaux synthétiques / octets ASCII)
  donnent le même script public ; état neuf réinitialisé entre requêtes.
- Un calcul syntaxiquement admissible mais faux est encore accepté
  par le masque : le parseur, le scoreur et les sondes restent nécessaires.

## Reproductibilité

Depuis le checkout UVI, fournir deux répertoires déjà disponibles :
source llama.cpp tag `b13595`, SHA
`3f463db4e79139350ce5ab235de63bcc4bb5efdd`, et bibliothèque de l'archive
officielle `llama-b13595-bin-ubuntu-x64.tar.gz` SHA-256
`a7a16bb3e3af3a8a4e88c279bc6b7edcb3de1b3d1246dc021cc6a6b147eb03fc`.
Le script vérifie source propre, deux bibliothèques et grammaire
épinglées, compile le témoin natif dans un dossier temporaire, exécute
et détruit le binaire temporaire. Pas de téléchargement par le script.

```sh
bash scripts/check_def_while_token_mask.sh /path/to/llama.cpp /path/to/llama-b13595
```

Le test natif doit retourner **224/224** contrôles réussis, avec le
verdict explicite et un code de sortie zéro. Aucun fichier GGUF n'est
nécessaire. Le test porte sur un script public inédit, pas sur un
exercice de mesure à recycler.

## Limites impératives

Il s'agit du **noyau natif de masquage** avec morceaux synthétiques et
non de l'appel `llama_grammar_apply_impl` avec le vocabulaire effectif du
modèle. L'adaptateur HTTP de production n'est pas encore intégré, la
propagation du champ `grammar` au sampler réel, les IDs EOG, les
morceaux du tokenizer du 7B et les performances réelles ne sont pas
validés. Aucune conclusion sur la fidélité VM du modèle, ni sur Shion.

Un futur candidat d'intégration distinct devra vérifier le chemin
réel du champ `grammar`, la consommation des états entre requêtes et
la conservation des sorties brutes sans réparation. Il sera testé
à blanc, sans génération, avant toute signature explicite pour un
nouveau lot privé. Une troncature reste non créditée, les échecs
d'infrastructure arrêtent sans relance, le calcul des paires est
inchangé. Ne pas utiliser les témoins publics ni les lots consommés
comme données de mesure. Ce dépôt ne contient pas le nouveau lot
privé, ses oracles, ses références, ses empreintes ni un fichier GO.

Aucun modèle ou serveur lancé, aucun entraînement, aucune fusion
sur les références, Shion désactivé.
