# DEF + WHILE — adaptateur et protocole apparié, prévol factice

## Périmètre autorisé

Cette passe ajoute un **double de transport en mémoire** et un protocole
de comparaison, sans modifier le runner historique, sans effectuer de
requête HTTP réelle vers un modèle, démarrer de serveur modèle, lire de poids ou de lot privé, ni
entraîner/activer Shion. Le double n'accepte que huit réponses
préalablement écrites ; l'entrée de prévol accepte quatre identifiants
synthétiques publics réservés `wire_fixture_0…3`. Ce ne sont pas
des cas d'évaluation. Aucun score du modèle n'est produit. Le double
ne dispose d'aucune URL, clé, paramètre de serveur ou accès à un réseau.
Un objet de transport différent est explicitement refusé.

## Protocole proposé (non autorisé en réel ici)

- Quatre *nouveaux* exercices d'évaluation distincts, spécialement
  choisis dans le sous-ensemble numérique de la grammaire ; deux
  requêtes par exercice, au maximum huit, zéro relance. Aucun exemple
  historique, aucun témoin public de grammaire ni de transport ; contrôler
  la disjonction avant signature, pas de prétention à une disjonction
  normalisée exhaustive si les anciens jeux ne sont pas inspectables.
- Même système, même prompt (rappel de syntaxe), mêmes entrées visibles,
  mêmes poids de référence, seed, max tokens et paramètres de sampling.
  Pas d'invariant variant selon le bras. **Seul le champ JSON `grammar`
  change** entre A et B. Le hash de la grammaire est épinglé à
  `3baa9e18c7cd4bf00f54eed22894165be44567c865dee5900f9de3cb461aecc1`.
- Ordre apparié déterministe AB, BA, AB, BA ; le futur lot et ordre
  exacts seront figés avant toute génération. Aucun feedback de la
  première réponse dans la seconde requête et aucune correction.
- Le constructeur produit les octets JSON pour le même chemin
  `POST /v1/chat/completions`, mais seul un double en mémoire les reçoit.
  Un test indépendant utilise le helper HTTP existant exclusivement
  vers une fixture JSON sur 127.0.0.1 (sans modèle) pour vérifier les
  champs reçus sur le chemin exact. Le serveur réel n'a pas été testé :
  l'intégration HTTP au runner et une vérification de l'application effective du sampler par jetons
  avec un backend factice seront à traiter dans un candidat distinct.
- Réponse brute strictement lue, contrôle du modèle, nombre de choix,
  type de contenu, absence d'appels d'outils, taille et motif d'arrêt.
  Ne jamais extraire les fences, compléter une flèche ou transformer
  du texte avant notation. Le scoreur borné **inchangé** évalue le
  format, le parseur, la structure, les traces VM/tree-walker et sondes
  lorsque la réponse est complète. Le scoreur ne prouve toujours pas
  l'utilisation dynamique effective du WHILE.
- Sur `finish_reason=length`, conserver l'observation du préfixe brut,
  marquer l'arrêt par limite et zéro crédit, sans l'exécuter même s'il
  semble parse-valide. Sur erreur de transport/enveloppe/scoreur,
  classer non mesurable, arrêter sans retry ; les requêtes non envoyées
  restent distinctes des échecs. Les huit requêtes planifiées restent
  le dénominateur de couverture ; seuls les couples **deux mesures
  effectives** contribuent à gains/pertes. Une réponse de format ou
  parse refusé est une mesure négative, pas une erreur d'infrastructure.
- Rapport : planifié/envoyé/réponses/mesurées/non envoyées, format
  accepté, parse évalué/accepté, longueur, fidélité comportementale
  VM par bras, paires complètes/incomplètes et gains/pertes appariés.
  Aucun texte brut ni oracle dans le rapport. Pas de score de
  conformité complète ; une avance grammaticale ne constitue pas un
  gain sémantique ou un entraînement de Shion.
- Avant tout réel : nouveau lot inédit validé séparément, candidat
  d'intégration et prévol factice, cinq identités exactes plus
  empreinte grammaire/protocole et run ID distinct signés directement
  par le propriétaire. Plafond strict 8, zéro relance, 45 min max,
  délais 180 / 300 / 90, une sauvegarde privée SHA-256 avant/après
  chaque requête, arrêt fail-closed sur écart, vérification du registre
  inter-redémarrage. Les deux branches de référence restent intactes.

## Rejeu

```sh
python -m pytest -q tests/test_def_while_grammar_wire_prep.py tests/test_def_while_grammar_wire_loopback.py
```

Le test complet apparié utilise uniquement des réponses manuscrites,
le vrai scoreur borné et quatre témoins synthétiques de transport.
Il provoque volontairement des gains/pertes factices afin de vérifier
le calcul des dénominateurs, un résultat faux mais parse-valide et un
arrêt `length` sans exécution VM. Les tests de transport refusent
enveloppes invalides, modèle différent, JSON mal formé/dupliqué,
appel d'outil, transport non factice ou réutilisé. Ce test prouve
le routage et la notation **factice**, pas l'efficacité de la
contrainte native en génération par jetons.
