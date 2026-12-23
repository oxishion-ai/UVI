# DEF + WHILE — préparation de décodage contraint (sans génération)

## Objectif et périmètre

Le diagnostic agrégé a identifié un verrou avant la machine virtuelle :
quatre refus de format et quatre en-têtes de bloc refusés. Cette passe
fournit une grammaire GBNF de **production** (pas une réparation après
génération) pour une famille volontairement étroite de scripts UVI.7.
Elle n'est pas activée dans le runner, dans l'IDE ou dans Shion.

Un script complet doit commencer exactement par `@UVI\n`, comporter un
DEF à en-tête terminé par ` ->\n`, une seule boucle `%%` dans le DEF
avec la même terminaison, un corps non vide indenté de huit espaces,
un retour et au moins un CALL suivi d'un affichage. Les niveaux de
bloc sont explicites, les séparateurs legacy, Markdown, prose,
directives administratives et blocs imbriqués supplémentaires ne font
pas partie du langage accepté. Le sous-ensemble numérique comprend
affectations, opérations arithmétiques simples, comparaison unique,
parenthèses, paramètres/arguments et appels top-level.

Le fichier `shion_data/grammars/def_while_indented.gbnf` ne contient
aucun nom, valeur, réponse ou invariant d'un lot d'évaluation privé.
Les témoins publics manuscrits ne sont **pas** un nouveau lot de
génération et ne doivent pas être recyclés dans une future mesure.

## Intégration future, interdite durant la préparation

`prepare_constraint()` fournit seulement une prévisualisation JSON
avec le champ candidat `grammar`, le SHA-256 et
`generation_authorized: false`. Aucun transport, aucune URL, aucun
poids, aucun serveur, aucune autorisation de génération ni modification
du runner existant. Le code source épinglé de llama.cpp b13595
(`tools/server/server-common.cpp`) lit le champ `grammar` dans
les paramètres de requête ; les tests ci-dessous utilisent la vraie
implémentation grammaticale de cette version sans initialiser de vocabulaire
modèle. L'intégration à l'endpoint de chat et au décodage par jetons
reste à vérifier dans une étape ultérieure expressément autorisée.
Un candidat séparé devra préserver le limiteur, les sauvegardes, les
empreintes, l'arrêt sur écart, et un nouveau lot disjoint signé. Le lot
précédent est consommé. Aucun appel de diagnostic réel dans cette passe.

## Garanties et limites

- Un texte **complet accepté par cette grammaire** satisfait la forme
  des deux en-têtes, le préfixe et les niveaux d'indentation ciblés.
- Le retour d'une génération interrompue (limite de tokens, timeout)
  peut être un préfixe incomplet ; on ne le complète pas artificiellement.
- Ce n'est pas la grammaire générale de UVI. Les identifiants, arités,
  signatures, portée, retour effectif, invariant, terminaison et résultats
  relèvent toujours du parseur réel et des vérifications VM/contrat.
  La grammaire accepte par exemple des paramètres dupliqués, et un
  calcul arithmétique faux mais syntaxiquement correct. Deux témoins
  explicites rendent ces limites testables.
- Ne pas compter une absence de syntaxe rejetée comme une réussite VM,
  ni considérer une contrainte plus étroite comme une amélioration
  intrinsèque du modèle. La comparaison éventuelle devra être appariée
  à paramètres identiques, avec dénominateurs et échecs de format,
  parse, fin de génération et comportement séparés.
- Aucune réécriture, extraction Markdown ni ajout automatique de flèche
  après production. Conserver le score du script brut exactement donné.

## Rejeu CPU factice

```sh
python -m pytest -q tests/test_def_while_grammar_prep.py
python -m scripts.check_def_while_grammar /path/to/gbnf-validator
```

Le premier test utilise les deux moteurs UVI indépendants pour six
témoins manuscrits, leurs sorties attendues et variables finales,
les deux limites décrites et le caractère inerte de la prévisualisation.
Le second impose le verdict explicite de l'utilitaire natif :
6 acceptations syntaxiques, 18 rejetées, 2 limites acceptées.

Construction de l'utilitaire natif hors checkout UVI :
récupérer llama.cpp tag `b13595`, commit
`3f463db4e79139350ce5ab235de63bcc4bb5efdd`, et l'archive officielle
`llama-b13595-bin-ubuntu-x64.tar.gz` (SHA-256
`a7a16bb3e3af3a8a4e88c279bc6b7edcb3de1b3d1246dc021cc6a6b147eb03fc`).
Depuis sa source, compiler l'utilitaire amont **inchangé**, lié à
la bibliothèque libllama de cette archive :

```sh
lib=/absolute/path/to/llama-b13595
c++ -std=c++17 -O2 -Iinclude -Iggml/include -Isrc \
  tests/test-gbnf-validator.cpp -L"$lib" -Wl,-rpath,"$lib" \
  -lllama -lggml-base -o /tmp/gbnf-validator
```

Ce binaire ne charge ni fichier GGUF, ni modèle, et ne lance pas un
serveur. Le test vérifie la chaîne de verdict (le test natif peut
sortir avec le code 0 même en cas d'entrée refusée). Les fichiers
temporaires sont des exemples publics uniquement.
