# Vérification AST et garde-fous du diagnostic PR 13

Base : `c55e2b9cedd6f3076c675e435214471a6a151484`. La branche
d’audit `codex/audit-triplet-call-9568c58` à `177f8a0` documente des
faux positifs du correcteur, pas une trace de construction de l’AST montrant
une boucle vide ou une substitution des comparateurs.

Vérification locale sans modèle : les 12 références pertinentes du comparatif
historique (inspection des références seulement, aucune génération) et les
6 références du lot de boucles actuel ont un bloc de boucle non vide et
exécutent la trace de référence dans l’interpréteur et la VM. Les formes
inspectées conservent leurs comparateurs. Deux sondes inédites du pont
Python→UVI vérifient explicitement l’emplacement de l’assignation et les
comparateurs stricts `<` et `>`. Cela ne permet pas de conclure sur un
autre pipeline, ni de blanchir ou d’incriminer le modèle dans les résultats
antérieurs. Un SHA et une entrée minimale supplémentaires sont nécessaires
si un autre chemin produit le symptôme décrit.

Corrections limitées aux deux nouveaux diagnostics, sans toucher au
parseur moteur ni réinterpréter les anciens scores :

- Boucles : un appel de référence puis une intervention discriminante par
  paramètre, contrôlée à l’avance par un oracle indépendant. Les neuf
  mutants avec paramètre ignoré sont tous rejetés malgré leur trace initiale correcte.
- Triplet : deux appels correspondant aux arguments demandés, chacun
  immédiatement suivi de l’affichage de la destination imposée. Les six
  mutants « mauvais appel + affichage littéral » sont rejetés, même quand
  leur trace VM est correcte.

Aucun modèle chargé, aucune génération, aucun entraînement, aucune
ouverture du banc figé. Les nouveaux manifestes ne modifient pas les
consignes ni leur ordre ; ils ancrent les contrôles désormais appliqués.
