# Vérification AST et garde-fous du diagnostic PR 13

Intégration du 20 décembre 2026 (feu vert d'Axel) : un seul
commit sur PR #13 reprenant les contrats scorer de Ylan
(branche `ylan/ast-audit-diagnostic-guards` @ `3788343`,
base `c55e2b9`) — `parameter_controls` validé fail-closed
pour les boucles, paires CALL exactes arguments dans
l'ordre pour le triplet — plus l'isolation du composant
de l'audit §3, le refus propre d'une référence absente,
et les deux régressions AST complémentaires (pont
Python→UVI de Ylan, `tests/test_ast_diagnostic_audit.py` ;
DEF+WHILE natif indenté, `tests/test_indent.py`). Aucune
fusion de branches, aucune génération, aucun entraînement,
banc figé fermé, Shion désactivé, 7B référence externe
uniquement, les 24 cas du comparatif non recyclés.

La branche d'audit `codex/audit-triplet-call-9568c58` à
`177f8a0` documente des faux positifs du correcteur, pas
une trace de construction de l'AST montrant une boucle
vide ou une substitution des comparateurs. Astra a retiré
sa piste AST après rejeu : aucun défaut reproductible sur
les boucles ni sur les comparaisons, convergence des
trois côtés (Piko, Ylan, Astra).

Vérification locale sans modèle : les références
pertinentes du comparatif historique (inspection des
références seulement, aucune génération), les 6 références
du lot de boucles et les 12 du triplet ont un bloc de
boucle / un corps non vide et exécutent la trace de
référence dans l'interpréteur et la VM. Les formes
inspectées conservent leurs comparateurs (`>`, `<`, `==`,
`!=`, `>=`, `<=`). Deux sondes du pont Python→UVI
vérifient explicitement l'emplacement de l'assignation et
les comparateurs stricts `<` et `>`. Cela ne permet pas de
conclure sur un autre pipeline, ni de blanchir ou
d'incriminer le modèle dans les résultats antérieurs. Un
SHA et une entrée minimale supplémentaires sont
nécessaires si un autre chemin produit le symptôme décrit.
Le parseur n'a pas été modifié, faute de reproduction.

Corrections limitées aux deux diagnostics, sans toucher au
parseur moteur ni réinterpréter les anciens scores :

- Boucles : un appel de référence puis une intervention
  discriminante par paramètre (`parameter_controls`),
  contrôlée à l'avance par un oracle indépendant et
  validée fail-closed au scoring (complet, un seul
  paramètre touché, résultat différent) ; base et
  contrôles exécutés séparément sur le candidat d'origine.
  Les neuf mutants avec paramètre ignoré sont tous rejetés
  malgré leur trace initiale correcte. Ancre manifeste :
  `fd7d1c0349b4bb845f8e46a034b9bcd9f8aa5dc7e13a7fedb773f03dbc0a3938`
  (identique à celle de la branche de Ylan ; consignes,
  codes et calendrier inchangés).
- Triplet : exactement deux appels correspondant aux
  arguments demandés dans l'ordre, chacun immédiatement
  suivi de l'affichage de la destination imposée, aucune
  autre action de niveau supérieur. Les six mutants
  « mauvais appel + affichage littéral » sont rejetés,
  même quand leur trace VM est correcte ; les arguments
  permutés (produit commutatif, trace juste) aussi.
  Référence absente du record : refus fail-closed propre.
- Triplet, isolation du composant (audit §3, Ylan
  7878547813) : pas d'écriture de `_retour` dans le trou
  assignation, pas de réaffectation dans le trou retour,
  `_retour` combiné dépendant de la variable
  intermédiaire demandée. Les 9 variantes sont des
  négatifs committés ; la violation est un diagnostic
  séparé des formes brutes et conditionne
  `component_diagnostic` et `full_compliance`. Ancre
  manifeste :
  `a42b418e96c17f048280ff4939425fb0a53fcf2b5a819cb161155ce9f4711be7`
  (cas et calendrier inchangés, seul `protocol_sha256`
  change par rapport au contrat précédent).

Restent hors de cette intégration, à décider avant toute
mesure : la politique de format des blocs (CRLF, casse,
blocs multiples — audit §4 ; les diagnostics de format
restent séparés des scores bruts) et la validation
d'ancre dans l'appel direct `run_dry_run` (audit §5).
Aucun modèle chargé, aucune génération, aucun
entraînement, aucune ouverture du banc figé. La reprise
du diagnostic des causes d'échec sur les familles non
maîtrisées attend le rejeu de Ylan de ce commit.
