# Shion : vérifier l’intention avant de réentraîner

**Statut :** évaluation uniquement. Les poids expérimentaux restent hors de l’IDE par défaut.
Le point de repère est le checkpoint natif du Cycle 6 :
`831b97664039ef8829d348b45d7ac5e71517d718108f20aac715a5fcd9166bb8`.
Ni le parseur, ni la VM du produit, ni les permissions ne changent.

## Ce que les Cycles 6 à 8 ont établi

| Jeu gelé | C6, décodeur de référence | C7, même décodeur | C8, décodeur actif |
|---|---:|---:|---:|
| Repère C5, VM terminée | 22/33 | 9/33 | 18/33 |
| Lot C7, VM terminée | 20/30 | 11/30 | 15/30 |
| Lot C8, VM terminée | 18/30 | 13/30 | 18/30 |

Ces contrôles C6 et C7 utilisent la même recherche à admission VM. Ainsi,
sur C8, le meilleur résultat publié ne progresse pas. L’ablation C8 sans
aide de copie termine **19/30**. Dans tous ces cas : **0** en fidélité et
**0** en dialogue sur ces trois lots. Le score publié **25/36** de syntaxe
du C6 concernait un autre lot et n’est pas le dénominateur de cette
comparaison. Voir les [résultats C6](SHION_CYCLE6_RESULTATS.md),
[C7](SHION_CYCLE7_RESULTATS.md) et [C8](SHION_CYCLE8_RESULTATS.md).

Les contraintes d’indentation et de blocs filtrent les plans mal formés. Le
filtre d’admission C7–8 exécute un candidat dans la VM isolée et exige
seulement l’absence d’erreur. Parmi les candidats admis, la recherche
privilégie la probabilité issue du modèle. La copie de faits et de littéraux
du C8 aide à restituer certains morceaux, pas à choisir leur rôle ou leur
ordre. Ni l’admission ni la copie ne savent si l’instruction demandait
d’imprimer *avant* une modification, de renvoyer une valeur à l’appelant,
ou de modifier un état sans affichage. C’est volontaire : le corrigé ne doit
jamais participer à la génération ni au classement des candidats.

L’ancien score de fidélité ne vérifiait déjà **pas seulement la syntaxe** :
il comparait une trace exacte, parfois un état final et des propriétés AST.
Mais une seule exécution ne distingue pas toujours un calcul correct d’une
sortie recopiée ou d’une branche qui ne marche que pour l’exemple. Pour le
dialogue, une liste de mots attendus peut manquer une négation ou accepter
deux affirmations contradictoires. Les nouveaux scores sont distincts et ne
réécrivent pas les résultats C6–8.

### Rejeu ciblé des 30 demandes de code C8

Avec le checkpoint et le décodeur actifs du C8, 12 demandes n’ont produit
aucun candidat admissible. Sur les **18 candidats exécutables**, **18** ont
une trace trop courte, dont **9** n’affichent rien. **12** omettent au moins
un type de nœud AST explicitement exigé. Ces catégories se recoupent.
Même sans les contraintes d’AST ou d’état, **aucun des 18** n’aurait passé :
leur sortie ne correspondait jamais à celle demandée.

- Solde **76 → 80 → 74** : le script valide initialise 76, affiche
  seulement **4**, puis se termine sans les deux mises à jour.
- Condition composée : **« orceau », puis 76** étaient attendus. Le
  script utilise une comparaison inversée et omet le deuxième bloc.
  À la valeur testée, il affiche tout de même **« orceau »** : un seul
  contrôle du premier affichage aurait donné un faux positif.
- Fonction de soustraction : sur une demande avec 76, C8 génère une
  définition qui ajoute 5 et ne l’appelle jamais. Le C6 et le C7
  réévalués sur ce même exemple omettent aussi l’appel. Une définition
  inutilisée n’empêche pas la VM de terminer.
- Routine avec `@STOP` : au lieu de **76, puis « ailette »**, le
  programme affiche seulement **« ailette »** ; routine, appel et arrêt
  explicite sont absents. Ne jamais afficher l’épilogue ne démontre
  donc pas que l’arrêt demandé est correctement placé.

Les motifs se répètent sur les trois variantes de chaque famille, et les
12 abstentions concernent quatre familles entières. Dans un rejeu ciblé des
huit premières consignes, le décodage de référence donne **5/8** exécutables
avec les poids C6 et **4/8** avec C7, contre **6/8** pour C8 actif ; chacun
produit trois scripts silencieux et aucun ne satisfait l’intention. Ce
sous-échantillon illustre un défaut partagé, pas un nouveau classement.

Le rejeu établit ce qui manque **dans le candidat retenu**, pas si une
solution correcte figurait ailleurs dans le faisceau avant élagage.

## Nouvelle mesure (hors entraînement)

```bash
python -m shion_native.intent_eval --fixture-smoke
python -m shion_native.intent_eval --checkpoint /chemin/vers/best.pt --threads 2
```

Le premier mode vérifie les références sans charger de modèle. Le second
rejoue un checkpoint natif (Linux) et publie le SHA-256 du jeu et des poids.
Le modèle génère **une seule fois** par consigne et ne reçoit ni les entrées
de test, ni les sorties attendues, ni les assertions. Les contrats ne font
partie d’aucun corpus d’entraînement ou de sélection. Ce jeu public sert de
repère stable ; il faut un nouveau jeu gardé à part pour tester une
généralisation future sans adapter les poids ou le décodeur à ces exercices.

- **Code :** parseur réel, puis VM isolée neuve sans capacité hôte par cas.
  Quatre consignes sont testées sur **14 entrées** incluant égalité, valeurs
  négatives et zéro tour. Un exercice passe seulement si chaque cas termine
  avec la trace dans le bon ordre, l’état final typé attendu et les types
  de nœuds demandés. Le rapport sépare syntaxe, exécution et intention et
  compte les écarts de trace, d’état ou de structure. Exemple : afficher
  le bon `0` ne suffit pas si l’état impose la **chaîne** `"0"`.
- **Dialogue :** quatre réponses factuelles courtes et vérifiables, dont
  une sortie du script courant et un cas sans source. Le score sépare
  les faits, les contradictions et la concision. La forme attendue est
  le fait demandé seul, ou le fait suivi d’une précision nécessaire ;
  quand la source manque, dire ce qui manque plutôt qu’inventer une trace.
  La réponse complète doit respecter un motif borné, pas simplement
  contenir le bon mot. Ce test n’est pas une note humaine de conversation :
  il peut refuser des paraphrases exactes non prévues.

### Repère mesuré sans entraînement

| Poids natifs, même décodage | Parseur (exercices) | VM terminée (cas) | Intention (cas / exercices) | Dialogue court et exact |
|---|---:|---:|---:|---:|
| C6 | 1/4 | 3/14 | 0/14 · 0/4 | 0/4 |
| C7 | 0/4 | 0/14 | 0/14 · 0/4 | 0/4 |
| C8 | 1/4 | 3/14 | 0/14 · 0/4 | 0/4 |

Même budget (160 jetons et 384 passes de recherche au plus), mêmes réglages
du parseur et d’aide factuelle. Pour les contrats avec entrées fournies, on
n’exécute pas de candidat avant d’injecter les entrées : ce serait tester
un autre programme. Les trois checkpoints répondent brièvement sur 4/4
cas de dialogue, mais aucun ne satisfait le contrat factuel. Sur l’exercice
typé, C6 affiche les trois bonnes valeurs, sans l’état ni la structure
demandés ; C8 manque à la fois la trace et l’état. Le mode référence
valide 14/14 cas de code et 4/4 dialogues. [Rapport brut](shion-intention-v1.json).


## Proposition avant une reprise

1. **Fixer le repère.** Conserver C6 et les anciens jeux gelés. Sur le nouveau
   jeu, publier le score brut par critère et par famille, plus le dénominateur
   (refus et réponses vides inclus). Comparer les poids avec le même budget
   et le même chemin de génération pour isoler l’effet de l’entraînement ;
   rapporter séparément tout changement du décodeur.
2. **Superviser l’intention, pas le succès de la VM seul.** Pour un éventuel
   lot borné, créer des paires *d’entraînement* où une seule contrainte change
   (ordre des traces, seuil inclus/exclu, type ou état final), avec un attendu
   validé par le véritable moteur. Associer chaque réponse à un plan bref
   (entrées, comportement, sorties), puis au code. Sur le développement uniquement, examiner si une bonne
   solution apparaît dans le faisceau et si le modèle la classe en tête : ces
   deux échecs appellent des corrections différentes. Pour le dialogue,
   superviser le fait demandé, ou une demande de précision quand la source
   courante manque. Pas de LLM tiers ni de corrigés issus du jeu gelé.
3. **Critère pour poursuivre, pas pour activer.** Je propose un seul cycle
   pilote après validation. Exiger une amélioration stricte sur la fidélité
   **et** le dialogue par rapport au C6 à décodage identique, reproduite sur un
   second jeu inédit, sans recul de l’exécution ni des garde-fous. Vu la taille
   du jeu actuel, ne pas interpréter ce pilote comme une preuve de qualité :
   pour envisager une activation, viser au moins 80 % sur chacun des deux axes,
   sur deux jeux indépendants et suffisamment fournis, et contrôler les
   réponses de dialogue sur un échantillon humain. Aucun entraînement, APK,
   déploiement ni reprise automatique n’est autorisé par ce diagnostic.
