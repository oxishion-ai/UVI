# Axe 5 : mesures des variables locales et des appels

Ce lot établit une référence mesurée. Il ne change ni la VM livrée, ni
le compilateur, ni le format bytecode. Les prototypes ne sont employés
que par le banc.

```sh
python benchmarks/bench_frames.py --runs 21
python benchmarks/bench_frames.py --runs 21 --case recursion
```

## Ce que le banc compare

- **dict** : la frame actuelle de la VM, avec un dictionnaire pour les
  variables nommées (paramètres compris) et un autre pour les indices
  privés émis par le compilateur.
- **slots** : mêmes deux dictionnaires, mais les attributs de la frame
  Python sont fixes (`dataclass(slots=True)`).
- **dense** : comme **slots**, avec une liste pour les indices privés
  de 0 à 63 et un dictionnaire de repli au-delà. Les variables nommées
  restent dans leur dictionnaire.

Les trois exécutent le même programme, précompilé une seule fois.
Les cas couvrent une boucle, des appels courts, des écritures dans un
tableau et une récursion où un compteur privé reste vivant pendant
l’appel enfant. Les temps excluent la compilation et le profilage
d’opcodes ; l’ordre des variantes change de tour en tour. Le pic est
mesuré par `tracemalloc` dans une exécution séparée, en octets alloués
par Python, pas en RSS. Chaque exécution compare le nombre de pas, la
sortie et les variables finales.

Le mode débogage attache le débogueur réel, sans pause dans le banc
chronométré. Un test séparé vérifie qu’un point d’arrêt conditionnel en
récursion présente les mêmes variables et la même pile d’appels avec
une condition arithmétique. Les conditions à court-circuit (`AND` et
`OR`) ont une limite préexistante dans le débogueur VM : les cibles de
saut restent symboliques lors de leur évaluation. Ce lot ne la change pas.
Les mesures sont locales à la machine et ne servent pas de seuil CI.

## Mesure de référence

CPython 3.12.16 sur x86-64, 21 répétitions appariées. Sans débogueur :

| Programme | Pas | dict, médiane | slots, médiane | dense, médiane | Pic dict → slots → dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmétique | 112 020 | 28,73 ms | 28,41 ms | 31,75 ms | 2 608 → 2 576 → 2 416 o |
| Appels courts | 63 023 | 21,78 ms | 21,67 ms | 23,18 ms | 3 256 → 3 128 → 2 952 o |
| Tableau | 68 026 | 18,68 ms | 18,90 ms | 20,97 ms | 155 400 → 155 344 → 155 184 o |
| Récursion | 276 343 | 75,01 ms | 76,03 ms | 79,18 ms | 11 784 → 10 952 → 7 192 o |

Le gain de mémoire du prototype dense atteint 39 % du pic en récursion,
mais reste faible sur le tableau dont le contenu domine le pic.
Les décomptes de la version actuelle montrent aussi 40 241 lectures
nommées contre 27 843 lectures de compteurs sur le scénario récursif :
la densification mesurée ne change pas toutes les lectures de la VM. Avec
le débogueur, le dense ralentit encore les trois cas non récursifs
(4,2 à 11,0 % selon les médianes appariées). En récursion avec débogueur,
l’écart de temps apparié est faible (+1,1 % en faveur du dense), et le
pic passe de 21 960 à 17 288 octets. Ce n’est pas un gain général de
vitesse.

## Décision pour le moteur

Conserver la représentation actuelle pour ce lot. Le prototype dense
économise de la mémoire, surtout quand plusieurs frames avec boucles
restent empilées, mais l’accès via son adaptateur Python coûte du temps.
Il ne mesure pas un futur accès direct par indice dans la boucle VM.

Un premier changement ciblé peut évaluer les métadonnées fixes seules,
sans toucher aux noms, aux opcodes ou au comportement de la portée.
Une éventuelle spécialisation des variables nommées devra distinguer un
slot non initialisé d’une valeur locale comme `0`, préserver le repli
vers la portée parente, `_retour`, les modules et les instantanés du
débogueur. Les indices privés ne sont pas des variables nommées.
Rejouer les limites et la parité, puis le banc existant, notamment le
scénario `@admin`, avant d’adopter un changement.
