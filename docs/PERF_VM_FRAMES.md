# Axe 5 : mesures des variables locales et des appels

Le premier lot a établi une référence sans modifier le moteur. Le
deuxième retient uniquement les attributs fixes de la frame Python ; le
compilateur et le format du bytecode restent inchangés.

```sh
python benchmarks/bench_frames.py --runs 21
python benchmarks/bench_frames.py --runs 21 --case recursion
```

## Lot 1 : ce que le banc compare

- **dict** : disposition historique de la frame, avec un dictionnaire pour les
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

## Mesure de référence du lot 1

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

## Décision après le lot 1

Ne pas adopter les compteurs denses. Le prototype dense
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

## Lot 2 : attributs fixes dans la VM

Sur Python 3.10 et plus, `Frame` garde ses cinq champs sans
dictionnaire d’attributs Python par instance. Elle conserve ses
références faibles. Les versions antérieures de Python gardent la
disposition historique. Les deux dictionnaires UVI (`locals` et
`local_slots`), la portée, la pile du débogueur et les formats de
source et de bytecode ne changent pas. Une intégration Python qui
inspecte une frame lit ses champs ou utilise `dataclasses.fields`,
plutôt que `frame.__dict__`.

La validation suivante compare les deux moteurs réels, sans
substitution de classes dans le banc :

```sh
git show 4ace900:uvi_engine.py > /tmp/uvi-frame-baseline.py
python benchmarks/bench_frames.py --baseline /tmp/uvi-frame-baseline.py --runs 21
```

CPython 3.12.16 sur x86-64, 21 paires ; pic d’allocations Python,
et variation sur la médiane des écarts appariés. Un signe positif
représente une économie de temps.

| Scénario | Pic avant → après, sans débogueur | Économie de temps, sans débogueur | Économie de temps, avec débogueur |
| --- | ---: | ---: | ---: |
| Arithmétique | 2 288 → 2 264 o | −0,8 % | −1,1 % |
| Appels courts | 2 952 → 2 848 o | +0,2 % | +1,1 % |
| Tableau | 155 096 → 155 048 o | +1,3 % | +0,2 % |
| Récursion | 11 480 → 11 024 o | −1,2 % | +8,0 % |

Avec le débogueur, le pic récursif passe de 21 536 à 21 200 octets.
Les autres variations de temps sont proches de zéro. Le gain de mémoire
sans débogueur en récursion est d’environ 4 % sur ce programme : c’est
ce gain qui justifie le changement. Le résultat de vitesse en récursion
avec débogueur est propre à ce banc et n’est pas une promesse générale.
