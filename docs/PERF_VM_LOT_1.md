# Premier lot de mesures de la VM

Référence : branche uvi/indent-opt-in, commit 9dfc9a9. Candidat : seul le
défaut de lecture de la clé operands dans la boucle VM passe de la liste
vide au tuple vide constant. Les opérandes déjà présents, le format
bytecode, les budgets et l'ordre des instructions ne changent pas.

Python évalue le défaut de dict.get avant l'appel, même quand la clé
existe. Le tuple évite une liste temporaire par instruction exécutée ;
il n'implique pas de baisse mesurable de la mémoire de pointe.

## Reproduire

    git worktree add --detach /tmp/uvi-base-vm 9dfc9a9
    python benchmarks/bench_vm.py --baseline /tmp/uvi-base-vm --runs 31

Le harnais compile une fois hors chronométrage. Chaque mesure utilise une
VM fraîche. Trois échauffements par variante précèdent 31 paires, en
alternant l'ordre référence/candidat. Le rapport donne les médianes de
durée, la médiane des écarts par paire et le pic d'allocations Python
mesuré séparément avec tracemalloc (ce n'est pas le RSS). Le mode debug
attache un débogueur sans point d'arrêt ; un test unitaire couvre la pause.

## Résultat local indicatif

Sur CPython 3.12.16, x86_64, deux séries. L'économie est la médiane des
écarts par paire. Aucun changement de sortie, d'état final ni de pas
exécutés sur ces scénarios ; aucun changement du pic tracé.

| Scénario | Debug | Pas | Série 1 | Série 2 |
| --- | --- | ---: | ---: | ---: |
| Arithmétique | Non | 112020 | -0,17 % | +3,49 % |
| Arithmétique | Oui | 112020 | +1,37 % | +3,36 % |
| Appels | Non | 63023 | +0,74 % | +3,88 % |
| Appels | Oui | 63023 | +1,05 % | +2,41 % |
| Tableaux | Non | 68026 | +0,26 % | +3,59 % |
| Tableaux | Oui | 68026 | +0,93 % | +2,88 % |

Les timings varient d'une série à l'autre : on retient la suppression
d'une allocation transitoire, pas une promesse de vitesse. La variante
d'inversion en place des listes d'arguments n'est pas retenue : gain
supplémentaire non concluant, pic tracé légèrement supérieur sur le cas
d'appels. Pas de mesure Android ni de modification des frames ou de
l'encodage du bytecode dans ce lot.
