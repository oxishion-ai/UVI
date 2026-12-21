# Contrôle de qualité UVI

Depuis la racine d’un clone, avec Python 3.12 :

    python -m pip install -r requirements-dev.txt
    python scripts/check_uvi.py --benchmark 15

Les tests desktop utilisent le module tkinter sans ouvrir une fenêtre.
Il faut que le module soit présent, mais aucun écran ni Kivy n’est
nécessaire. Cette commande ne compile pas d’APK et ne lance pas Shion.

Le contrôle :

1. Exécute toute la suite pytest avec les échecs attendus stricts.
   Un XPASS (un test attendu en échec qui passe) est donc rouge tant
   que le test, son marquage et l’inventaire n’ont pas été revus.
2. Compare les tests effectivement marqués XFAIL au registre exact
   dans scripts/check_uvi.py. Un nouvel XFAIL, un autre test ignoré
   ou une entrée devenue obsolète font échouer le contrôle.
3. Vérifie le bootstrap avec python -m bootstrap.uvi_bootstrap verify :
   C2 et C3 doivent rester identiques en bytecode canonique.
4. Si --benchmark est donné, exécute les scénarios VM, y compris
   les tampons @admin. Les sorties et traps sont vérifiés ; les temps
   machine sont indicatifs. Pour valider une optimisation, comparer
   deux versions sur la même machine avec le banc apparié, hors CI.

## Diagnostics alignés

Les deux moteurs signalent la division ou le modulo numérique par zéro
avec `DIVISION_BY_ZERO` et le message « Division par zéro. ». Cela couvre
aussi une puissance de zéro avec un exposant négatif. Une erreur de type
ou une expression court-circuitée n’est pas classée comme division par
zéro.

## Limites de ressources communes

| Ressource | Défaut de l’interpréteur et de la VM | Au dépassement |
| --- | ---: | --- |
| Tableau | 1 000 éléments | `ARRAY_FULL` à l’initialisation, lors d’un ajout ou d’un découpage. |
| Chaîne | 10 000 caractères Unicode | Valeur tronquée, y compris dans une expression avant son stockage. |
| Profondeur | 50 appels actifs | `MAX_RECURSION` au 51ᵉ appel, routines comprises ; changer de module ne remet pas le compteur à zéro. |

Desktop, mobile et usage autonome utilisent le même profil. Un hôte
peut transmettre un `UVIResourceLimits` en argument nommé `limits`
aux deux moteurs. La VM conserve ses trois mots-clés `max_…`, qui
priment sur le profil fourni. Pour migrer un hôte qui dépendait des
plafonds autonomes plus larges, utiliser `limits=LEGACY_VM_LIMITS`
(10 000 éléments, 1 000 000 de caractères et 100 appels actifs ; la
tolérance hors seuil d’un appel supplémentaire n’est pas reproduite).
Un tableau littéral surdimensionné est maintenant refusé dans les deux
moteurs, plutôt que silencieusement réduit dans l’interpréteur.

Le bootstrap fixe un budget propre pour ses tableaux d’instructions
et ses sources ; le banc garde son tableau de 4 000 éléments par option
explicite. Ces limites ne sont pas un plafond de RAM totale : le
compteur global de mémoire de l’interpréteur, le budget de pas de la VM,
le garde inter-modules du VFS et le quota de tampons `@admin` restent
indépendants.

L’inventaire d’échecs attendus est vide. Un nouvel XFAIL ou un test
ignoré non recensé ferait toujours échouer le contrôle.

## Périmètre de parité DEF + WHILE (v9.0.0)

La clôture concerne les cas testés en syntaxe indentée : mêmes sorties,
même premier diagnostic ou trap et même état final quand ces éléments
s'appliquent, avec les mêmes budgets d'exécution. Pour les points
d'arrêt, elle couvre les témoins indentés du lot A. Ce n'est pas une
garantie générale d'équivalence de toutes les instructions ni du mode
`@SYNTAX LEGACY`.

Les trois cas sur une seule ligne avec `|` ci-dessous sont officiellement
hors périmètre v9.0.0. Le moteur et ses plafonds ne changent pas.

| Cas legacy | Interpréteur | VM bytecode |
| --- | --- | --- |
| Point d'arrêt conditionnel `i == 5` sur la ligne `DEF` et `%%` | Pause à `i = 5` | Pas de pause |
| `CALL` dans la condition de `%%` | `EXPR_EVAL_FAILED` | `BytecodeError` à la compilation |
| Patron de somme sur une ligne séparée par `|` | `TOO_MANY_CALLS` | `INFINITE_LOOP` |

Ces écarts restent exécutés dans
[`TestLegacyOutsideV900Parity`](../tests/test_def_while_parity.py).
Les tests vérifient explicitement l'observation de chaque moteur, ne
comptent pas comme preuves de parité et n'utilisent ni `xfail` ni `skip`.
Si un comportement legacy change, revoir le témoin et ce tableau
ensemble. Pour obtenir une boucle multi-instructions, utiliser
[la syntaxe indentée](MIGRATION_INDENT.md) et placer la mise à jour de la
condition dans le corps de la boucle, plutôt que chaîner les instructions
de la boucle sur la ligne de la fonction.

## GitHub Actions

Le workflow [Qualité UVI](../.github/workflows/uvi-quality.yml) rejoue
le contrôle sur Linux lors des push et des pull requests des branches
ciblées. Il utilise cinq répétitions pour les mesures indicatives
et ne change pas le workflow de compilation Android.
