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

## Les trois écarts à résorber

| Écart | Tree-walker | VM autonome | Sortie du registre |
| --- | --- | --- | --- |
| Taille maximale d’un tableau | 1 000 | 10 000 | Même limite dans le profil commun pour chaque point d’entrée. |
| Longueur maximale d’une chaîne | 10 000 | 1 000 000 | Même limite et même comportement au dépassement. |
| Profondeur maximale d’appel | 50 | 100 | Même limites et résultat sur la récursion bornée et au dépassement. |

Ces écarts documentent les profils **par défaut**. Certains appels
de l’IDE harmonisent déjà les plafonds. Ne pas supprimer un XFAIL
pour obtenir un signal vert : corriger l’écart, puis rendre son test
normal et retirer son entrée du registre dans le même commit.

## GitHub Actions

Le workflow [Qualité UVI](../.github/workflows/uvi-quality.yml) rejoue
le contrôle sur Linux lors des push et des pull requests des branches
ciblées. Il utilise cinq répétitions pour les mesures indicatives
et ne change pas le workflow de compilation Android.
