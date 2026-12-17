# Passerelle expérimentale de génération Shion

La passerelle est un outil d'évaluation **non branché sur l'éditeur et désactivé
en pratique** : aucun changement de runtime Shion, de réglage, de poids ou
d'APK. La base du pilote est un modèle code 7B local, sans adaptateur.

Le modèle écrit une notation restreinte inspirée de Python. La passerelle lit
un AST avec `ast.parse` et ramène un petit ensemble de constructions vers UVI.
Elle n'exécute pas de Python : la sortie est relue par le parseur UVI et doit
appartenir au sous-ensemble sans capacités. Cette étape ne valide pas
l'intention du programme et n'applique aucune modification de l'éditeur.

`shion_gpu.python_bridge.translate(source, reserved_names=())` rend une
proposition UVI ou lève `Unsupported`. Fournir les noms existants du document
pour réserver leur espace, notamment vis-à-vis des compteurs et temporaires.
Indices de boucle locaux et en lecture seule ; pas d'usage après le bloc.
Un seul argument par appel à `print` ; deux affichages attendus doivent être
écrits séparément. Imports, attributs, appels inconnus, construction dynamique
et accès au système ne font pas partie de cette notation. Ce n'est pas un
traducteur Python général : la VM UVI reste la référence d'exécution.

## Résultat expérimental sur un lot indépendant

Sur 16 consignes scellées avant génération (4 par famille), le modèle de base
direct obtient 8 scripts entièrement fidèles sur 16 et 24 traces correctes sur
56. Avec la passerelle, les résultats sont 16/16 et 56/56. Le gain de ce lot
vient des boucles simples et imbriquées ; fonctions et tableaux sont à 4/4
dans les deux bras. Aucun cas de ce lot n'a dû être réparé ou repris en direct.
Ce test de code à quatre familles ne mesure ni conversation ni usage Android,
et ne justifie pas une activation par défaut. Les consignes, entrées et
corrigés du lot indépendant ne sont pas publiés.
