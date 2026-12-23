# Manuel pratique UVI.7

## Bien démarrer
## Le parcours
- **01 · Afficher et calculer** — variables, expressions et texte
- **02 · Prendre des décisions** — conditions et indentation
- **03 · Répéter** — boucles et accumulateurs
- **04 · Réutiliser** — routines et fonctions
- **05 · Ranger** — tableaux et indices
- **06 · Composer** — bibliothèque standard et modules
- **07 · Interagir** — saisie, VFS et ports texte
- **08 · Aller plus bas niveau** — tampons bornés en VM
**Atelier · Mini-inventaire** · **Corrigés** · **Aide-mémoire**

## Où écrire le code ?
Sur PC, depuis la racine du dépôt UVI, lance `python uvi_core.py` avec Python et Tkinter disponibles. Colle un exemple dans l’éditeur et clique sur **EXÉCUTER**. Pour comparer avec le moteur à bytecode, essaie **VM**. La section `@admin` demande la VM ; les scripts de base s’apprennent d’abord sans elle.
Dans l’IDE de bureau, **Entrée** conserve le retrait et ajoute quatre espaces après un en-tête `DEF`, `~`, `||`, `%`, `%%` ou `MODULE` terminé par `->` hors chaîne/commentaire. **Tab** insère quatre espaces, **Maj+Tab** désindente la ligne courante, **Retour arrière** dans le retrait rejoint le palier précédent. L’autocomplétion reste disponible avec **Ctrl+Espace**.

Sur Android, une fois un APK compatible installé, tu peux suivre le même parcours dans l’éditeur mobile. Si tu saisis le code sur téléphone, vérifie que le clavier ne remplace ni les guillemets droits ni les quatre espaces d’indentation.

## Comment s’entraîner ?
Exécute le code tel quel, prédis le résultat après une modification, puis vérifie. Écris ta propre solution aux exercices avant de regarder les corrigés. Les sorties indiquées dans le manuel sont les valeurs affichées, sans les messages de l’interface.

# 01 · Afficher et calculer
`@UVI` est la première ligne du fichier et active l’indentation significative. L’en-tête ne compte pas comme une ligne logique : la première ligne qui le suit est la ligne 1 du programme.
`=` donne une valeur à un nom. `!` affiche une valeur, une expression ou du texte. Dans une chaîne entre guillemets, `{nom}` insère la valeur de la variable.

```uvi total
@UVI
prix = 250
quantite = 3
total = prix * quantite
! "Total : {total} F CFA"
! (2 + 3) * 4
```

> **Sortie :** « Total : 750 F CFA », puis « 20 ».

## Ce que change une paire de parenthèses
`2 + 3 * 4` donne 14. `(2 + 3) * 4` donne 20. `10 % 3` vaut 1 : c’est le reste de la division. Le même caractère `%` ouvre une boucle quand il apparaît au début d’une instruction.
Le signe `#` introduit un commentaire hors des chaînes. Garde des noms lisibles, comme `prix_unitaire` plutôt que `p` si la variable dure tout le programme.

! **Exercice 1 · À la caisse.** Deux cahiers à 350 F CFA et un stylo à 200 F CFA. Calcule le total à partir de variables, puis affiche exactement « À payer : 900 F CFA ». Change ensuite le nombre de cahiers à 3 : vérifie que seul le résultat change, pas la formule.

# 02 · Prendre des décisions
La ligne `~ condition ->` ouvre un bloc. Décale les instructions du bloc de **quatre espaces**, sans tabulation. `|| ->` ouvre la branche alternative ; aligne-la avec le `~` auquel elle répond. Revenir à la marge ferme le bloc.

```uvi decision
@UVI
score = 12
~ score >= 10 ->
    ! "Mission réussie"
|| ->
    ! "Encore un essai"
! "Fin"
```

> **Sortie :** « Mission réussie », puis « Fin ». Avec `score = 8`, seule la première sortie change.

## Lire la condition
`=` affecte. `==` compare l’égalité. `!=` veut dire « différent ». Pour combiner des comparaisons, utilise `AND`, `OR` et `NOT`. Un bloc imbriqué prend quatre espaces de plus ; la ligne `|| ->` reste alignée avec sa condition.
En mode indenté, mets une instruction par ligne. `->` termine l’en-tête du bloc ; les flèches d’une instruction comme `CALL f(2) -> resultat` restent sur sa ligne.

! **Exercice 2 · Contrôle de stock.** Pour un stock de 2, affiche « Réapprovisionner » si le stock est inférieur à 3, sinon « Stock suffisant ». Teste aussi 3 et 4. La valeur 3 aide à repérer une confusion entre `<` et `<=`.

# 03 · Répéter
`% nombre ->` répète un bloc un nombre fixé de fois. `%% condition ->` répète tant que la condition reste vraie. Dans le deuxième cas, repère la ligne qui permet de sortir.

```uvi boucles
@UVI
numero = 0
somme = 0
% 4 ->
    numero = numero + 1
    somme = somme + numero
! somme

reste = 3
%% reste > 0 ->
    ! reste
    reste = reste - 1
! "Départ"
```

> **Sortie :** 10, puis 3, 2, 1 et « Départ », sur cinq lignes.

## Suivre l’état d’une boucle
Après chaque tour de la première boucle, `numero` vaut 1, 2, 3, puis 4. `somme` vaut successivement 1, 3, 6, 10. C’est un accumulateur : sa nouvelle valeur dépend de l’ancienne.
Si tu oublies de réduire `reste` dans la seconde boucle, la condition ne devient jamais fausse. UVI applique des limites d’exécution, mais ces limites ne remplacent pas une condition d’arrêt.

! **Exercice 3 · Multiples.** Affiche 3, 6, 9, 12 et 15 en utilisant une seule instruction d’affichage dans une boucle `%`. Bonus : écris une version `%%` qui produit les mêmes lignes.

# 04 · Réutiliser
Une routine `*nom` agit dans la mémoire courante. Une fonction `DEF` reçoit des paramètres. Elle peut produire une valeur en affectant `_retour` ; `CALL ... -> resultat` récupère cette valeur. Les affectations ordinaires dans une fonction sont locales.

```uvi fonctions
@UVI
compteur = 0
*avancer ->
    compteur = compteur + 1

DEF double(n) ->
    _retour = n * 2

*avancer
*avancer
CALL double(compteur) -> valeur
! compteur
! valeur
```

> **Sortie :** 2, puis 4. La routine modifie `compteur`. La fonction calcule à partir du nombre reçu.

## Choisir la bonne forme
Utilise une fonction si tu veux l’appeler avec des données différentes, par exemple `double(2)` puis `double(7)`. Utilise une routine pour nommer une action qui agit volontairement sur l’état courant. `_retour` est une variable spéciale, pas une instruction qui interrompt le corps à l’endroit où on l’affecte.

! **Exercice 4 · Grille de prix.** Définis `sous_total(prix, quantite)`. Appelle-la avec (125, 4), puis avec (90, 2). Affiche la somme des deux résultats : 680.

# 05 · Ranger dans un tableau
Un tableau contient plusieurs valeurs. `TAB nom` crée un tableau vide ; `TAB nom = ...` permet de commencer avec des valeurs. Le **premier indice est 0**.

```uvi tableau
@UVI
TAB stock = "riz", "huile"
TAB.PUSH stock -> "sel"
TAB.GET stock -> 0 -> premier
TAB.LEN stock -> taille
TAB.SET stock -> 1 -> "savon"
TAB.GET stock -> 1 -> remplace
! premier
! taille
! remplace
```

> **Sortie :** « riz », 3, puis « savon ». Remplacer une valeur ne change pas la longueur.

## Les flèches de TAB
Lis `TAB.GET stock -> 0 -> premier` ainsi : « dans stock, à l’indice 0, lis la valeur et range-la dans premier ». Pour `TAB.SET`, le dernier terme est la **valeur à écrire**, pas une variable destinée à recevoir le résultat.
Si la longueur est 3, les trois indices utilisés dans ce cours sont 0, 1 et 2. Pour parcourir un tableau, commence l’indice à 0 et incrémente-le après chaque lecture ; la condition `i < taille` évite de lire un élément qui n’existe pas.

! **Exercice 5 · Moyenne.** Crée un tableau contenant 12, 16 et 14. Parcours-le, accumule les valeurs et divise par sa longueur. Résultat attendu : 14 (la division peut l’afficher sous forme décimale).

# 06 · Composer avec des modules
`MODULE "std:text" -> txt` charge un module sous l’alias `txt`. `CALL txt::NOM(...)` choisit une fonction de ce module. Le double deux-points sépare l’alias du nom de la fonction.

```uvi modules
@UVI
MODULE "std:text" -> txt
MODULE "std:array" -> arr

CALL txt::LOWER_TRIM("  Été  ") -> mot
CALL txt::SPLIT("riz,sel,riz", ",") -> panier
CALL arr::COUNT(panier, "riz") -> total
CALL arr::REVERSE(panier) -> inverse
CALL txt::JOIN(inverse, " / ") -> ligne
! mot
! total
! ligne
```

> **Sortie :** « été », 2, puis « riz / sel / riz ».

## Module ou script ?
Un script peut exécuter des actions directement. Un module fournit des fonctions que l’appelant choisit d’invoquer. Pour un module local, indique son fichier accessible via le stockage UVI et marque ses fonctions publiques avec `EXPORT nom`. Les modules standard de l’exemple n’effectuent aucune E/S. `REVERSE` renvoie un nouveau tableau externe et laisse l’original en place.

! **Exercice 6 · Mots dans l’autre sens.** Transforme « bleu,vert,rose » en tableau, inverse-le puis affiche « rose + vert + bleu ». Vérifie ensuite que joindre le tableau initial donne encore « bleu + vert + rose ».

# 07 · Interagir
## Demander une valeur
`? prenom` suspend le script le temps d’obtenir une saisie. Dans l’éditeur, démarre avec **EXÉCUTER**, saisis « Axi » quand le champ s’active, puis valide.

```uvi saisie
@UVI
! "Quel est ton prénom ?"
? prenom
! "Bonjour {prenom} !"
```

> **Sorties du script :** « Quel est ton prénom ? », puis « Bonjour Axi ! ».

## Enregistrer dans le stockage UVI
Utilise un nom neuf pour cet essai. `&save` peut écrire dans le stockage de l’éditeur ; une nouvelle exécution en environnement de test ne prouve pas qu’un fichier a été écrit sur ton téléphone.

```uvi vfs
@UVI
&save "atelier-uvi-note.txt" -> "Première note"
&load "atelier-uvi-note.txt" -> note
! note
```

> **Valeur relue :** « Première note ». L’hôte peut ajouter ses propres messages.

**À distinguer :** `IO.READ` et `IO.WRITE` utilisent des ports texte nommés, configurés par l’hôte. Aucun port n’est actif par défaut dans les IDE. Un port n’est ni un chemin de fichier ni une adresse réseau.

! **Exercice 7 · Journal.** Demande une phrase, sauvegarde-la sous un nom neuf et relis-la. Vérifie que le message relu correspond à la saisie.

# 08 · Aller plus bas niveau
Le bloc `@admin` permet de manipuler des **octets** dans un tampon borné. Il exige la **VM** et l’autorisation explicite de l’hôte pour chaque lancement. Il ne donne aucun accès à la mémoire du téléphone, aux fichiers ou au réseau.

```uvi admin
@UVI
@admin ->
    MEM.ALLOC 4 -> tampon
    MEM.READ_U8 tampon -> 0 -> avant
    MEM.WRITE_U8 tampon -> 0 -> 42
    MEM.READ_U8 tampon -> 0 -> apres
! avant
! apres
```

> **Sortie après autorisation :** 0, puis 42. Si tu refuses, le script ne démarre pas.

## Comprendre les bornes
Quatre octets donnent les positions 0 à 3. Un octet stocke un entier de 0 à 255. Le tampon commence à zéro ; il est libéré à la sortie du bloc, y compris si l’exécution s’interrompt. `avant` et `apres` sont des variables UVI ordinaires ; aucun identifiant de tampon ne peut en sortir.
Le budget par défaut est de 64 Kio alloués au total par exécution. Le bloc ne peut pas contenir un appel utilisateur, un import ou un autre `@admin`.

! **Exercice 8 · Deux octets.** Alloue deux octets. Écris 65 à l’indice 0 et 90 à l’indice 1. Lis les deux valeurs et affiche leur somme hors du bloc. Attendu : 155. Sans l’exécuter, indique pourquoi l’indice 2 serait refusé.

# Atelier · Mini-inventaire
Ton inventaire doit compter combien de fois un article apparaît et afficher une décision sur son stock. Le programme combine deux modules, une fonction de présentation et une condition.
## Cahier des charges
- Articles de départ : « riz,sel,riz,huile ».
- Article à chercher : «  RIZ  ». Normalise-le avec `LOWER_TRIM`.
- Découpe les articles avec `SPLIT`. Compte les occurrences avec `COUNT`.
- Affiche « riz : 2 ».
- Pour 2 articles ou plus, affiche « Stock suffisant ». Sinon, affiche « Réapprovisionner ».

## Plan de travail
**1. Prépare les données.** Imprime le résultat de la normalisation avant de poursuivre : il doit être `riz`.
**2. Ajoute le comptage.** `COUNT` compare la valeur recherchée à chaque élément. Ici, les articles de départ sont déjà en minuscules.
**3. Nomme la décision.** Écris une fonction `etat_stock(nombre)` qui fixe `_retour` à l’un des deux messages.
**4. Vérifie les frontières.** Garde le même panier et remplace la recherche par « sel », puis « thé ».

> **Cas attendus :** riz → 2, Stock suffisant ; sel → 1, Réapprovisionner ; thé → 0, Réapprovisionner.

! **Bonus.** Remplace le nom à chercher par une saisie `?`, ou affiche la liste des articles dans l’ordre inverse. Ensuite, adapte le seuil à 3 et explique le changement observé.

# Corrigés · 1 à 3
## 1 · À la caisse
```uvi ex1
@UVI
prix_cahier = 350
nombre = 2
prix_stylo = 200
total = prix_cahier * nombre + prix_stylo
! "À payer : {total} F CFA"
```

## 2 · Contrôle de stock
```uvi ex2
@UVI
stock = 2
~ stock < 3 ->
    ! "Réapprovisionner"
|| ->
    ! "Stock suffisant"
```

## 3 · Multiples
```uvi ex3
@UVI
multiple = 0
% 5 ->
    multiple = multiple + 3
    ! multiple
```

> Pour le bonus, remplace `% 5 ->` par `%% multiple < 15 ->` et garde le même corps.

# Corrigés · 4 à 6
## 4 · Grille de prix
```uvi ex4
@UVI
DEF sous_total(prix, quantite) ->
    _retour = prix * quantite
CALL sous_total(125, 4) -> a
CALL sous_total(90, 2) -> b
! a + b
```

## 5 · Moyenne
```uvi ex5
@UVI
TAB notes = 12, 16, 14
TAB.LEN notes -> taille
i = 0
somme = 0
%% i < taille ->
    TAB.GET notes -> i -> note
    somme = somme + note
    i = i + 1
! somme / taille
```

## 6 · Mots dans l’autre sens
```uvi ex6
@UVI
MODULE "std:text" -> txt
MODULE "std:array" -> arr
CALL txt::SPLIT("bleu,vert,rose", ",") -> couleurs
CALL arr::REVERSE(couleurs) -> inverse
CALL txt::JOIN(inverse, " + ") -> apres
CALL txt::JOIN(couleurs, " + ") -> avant
! apres
! avant
```

# Corrigés · 7, 8 et atelier
## 7 · Journal
```uvi ex7
@UVI
? phrase
&save "atelier-uvi-journal.txt" -> phrase
&load "atelier-uvi-journal.txt" -> texte
! texte
```

## 8 · Deux octets · VM
```uvi ex8
@UVI
@admin ->
    MEM.ALLOC 2 -> tampon
    MEM.WRITE_U8 tampon -> 0 -> 65
    MEM.WRITE_U8 tampon -> 1 -> 90
    MEM.READ_U8 tampon -> 0 -> a
    MEM.READ_U8 tampon -> 1 -> b
! a + b
```
L’indice 2 est hors du tampon : seules les positions 0 et 1 existent.

## Atelier · Mini-inventaire
```uvi atelier
@UVI
MODULE "std:text" -> txt
MODULE "std:array" -> arr
DEF etat_stock(nombre) ->
    ~ nombre >= 2 ->
        _retour = "Stock suffisant"
    || ->
        _retour = "Réapprovisionner"

CALL txt::LOWER_TRIM("  RIZ  ") -> article
CALL txt::SPLIT("riz,sel,riz,huile", ",") -> stock
CALL arr::COUNT(stock, article) -> nombre
CALL etat_stock(nombre) -> etat
! "{article} : {nombre}"
! etat
```

# Aide-mémoire
## Les signes que tu utiliseras le plus
- `! valeur` affiche · `? nom` attend une saisie · `#` commente.
- `nom = valeur` affecte · `==` et `!=` comparent.
- `~ condition ->` ouvre un test · `|| ->` ouvre son alternative.
- `% n ->` répète N fois · `%% condition ->` répète tant que c’est vrai.
`DEF f(x) ->` définit · `CALL f(2) -> r` appelle · `_retour` fournit le résultat.

## Quand un script ne fonctionne pas
Regarde d’abord le fichier, la ligne et la colonne signalés. Si un bloc « attend un corps », vérifie les quatre espaces de la ligne qui suit la flèche. Pour un `|| ->` orphelin, remonte jusqu’au `~` du même niveau. Si `DIVISION_BY_ZERO` apparaît, affiche le dénominateur juste avant le calcul ou protège-le avec une condition.

## Passer du mode historique au mode indenté
Historique : `~ ok -> ! "oui" || ! "non"`. Dans la version indentée, garde seulement `@UVI` comme en-tête, mets chaque branche sur ses propres lignes et aligne `|| ->` avec `~ ok ->`. Pour garder volontairement le dialecte historique, écris `@SYNTAX LEGACY` sous `@UVI`. Pour vérifier une conversion, lance `python -m scripts.migrate_uvi programme.uvi --check` ; utilise `-o copie.uvi` pour écrire une copie.
Depuis la racine du dépôt, ces commandes vérifient puis créent une **copie**, sans écraser l’original :

```sh
python -m scripts.migrate_uvi programme.uvi --check
python -m scripts.migrate_uvi programme.uvi -o copie.uvi
```

## Pour aller plus loin
Dans le dépôt : `docs/CLOTURE_UVI7.md`, `docs/DIAGNOSTICS_UVI.md` et `bootstrap/README.md`. Le bootstrap B6 couvre un sous-ensemble du langage ; il ne remplace pas l’éditeur de référence et ne prend pas en charge les ports texte de C0. Vérification du bootstrap : `python -m bootstrap.uvi_bootstrap verify`.
