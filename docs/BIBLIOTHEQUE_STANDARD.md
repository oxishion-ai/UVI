# Bibliothèque standard UVI : texte et tableaux

`std:text` et `std:array` sont écrits en UVI, comme `std:math`. Les
fonctions ci-dessous ne font ni lecture de fichier, ni requête réseau, ni
saisie, ni affichage. Elles sont utilisables à l’identique dans
l’interpréteur et la VM C0.

```uvi
@UVI
MODULE "std:text" -> txt
MODULE "std:array" -> arr

CALL txt::LOWER_TRIM("  Été  ") -> mot
CALL txt::SPLIT("Été,océan,Été", ",") -> mots
CALL arr::REVERSE(mots) -> inverse
CALL arr::COUNT(mots, "Été") -> total
CALL txt::JOIN(inverse, " · ") -> ligne
! mot
! total
! ligne
```

Le script appelant peut garder la syntaxe historique, comme cet exemple.
Les modules utilisent en interne `@SYNTAX INDENT`, sans changer le
dialecte de l’appelant.

| Module | Fonction | Résultat |
| --- | --- | --- |
| `std:text` | `LOWER_TRIM(texte)` | Retire les blancs aux extrémités puis passe en minuscules Unicode. |
| `std:text` | `UPPER_TRIM(texte)` | Retire les blancs aux extrémités puis passe en majuscules Unicode. |
| `std:text` | `SPLIT(texte, séparateur)` | Renvoie un tableau. Un séparateur non vide conserve les champs vides. Un séparateur vide découpe par point de code Unicode, pas par caractère visuel. |
| `std:text` | `JOIN(tableau, séparateur)` | Convertit les éléments en texte et les joint. Un tableau vide donne `""`. |
| `std:array` | `COPY(tableau)` | Copie superficielle, dans le même ordre. |
| `std:array` | `REVERSE(tableau)` | Copie superficielle, dans l’ordre inverse. |
| `std:array` | `FIND(tableau, valeur)` | Premier indice correspondant à `==`, à partir de zéro ; `-1` si absent. |
| `std:array` | `COUNT(tableau, valeur)` | Nombre d’éléments correspondant à `==` ; `0` si aucun. |

`COPY` et `REVERSE` ne modifient pas le tableau d’origine. Elles créent
un nouveau tableau externe sans dupliquer récursivement les éléments
imbriqués. Le texte utilise les règles UVI de conversion et de taille
existantes ; le découpage refuse un résultat trop grand
(`ARRAY_FULL`), et les fonctions qui demandent un tableau signalent
`NOT_A_ARRAY` si elles reçoivent une autre valeur.

## Chargement

Sans registre de paquets, `MODULE "std:…"` charge le code livré en
mémoire. Cela fonctionne avec `InMemoryVFS` sans lire ou installer de
fichier. Avec un registre, notamment dans les IDE de bureau et mobile,
le chemin `.stdlib` reste prioritaire et seul autorisé pour ces modules :
l’installateur ajoute les fichiers absents sans écraser les versions
locales. Les préfixes et la résolution de `pkg:`, `IMPORT` et des
modules ordinaires ne changent pas.

Le compilateur auto-hébergé B6 garde son chargeur VFS strict. Il ne
résout pas le préfixe `std:` de C0. Les [ports texte portables](PORTS_TEXTE.md)
sont des primitives distinctes de ces modules sans effets.
