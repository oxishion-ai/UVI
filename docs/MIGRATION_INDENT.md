# Migrer un script UVI vers l’indentation

Après `@UVI`, le mode indenté est désormais le défaut. Pour exécuter un
script historique tel quel, ajouter `@SYNTAX LEGACY` en deuxième ligne ;
aucun repli automatique n’est effectué. Le migrateur lit le dialecte
historique pour produire une copie indentée, avec `@UVI` seul.
Depuis la racine du dépôt :

    python -m scripts.migrate_uvi programme.uvi --check
    python -m scripts.migrate_uvi programme.uvi -o programme-indente.uvi

Sans `-o` ni `--check`, le résultat est envoyé sur la sortie standard
pour prévisualisation. `--check` vérifie sans écrire. `-o` ne remplace
jamais un fichier existant, même s’il désigne la source. Pour un module
historique sans en-tête, ajouter `--fragment` pour autoriser l’ajout de
`@UVI`. Une source déjà indentée et valide est restituée telle quelle.

## Correspondance

Historique :

```uvi
@UVI
~ resultat > 0 -> ! "positif" | x = 1 || ! "nul ou négatif"
*avancer -> x = x + 1
```

Copie indentée :

```uvi
@UVI
~ resultat > 0 ->
    ! "positif"
    x = 1
|| ->
    ! "nul ou négatif"
*avancer ->
    x = x + 1
```

Le même principe s’applique à `%`, `%%` et `DEF`. Les flèches des
opérandes, par exemple dans `CALL f(2) -> resultat`, restent dans
l’instruction. Les séparateurs placés dans une chaîne ne sont pas
interprétés. Un commentaire de fin de ligne sur un bloc historique est
placé sur l’en-tête du bloc converti. Les lignes indépendantes et les
commentaires sont conservés ; un fichier uniformément CRLF reste en CRLF.

## Ce que le contrôle garantit

L’outil n’exécute pas le script et ne charge pas ses dépendances.
Il reparse la copie en mode indenté, puis compare les arbres des deux
versions, y compris les expressions, les destinations et l’ordre des
instructions. Les numéros de ligne sont la seule métadonnée ignorée.
Si les arbres diffèrent, si la nouvelle syntaxe refuse un cas ou si une
branche alternative imbriquée est ambiguë, l’outil refuse toute conversion
et indique le fichier et la ligne de la source initiale. Un pipe au
niveau principal demande également une migration manuelle : l’ancien
parseur pouvait le traiter comme séparateur ou le laisser dans
l’expression selon la commande.

Le corpus vérifie les exemples historiques du dépôt et compare, sans
interface graphique, des exécutions avant/après via la préparation
de source utilisée par les éditeurs Desktop et Mobile. Cela ne remplace
pas un essai d’interface ni un build APK. La cible est le dialecte
indenté de référence, pas le sous-ensemble B6 ; des commandes migrées
peuvent toujours nécessiter l’interpréteur ou un service de l’hôte.
Relire la copie, surtout les branches et les points d’arrêt, avant
de l’utiliser à la place du script d’origine.
