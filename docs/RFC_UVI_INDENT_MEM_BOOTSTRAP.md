# RFC UVI : blocs indentés, mémoire et amorçage

État : première étape, dialecte indenté facultatif. Référence historique :
commit 1557eae. Ce changement ne modifie ni le format bytecode ni les quotas,
et ne met pas en œuvre de capacité mémoire ou système supplémentaire.

## Utilisation

Le fichier commence exactement par ces deux lignes, sans indentation :

    @UVI
    @SYNTAX INDENT

Sans la directive sur la deuxième ligne, le parseur historique reste utilisé.
Les interfaces continuent de retirer la signature pour les scripts historiques,
mais transmettent le fichier complet pour le nouveau dialecte afin de préserver
les positions source. Un module choisit sa syntaxe indépendamment de son
appelant. Une directive détectée mais invalide produit une erreur ; elle ne
déclenche pas un repli vers le parseur historique.

| Syntaxe historique | Correspondance indentée |
| --- | --- |
| DEF f(x) -> A \| B | DEF f(x) -> puis A et B sur deux lignes à +4 espaces |
| *r -> A \| B | *r -> puis A et B sur deux lignes à +4 espaces |
| % n -> A ; %% condition -> A | Même en-tête puis A à +4 espaces |
| ~ condition -> A \|\| B | En-tête ~, puis A à +4 espaces ; en-tête \|\| -> aligné sur ~, puis B à +4 espaces |
| A \| B (suite de deux instructions déjà reconnue par le parseur historique) | Une instruction par ligne, au même niveau |

Exemple historique :

    @UVI
    DEF double(n) -> _retour = n * 2
    CALL double(3) -> r
    ~ r == 6 -> ! r | ! "ok" || ! "erreur"

Son équivalent :

    @UVI
    @SYNTAX INDENT
    DEF double(n) ->
        _retour = n * 2
    CALL double(3) -> r
    ~ r == 6 ->
        ! r
        ! "ok"
    || ->
        ! "erreur"

- Un en-tête de bloc finit par une flèche. Un bloc n'est jamais vide.
- Un niveau ajoute exactement quatre espaces. Une tabulation d'indentation
  sur une ligne de code qui commence une instruction est une erreur.
- Les lignes vides ou de commentaire ne changent pas le niveau. LF et CRLF
  sont compatibles. Une parenthèse non refermée continue l'instruction sur
  la ligne suivante, sans créer de bloc.
- Les flèches d'opérande et de destination restent, par exemple dans
  CALL f(2) -> r, TAB.GET t -> 0 -> x et MODULE "m.uvi" -> m.
- Les diagnostics structurels donnent le fichier (quand fourni), la ligne
  et la colonne à partir de 1. Les erreurs d'expressions et d'exécution
  continuent de relever des moteurs existants.
- La syntaxe ne change pas la portée. Une routine se définit avec *nom ->
  et s'appelle avec *nom. Pour une ancienne routine appelée sans astérisque,
  écrire *nom dans un fichier indenté.
- Le corpus de migration compare des paires avant/après, leur AST (hors
  positions) et leur comportement. Il n'y a pas de convertisseur de fichiers
  et aucune migration automatique dans cette étape. Les commandes du REPL
  continuent de passer par le parseur ligne à ligne historique.

## Architecture livrée

uvi_syntax.py reconnaît l'en-tête et émet les événements de structure
INDENT, DEDENT et NEWLINE. UVIParser convertit les blocs vers les nœuds
existants et réutilise le parseur de commandes. Tree-walker et compilateur
bytecode reçoivent ainsi le même AST, sans réécriture du moteur. Le moteur
ne dépend pas de Tkinter ou Kivy. Les points d'entrée bureau et mobile
transmettent l'en-tête quand il active le dialecte ; la préparation du build
mobile copie aussi le nouveau module.

## Étapes non implémentées

1. Étendre l'intégration : ergonomie des éditeurs et du REPL, diagnostics
   d'expression unifiés et tests des interfaces graphiques.
2. Séparer AST d'expressions et IR. Garder la compatibilité avec le bytecode
   JSON existant ; mesurer opcodes entiers, constantes mutualisées, slots
   temporaires contigus et positions source hors de la boucle chaude.
   Comparer compilation, débit et mémoire avant d'activer une optimisation.
3. Prototyper @admin dans la VM : région d'octets bornée par bloc, validation
   des offsets, allocation explicite, libération à toute sortie, quota et
   autorisation de l'hôte par exécution. Aucun pointeur natif, FFI ou privilège
   système. Ne pas étendre le périmètre des commandes existantes.
4. Amorcer un compilateur écrit en UVI dans un sous-ensemble sûr basé sur
   chaînes, tableaux et fonctions. Le compilateur Python C0 produit C1 ;
   C1 compile les mêmes sources en C2, puis C2 produit C3. Vérifier l'égalité
   canonique de C2/C3 et leur comportement sur un corpus indépendant.
   Le bootstrap ne dépend pas de @admin.
