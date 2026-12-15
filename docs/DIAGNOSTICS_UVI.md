# Diagnostics de disposition UVI

Le dialecte indenté s’active dès `@UVI`. L’en-tête ne compte pas dans
les lignes logiques du programme ; le curseur de l’éditeur reste
positionné sur la ligne physique correspondante.

Les erreurs de disposition et les diagnostics d’expression courants
sont partagés entre le parseur Python (interpréteur et compilateur VM)
et le compilateur auto-hébergé B6.
Exemple : si `~ 1 ->` ligne 3 n’est suivi d’aucun corps indenté :

    exemple.uvi:1:5 [BLOCK_BODY_EXPECTED] : Corps attendu après -> : ajoute quatre espaces avant l’instruction.

Le repère vise la flèche, même si des commentaires suivent ou si le
fichier se termine sans saut de ligne. Pour un mauvais retrait, le
diagnostic vise le début de l’instruction ; pour une tabulation
d’indentation, il vise la tabulation elle-même.

## Contrat API

- `UVIParser.parse_program(lignes, source_name="exemple.uvi")` lève
  `UVISyntaxError`, dont `.diagnostic` est un `SourceDiagnostic`.
- `compile_with(c2, source, source_name="exemple.uvi")` lève
  `BootstrapSyntaxError` avec le même objet de diagnostic. Le CLI se
  sert du chemin fourni ; les inclusions VFS signalent le nom de la
  source incluse, pas le fichier appelant.
- Le tree-walker conserve `UVIError.kind == "INDENT_SYNTAX"` pour les
  hôtes existants. `UVIError.diagnostic.code` est le sous-code précis.
- `diagnostic.to_dict()` fournit `code`, `message`, `source_name`,
  `line`, `column`, `end_line` et `end_column`. Les positions sont
  à partir de 1 dans le programme, en caractères Unicode pour les colonnes. La fin est exclusive.
  Les deux champs de fin valent `null` lorsqu’aucun intervalle n’est
  associé. Seul le code est stable ; ne pas analyser le texte traduit.

| Code partagé | Situation |
| --- | --- |
| `INDENT_TAB` | Tabulation dans le retrait d’une ligne de code. |
| `INDENT_WIDTH` | Un nouveau niveau n’ajoute pas exactement quatre espaces. |
| `INDENT_DEPTH` | Limite de 64 niveaux dépassée. |
| `INDENT_DEDENT` | Retrait vers un niveau qui n’est pas ouvert. |
| `INDENT_UNEXPECTED` | Niveau ajouté sans en-tête de bloc. |
| `BLOCK_BODY_EXPECTED` | Aucun corps indenté après la flèche. |
| `BLOCK_HEADER_ARROW` | Flèche finale manquante ou corps écrit sur l’en-tête. |
| `BLOCK_ELSE_ORPHAN` | Branche `\|\|` sans condition au même niveau. |
| `BLOCK_ELSE_HEADER` | En-tête alternatif différent de `\|\| ->`. |
| `BLOCK_INLINE_SEPARATOR` | Plusieurs instructions en ligne séparées par un pipe. |

## Expressions

| Code | Repère |
| --- | --- |
| `EXPR_EXPECTED` | Le jeton qui ne peut pas commencer l’opérande, ou le point d’insertion à la fin de l’expression. |
| `EXPR_UNEXPECTED_TOKEN` | Le jeton inattendu après une expression, par exemple `2` dans `! 1 2`. |
| `EXPR_UNCLOSED_PAREN` | La parenthèse ouvrante restée sans fermeture. |
| `EXPR_UNMATCHED_PAREN` | La parenthèse fermante de trop. |
| `EXPR_UNCLOSED_STRING` | Le guillemet ouvrant. |

La parité couvre les formes communes testées : affectations, affichages,
conditions, arguments de `CALL`, noms de modules et opérandes mémoire
de `@admin`. En mode indenté, ces erreurs sont détectées avant
l’exécution du script. Le parseur Python conserve les positions
physiques des expressions sur plusieurs lignes ; B6 continue de
n’accepter que des expressions sur une ligne. Pour une expression
normalisée dont la colonne exacte ne peut pas être retrouvée,
`EXPR_INVALID` donne un repère sans intervalle. `EXPR_DEPTH` et
`EXPR_CHAIN_UNSUPPORTED` signalent des limites propres à B6 : ce
ne sont pas des restrictions ajoutées au compilateur de référence.

Les autres commandes, l’interpolation, et les erreurs d’exécution
gardent leur traitement antérieur. Les anciennes images du bootstrap
conservent leurs diagnostics. L’indentation demeure facultative : le
formateur/migrateur et les éditeurs devront passer le corpus de
compatibilité avant toute proposition de changer le défaut.
