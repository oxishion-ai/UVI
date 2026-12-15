# Diagnostics de disposition UVI

Le dialecte indenté s’active toujours avec `@SYNTAX INDENT` en deuxième
ligne, après `@UVI`. Le langage historique n’est pas modifié.

Les erreurs de disposition sont partagées entre le parseur Python
(interpréteur et compilateur VM) et le compilateur auto-hébergé B5.
Exemple : si `~ 1 ->` ligne 3 n’est suivi d’aucun corps indenté :

    exemple.uvi:3:5 [BLOCK_BODY_EXPECTED] : Corps attendu après -> : ajoute quatre espaces avant l’instruction.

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
  physiques, à partir de 1, en caractères Unicode. La fin est exclusive.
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

Les erreurs d’expression et le rendu des erreurs d’exécution restent
hors de ce premier lot de l’axe 3. B5 conserve ses limites de syntaxe,
notamment l’absence de continuation de ligne. Les images historiques
du bootstrap gardent leur format de diagnostic précédent. Le
formateur/migrateur et les éditeurs devront passer le corpus de
compatibilité avant toute proposition d’activer l’indentation par défaut.
