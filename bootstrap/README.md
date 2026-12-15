# UVI-B6 : compilateur UVI écrit en UVI

Le [source du compilateur](compiler.uvi) analyse le texte, reconnaît les
blocs, émet les instructions et résout les cibles de sauts. Il s’exécute
dans la VM existante, sans import, accès fichier dans le programme, GUI
ou mode @admin. Le pilote Python fournit le texte, vérifie les tableaux
émis et les sérialise ; il ne parse pas les programmes cibles et ne
résout pas leurs sauts.

## Amorçage reproductible

Depuis la racine du dépôt :

    python -m bootstrap.uvi_bootstrap verify --out /tmp/uvi-c2.json
    python -m bootstrap.uvi_bootstrap compile bootstrap/example.uvi \
        --compiler /tmp/uvi-c2.json --out /tmp/example.uvi.json

C0 (compilateur Python) produit C1 depuis compiler.uvi. C1 compile ce
même source et produit C2 ; C2 le recompile pour produire C3. Le contrôle
compare **les octets JSON canoniques de C2 et C3**. Les deux images sont
du bytecode UVI 1.0, pas du code machine. L’option --compiler permet
d’utiliser C2 directement, sans appeler le lexer ou le compilateur C0.
Sans cette option, la commande compile amorce d’abord C1 avec C0.

Pour exécuter le [programme d’exemple](example.uvi) compilé, utiliser
l’API du projet :

    python -c "import json; from uvi_engine import UVIVirtualMachine as VM; print(*VM().run(json.load(open('/tmp/example.uvi.json', encoding='utf-8'))).output, sep='\n')"

Résultat attendu : « Somme correcte », puis « 15 ».

## Le sous-ensemble B6

- Deux lignes d’en-tête exactes : @UVI et @SYNTAX INDENT. Blocs de quatre
  espaces et flèche terminale. LF/CRLF, commentaires # et lignes vides.
  Les opérateurs symboliques n’imposent pas d’espaces. Les mots-clés
  gardent leur séparation lexicale. Pas de tabulations ni de
  continuation de ligne. Pour la saisie, écrire « ? nom ».
- Affectations et affichage, conditions ~ avec branche ||, boucles %%
  avec le plafond usuel, routines *nom sans argument et @STOP.
- B2 accepte les expressions composées dans les affectations,
  l’affichage, les conditions, les boucles `%%` et les arguments de
  `CALL`. Atomes : noms ASCII, entiers décimaux non négatifs (au plus
  neuf chiffres), True/False et chaînes entre guillemets doubles
  (échappements de guillemet, barre oblique inverse, n, r et t). Pas
  d’interpolation. Les commandes TAB et STR gardent leurs opérandes
  atomiques dans ce sous-ensemble.
- TAB, TAB.PUSH, TAB.POP (avec destination), TAB.GET, TAB.SET et TAB.LEN ;
  STR.LEN, STR.NUM, STR.SPLIT, STR.CONTAINS, STR.SLICE et STR.REPLACE.
  Les commandes prennent des atomes comme opérandes.
- Les définitions de fonction restent au niveau principal et les
  appels sont autorisés dans les blocs. Les paramètres dupliqués, la
  virgule finale, les définitions imbriquées et les expressions avec
  appels imbriqués ne sont pas pris en charge.
- Les boucles comptées %, l’IA, le dessin et les accès disque restent
  dans le compilateur UVI ordinaire. B6 conserve le chargement VFS de
  B3 et les tampons bornés `@admin` de B4. Les images B0 à B5 restent
  utilisables pour leurs sous-ensembles respectifs avec `--compiler`.
- B6 émet les [diagnostics structurés de disposition et d’expression](../docs/DIAGNOSTICS_UVI.md)
  dans les cas communs avec le parseur de référence.

### Priorité des expressions

Du plus fort au plus faible : groupes `(…)`, puissance `**`, signe
unaire `-`, `* / %`, `+ -`, comparaisons `== != < <= > >=`, `NOT`,
`AND`, `OR`. La puissance s’associe à droite ; les autres opérateurs
binaires s’associent à gauche. Ainsi `2**3**2` vaut 512,
`-2**2` vaut -4 et `2**-2` vaut 0,25. `AND` et `OR` produisent un
booléen et n’évaluent pas le côté droit quand le résultat est déjà connu.
Les comparaisons chaînées (`a < b < c`) demandent encore une écriture
avec `AND` dans B3. Le parseur borne les descentes récursives à 24 et
signale la ligne en cas de dépassement.

### Fonctions

```uvi
@UVI
@SYNTAX INDENT
DEF difference(a, b) ->
    _retour = a - b

CALL difference((2+1)*3, 2**1) -> resultat
autre = CALL difference(8, 3)
CALL difference(7, 4)
! resultat
! autre
```

Le dernier appel ne conserve pas sa valeur de retour. Un appel de
fonction crée une portée locale : les écritures sont locales, les
lectures peuvent remonter aux globales, mais jamais aux variables
locales de l’appelant. La VM évalue les arguments dans la portée de
l’appelant, puis vérifie la présence de la fonction et son arité avant
d’entrer dans son corps. La déclaration doit déjà avoir été exécutée.
La limite de récursion de la VM s’applique sans changement. `_retour`
vaut `""` par défaut et n’interrompt pas la fonction quand on l’affecte.

La parité visée ici est avec le bytecode produit par le compilateur
Python (C0). L’ancien interpréteur vérifie l’arité avant d’évaluer
les arguments, alors que la VM les évalue d’abord : ce lot ne change
pas cet ordre. Il ne rend pas les images JSON tierces dignes de confiance ;
la validation du pilote vérifie leur format et sa liste d’opcodes.

### Modules et inclusions VFS

```uvi
@UVI
@SYNTAX INDENT
IMPORT "init.uvi"
MODULE "calcul.uvi" -> c
CALL c::ajouter(2) -> resultat
! resultat + c::coefficient
```

- `MODULE expression [-> alias]` charge à l’exécution une source VFS
  dans une VM isolée. Sans alias, le nom sans extension sert d’alias
  s’il est valide. Dans le module, `EXPORT nom` expose un nom déjà
  défini ; côté appelant, `alias::nom` lit une variable exportée et
  `CALL alias::fonction(...)` appelle une fonction exportée. Comme
  dans la VM existante, les alias sont partagés entre modules ;
  les variables et fonctions non exportées ne le sont pas.
- `IMPORT "fichier.uvi"` inclut au point d’appel les instructions
  compilées dans le même espace de noms. B3 le fait **à la compilation**,
  uniquement avec un littéral au niveau principal. Les doublons et
  cycles sont refusés ; pas d’import dynamique ou conditionnel. Les
  sources incluses utilisent leurs propres numéros de ligne. Les
  modules et les fichiers inclus ont les mêmes en-têtes B3.
- Noms VFS plats (1 à 128 caractères ASCII, lettres, chiffres et
  `_.-`, commençant par une lettre, un chiffre ou `_`). Aucun chemin
  absolu ou relatif, préfixe `std:`/`pkg:` ou repli vers le disque.
  La session borne les compilations à 32 sources virtuelles et 256 Kio ;
  chaque source a la limite normale de 64 Kio. Les chargements en
  cascade et les appels inter-modules ont une profondeur bornée.
  Les modules n’héritent d’aucune autorisation @admin.

L’hôte fournit les textes, pas des chemins. Le manifeste CLI est un
objet JSON dont chaque valeur est le texte UVI complet (par exemple
`{"init.uvi":"@UVI\n@SYNTAX INDENT\nx = 2\n"}`). Pour cet exemple,
le manifeste doit aussi fournir `calcul.uvi`, qui définit et exporte
`ajouter` et `coefficient` :

    python -m bootstrap.uvi_bootstrap compile main.uvi --compiler /tmp/uvi-c2.json \
        --vfs sources.json --out /tmp/main.json
    python -m bootstrap.uvi_bootstrap run /tmp/main.json --compiler /tmp/uvi-c2.json \
        --vfs sources.json

L’API équivalente est `compile_with(c2, source, vfs=vfs)` puis
`run_with(c2, bytecode, vfs=vfs)`. Elle utilise uniquement
`vfs.read_file(nom)` pour les sources virtuelles. Une VM sans résolveur
ne peut pas exécuter `VFS_MODULE_LOAD`.

### Tampons bornés `@admin`

Le [programme d’exemple](admin_example.uvi) alloue un tampon, écrit un
octet, puis affiche la valeur lue. Comme dans [@admin V1](../docs/ADMIN_MEMORY_V1.md),
les tampons sont nommés, bornés et libérés à la sortie du bloc. B4
compile `MEM.ALLOC`, `MEM.READ_U8` et `MEM.WRITE_U8` avec les
expressions de son sous-ensemble. Les conditions et boucles `%%` sont
permises ; pas d’appels, d’imports, de saisie, ni de bloc `@admin` dans
une fonction, une routine ou un autre bloc `@admin`.

Pour tester avec l’image issue de `verify` :

    python -m bootstrap.uvi_bootstrap compile bootstrap/admin_example.uvi \
        --compiler /tmp/uvi-c2.json --out /tmp/admin-demo.json
    python -m bootstrap.uvi_bootstrap run /tmp/admin-demo.json \
        --compiler /tmp/uvi-c2.json --allow-admin-memory

Sortie attendue : `42`. Sans `--allow-admin-memory`, le second appel
est refusé avant toute instruction. L’API accepte
`run_with(c2, program, admin_memory_authorized=True)` uniquement sur
décision explicite de l’hôte. L’extension `requires_admin_memory`
décrit le bytecode et n’accorde aucun droit. Ni une image de
compilateur, ni une source chargée par `MODULE` ou incluse par
`IMPORT` ne peut apporter un bloc `@admin` dans B4. Le compilateur
n’exécute pas les primitives qu’il émet.

Le pilote peut refuser un source au-delà de 64 Kio, au-delà de 20 000
instructions émises ou après dépassement du budget de pas. La VM de
bootstrap n’a aucun accès hôte privilégié.

Les tests vérifient le point fixe, un corpus indépendant comparé à C0,
les diagnostics, la limite de boucle et l’usage de C2 sans le frontend
Python. Le point fixe seul n’est pas une preuve de correction globale.
