# UVI-B0 : premier compilateur UVI écrit en UVI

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

## Le sous-ensemble B0

- Deux lignes d’en-tête exactes : @UVI et @SYNTAX INDENT. Blocs de quatre
  espaces et flèche terminale. LF/CRLF, commentaires # et lignes vides.
  Les lexèmes sont séparés par des espaces ; pas de tabulations ni de
  continuation de ligne. Pour la saisie, écrire « ? nom ».
- Affectations et affichage, conditions ~ avec branche ||, boucles %%
  avec le plafond usuel, routines *nom sans argument et @STOP.
- Une expression est un atome ou « atome opérateur atome ». Atomes :
  noms ASCII, entiers décimaux non négatifs (au plus neuf chiffres),
  True/False et chaînes entre guillemets doubles (échappements de
  guillemet, barre oblique inverse, n, r et t). Pas d’interpolation.
  Opérateurs : +, -, *, /, %, **, ==, !=, <, <=, >, >=.
- TAB, TAB.PUSH, TAB.POP (avec destination), TAB.GET, TAB.SET et TAB.LEN ;
  STR.LEN, STR.NUM, STR.SPLIT, STR.CONTAINS, STR.SLICE et STR.REPLACE.
  Les commandes prennent des atomes comme opérandes.
- DEF/CALL, les boucles comptées %, l’IA, les modules, le dessin, les
  accès disque et @admin ne font pas partie de B0. Ils restent
  disponibles dans le compilateur UVI ordinaire. Le bootstrap ne change
  ni celui-ci, ni le format de la VM, ni les IDE.

Le pilote peut refuser un source au-delà de 64 Kio, au-delà de 20 000
instructions émises ou après dépassement du budget de pas. La VM de
bootstrap n’a aucun accès hôte privilégié.

Les tests vérifient le point fixe, un corpus indépendant comparé à C0,
les diagnostics, la limite de boucle et l’usage de C2 sans le frontend
Python. Le point fixe seul n’est pas une preuve de correction globale.
