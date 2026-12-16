"""Cycle 3: compositional UVI generation from authored tasks and independent traces."""
from .cycle2_code import _row

_CONTEXT = ("atelier", "jardin", "magasin", "musée", "stade", "poste de mesure", "centre de tri")


def _families(a, b, q, d):
    yield (
        f"Transforme la liste {a}, {b}, {q} avec une fonction : elle double les valeurs paires et ajoute {d} aux impaires. Parcours le tableau avec une boucle, et affiche les résultats dans l'ordre.",
        f"DEF regler(v) ->\n    ~ v % 2 == 0 ->\n        _retour = v * 2\n    || ->\n        _retour = v + {d}\nTAB archive = {a}, {b}, {q}\ni = 0\n% 3 ->\n    TAB.GET archive -> i -> brut\n    CALL regler(brut) -> regle\n    ! regle\n    i = i + 1",
        [v*2 if v%2 == 0 else v+d for v in (a,b,q)], ["DefNode","CallNode","IfNode","ForNode","TabNode"])
    yield (
        f"Le journal contient {a}, {b}, {q}. Dans une boucle fixe, compare chaque élément à {d}. Compte à part ceux qui dépassent ce seuil et calcule leur somme ; affiche d'abord le nombre trouvé, puis la somme.",
        f"TAB journal = {a}, {b}, {q}\ni = 0\nretenus = 0\nsomme = 0\n% 3 ->\n    TAB.GET journal -> i -> v\n    ~ v > {d} ->\n        retenus = retenus + 1\n        somme = somme + v\n    i = i + 1\n! retenus\n! somme",
        [sum(v>d for v in (a,b,q)),sum(v for v in (a,b,q) if v>d)], ["TabNode","ForNode","IfNode"])
    yield (
        f"Stock initial : {a}. Fais trois passages. Si le stock courant est pair, enlève {d}, sinon ajoute {q}. N'affiche que la valeur finale ; utilise une boucle et les deux branches d'un test.",
        f"valeur = {a}\n% 3 ->\n    ~ valeur % 2 == 0 ->\n        valeur = valeur - {d}\n    || ->\n        valeur = valeur + {q}\n! valeur",
        [_state(a,q,d)], ["ForNode","IfNode"])
    yield (
        f"Il y a {a}, puis {b} unités. Une fonction renvoie son argument multiplié par {q}. Mets les deux quantités dans un tableau, transforme uniquement la seconde au moyen de la fonction et affiche la somme du tableau ainsi modifié.",
        f"DEF multiple(prix) ->\n    _retour = prix * {q}\nTAB ticket = {a}, {b}\nTAB.GET ticket -> 1 -> deux\nCALL multiple(deux) -> ajuste\nTAB.SET ticket -> 1 -> ajuste\nTAB.GET ticket -> 0 -> un\nTAB.GET ticket -> 1 -> deux\n! un + deux",
        [a+b*q], ["DefNode","CallNode","TabNode"])
    yield (
        f"Produis deux groupes de lignes. Pour chacun des groupes 1 et 2, utilise une boucle tant que le compteur dépasse {q}, compteur qui démarre à {q+2} et diminue de 1. À chaque tour, affiche {a} fois le numéro de groupe plus le compteur.",
        f"groupe = 0\n% 2 ->\n    groupe = groupe + 1\n    c = {q+2}\n    %% c > {q} ->\n        ! groupe * {a} + c\n        c = c - 1",
        [g*a+c for g in (1,2) for c in (q+2,q+1)], ["ForNode","WhileNode"])
    yield (
        f"À partir du tableau {a}, {b}, {q}, prélève les deux derniers éléments avec TAB.POP. Si le premier élément retiré est le plus grand, ajoute leur différence au tableau, sinon ajoute la différence inverse. Affiche l'élément conservé puis l'élément ajouté.",
        f"TAB pile = {a}, {b}, {q}\nTAB.POP pile -> premier\nTAB.POP pile -> second\n~ premier > second ->\n    TAB.PUSH pile -> premier - second\n|| ->\n    TAB.PUSH pile -> second - premier\nTAB.GET pile -> 0 -> fond\nTAB.GET pile -> 1 -> haut\n! fond\n! haut",
        [a,abs(q-b)], ["TabNode","IfNode"])
    yield (
        f"La référence brute est \"Zone{a}\". Mets-la en minuscules avec une primitive STR, récupère sa longueur, puis fais une boucle de {q} tours : affiche la référence aux tours impairs et sa longueur aux tours pairs.",
        f'origine = "Zone{a}"\nSTR.LOWER origine -> propre\nSTR.LEN propre -> taille\npassage = 0\n% {q} ->\n    passage = passage + 1\n    ~ passage % 2 == 1 ->\n        ! propre\n    || ->\n        ! taille',
        [f"zone{a}" if i%2 else len(f"zone{a}") for i in range(1,q+1)], ["StrNode","ForNode","IfNode"])
    yield (
        f"Deux valeurs de départ sont {a} et {b}. Définis une fonction qui part de son premier paramètre et lui ajoute {d} autant de fois que l'indique son deuxième paramètre. Appelle-la successivement avec {q} et {q+1} répétitions pour les deux valeurs et affiche seulement la différence des résultats (premier moins second).",
        f"DEF etendre(base, nombre) ->\n    % nombre ->\n        base = base + {d}\n    _retour = base\nCALL etendre({a}, {q}) -> debut\nCALL etendre({b}, {q+1}) -> fin\n! debut - fin",
        [a+q*d-b-(q+1)*d], ["DefNode","ForNode","CallNode"])


def _state(a,q,d):
    for _ in range(3):
        a = a-d if a%2 == 0 else a+q
    return a


def training_rows():
    rows = []
    for i in range(128):
        a, b, q, d = 31+i, 7+(i*19)%89, 2+i%4, 3+(i*13)%31
        for j,(prompt,body,target,requires) in enumerate(_families(a,b,q,d)):
            ctxt = _CONTEXT[(i+j)%len(_CONTEXT)]
            prefix, suffix = (
                ("Écris le script UVI pour cette consigne. ", ""),
                ("", " Donne le programme complet en UVI."),
                (f"Je prépare un exercice UVI pour un {ctxt}. ", ""),
                ("En UVI, comment écrire ce traitement ? ", " Pas besoin d'explications."),
            )[(i+j)%4]
            rows.append(_row(f"cycle3-code:train:{i:03d}", prefix+prompt+suffix,
                             body,target,requires))
    return rows


# Frozen for this cycle: individually authored, unlike the parameterized families.
_EXTERNAL = (
    ("Parcours à l'envers le tableau 304, 309, 306, 302. Affiche la position d'origine puis la valeur de chaque multiple de 3 rencontré, en commençant les positions à zéro.",
     "TAB valeurs = 304, 309, 306, 302\ni = 3\n%% i >= 0 ->\n    TAB.GET valeurs -> i -> v\n    ~ v % 3 == 0 ->\n        ! i\n        ! v\n    i = i - 1", [2,306,1,309], ["TabNode","WhileNode","IfNode"]),
    ("Écris une fonction UVI seuil(x, y) qui renvoie x si x dépasse y, et y + 1 sinon. Avec un tableau 229, 232, 241, réduis ces valeurs de gauche à droite avec cette fonction en partant de 233. Affiche seulement le résultat.",
     "DEF seuil(x, y) ->\n    ~ x > y ->\n        _retour = x\n    || ->\n        _retour = y + 1\nTAB exercices = 229, 232, 241\nniveau = 233\ni = 0\n% 3 ->\n    TAB.GET exercices -> i -> v\n    CALL seuil(niveau, v) -> niveau\n    i = i + 1\n! niveau", [242], ["DefNode","CallNode","ForNode","IfNode","TabNode"]),
    ("Fabrique un tableau vide. Pour chaque entier de 1 à 4, ajoute dans ce tableau le triple de l'entier s'il est impair, et son double sinon. Retire ensuite les quatre valeurs une par une en affichant chacune.",
     "TAB.CREATE pile\nc = 0\n% 4 ->\n    c = c + 1\n    ~ c % 2 == 1 ->\n        TAB.PUSH pile -> c * 3\n    || ->\n        TAB.PUSH pile -> c * 2\n% 4 ->\n    TAB.POP pile -> v\n    ! v", [8,9,4,3], ["TabNode","ForNode","IfNode"]),
    ("Écris en UVI un échange des deux premières valeurs d'un tableau 311, 323, 345 sans changer la troisième. Affiche ensuite les trois valeurs dans leur nouvel ordre avec une boucle.",
     "TAB bacs = 311, 323, 345\nTAB.GET bacs -> 0 -> premier\nTAB.GET bacs -> 1 -> second\nTAB.SET bacs -> 0 -> second\nTAB.SET bacs -> 1 -> premier\ni = 0\n% 3 ->\n    TAB.GET bacs -> i -> v\n    ! v\n    i = i + 1", [323,311,345], ["TabNode","ForNode"]),
    ("Écris une fonction qui part d'un nombre positif et le réduit de 7 tant qu'il dépasse 10. Appelle-la avec 39 puis 8. Affiche les deux restes, dans cet ordre.",
     "DEF limiter(n) ->\n    %% n > 10 ->\n        n = n - 7\n    _retour = n\nCALL limiter(39) -> reste\n! reste\nCALL limiter(8) -> reste\n! reste", [4,8], ["DefNode","WhileNode","CallNode"]),
    ("Commence avec deux valeurs, 2 et 5. Effectue quatre itérations, en remplaçant à chaque tour la paire par l'ancienne deuxième valeur et la somme des deux anciennes valeurs. Affiche seulement la paire finale sur deux lignes.",
     "x = 2\ny = 5\n% 4 ->\n    somme = x + y\n    x = y\n    y = somme\n! x\n! y", [19,31], ["ForNode"]),
    ("Les textes sont \"lin\", \"Orage\" et \"nuit\". En parcourant un tableau avec une boucle, transforme chaque texte en majuscules et affiche uniquement les textes dont la longueur initiale dépasse trois caractères.",
     'TAB mots = "lin", "Orage", "nuit"\ni = 0\n% 3 ->\n    TAB.GET mots -> i -> mot\n    STR.LEN mot -> taille\n    ~ taille > 3 ->\n        STR.UPPER mot -> grand\n        ! grand\n    i = i + 1', ["ORAGE","NUIT"], ["StrNode","TabNode","ForNode","IfNode"]),
    ("Pour chacune des deux rangées 1 et 2, parcours les colonnes 1 à 3. Affiche la somme rangée + colonne uniquement si elle est impaire. Emploie deux boucles imbriquées.",
     "r = 0\n% 2 ->\n    r = r + 1\n    c = 0\n    % 3 ->\n        c = c + 1\n        total = r + c\n        ~ total % 2 == 1 ->\n            ! total", [3,3,5], ["ForNode","IfNode"]),
    ("Écris une fonction UVI qui renvoie 100 quand son argument est négatif, sinon l'argument plus 100. Appelle-la sur -8 puis 17. Affiche la moyenne de ces deux résultats.",
     "DEF jauge(v) ->\n    ~ v < 0 ->\n        _retour = 100\n    || ->\n        _retour = v + 100\nCALL jauge(-8) -> a\nCALL jauge(17) -> b\n! (a + b) / 2", [108.5], ["DefNode","CallNode","IfNode"]),
    ("Dans un tableau 381, 352, 372, prends successivement les éléments depuis la fin jusqu'à vider le tableau. Calcule et affiche la différence premier retiré moins deuxième retiré plus troisième retiré, en utilisant une boucle et un test.",
     "TAB donnees = 381, 352, 372\nsomme = 0\ntour = 0\n% 3 ->\n    TAB.POP donnees -> v\n    ~ tour % 2 == 0 ->\n        somme = somme + v\n    || ->\n        somme = somme - v\n    tour = tour + 1\n! somme", [401], ["TabNode","ForNode","IfNode"]),
    ("Le niveau commence à 6. Tant qu'il reste positif, affiche le niveau s'il dépasse 3, sinon affiche 700. Après chaque tour, enlève 2. À la fin affiche le niveau, quel qu'il soit.",
     "niveau = 6\n%% niveau > 0 ->\n    ~ niveau > 3 ->\n        ! niveau\n    || ->\n        ! 700\n    niveau = niveau - 2\n! niveau", [6,4,700,0], ["WhileNode","IfNode"]),
)


def external_rows():
    return [_row(f"cycle3-code:external:{i:02d}", *case)
            for i, case in enumerate(_EXTERNAL)]
