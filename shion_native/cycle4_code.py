"""Cycle 4 native planning corpus. Gold traces are computed independently."""
from .data import make_prompt, run_pure


def _row(group, text, plan, expected, requires):
    from .plan import lower_plan

    source = lower_plan(plan)
    expected = [str(x) for x in expected]
    vm = run_pure(source)
    if vm.trapped or [str(x) for x in vm.output] != expected:
        raise ValueError(f"{group} has an invalid oracle: {vm.output!r} != {expected!r}; {vm.trapped}: {plan}")
    return dict(task="plan", group=group, prompt=make_prompt("generate", text),
                answer=plan, source=source, output=expected, requires=requires)


def _families(a, b, d, n):
    yield (
        f"Initialise un total à {a}. Sur {n} tours, ajoute {b}, puis affiche à chaque tour la valeur avant l'ajout et la valeur après. Une seule boucle.",
        f"SET total {a}\nREP {n}\nOUT total\nSET total total + {b}\nOUT total\nEND",
        [a+j*b for i in range(n) for j in (i,i+1)], ["ForNode"])
    yield (
        f"Le journal contient {a}, {b}, {d}. Calcule sa longueur réelle, puis parcours-le avec une boucle à ce nombre de tours. Affiche seulement les valeurs supérieures ou égales à {b}, dans l'ordre.",
        f"TAB journal {a}, {b}, {d}\nLEN journal taille\nSET i 0\nREP taille\nGET journal i => mesure\nIF mesure >= {b}\nOUT mesure\nEND\nSET i i + 1\nEND",
        [x for x in (a,b,d) if x>=b], ["ForNode","IfNode","TabNode"])
    yield (
        f"Définis et appelle une fonction : elle ajoute {d} au second paramètre si le premier est divisible par 3, sinon elle enlève {d}. Utilise {a} puis {b} comme paramètres et affiche le résultat.",
        f"DEF regler(q, p)\nIF q % 3 == 0\nSET _retour p + {d}\nELSE\nSET _retour p - {d}\nEND\nEND\nCALL regler({a}, {b}) => sortie\nOUT sortie",
        [b+(d if a%3 == 0 else -d)], ["DefNode","CallNode","IfNode"])
    yield (
        f"Remplis un tableau vide en comptant de {n} jusqu'à 1 dans une boucle tant que : ajoute au tableau {a} moins le compteur. Une fois la boucle finie, affiche son premier élément et sa longueur.",
        f"TAB releves\nSET c {n}\nWHILE c > 0\nPUSH releves {a} - c\nSET c c - 1\nEND\nGET releves 0 => premiere\nLEN releves taille\nOUT premiere\nOUT taille",
        [a-n,n], ["WhileNode","TabNode"])
    yield (
        f"Pour les rangées numérotées 1 et 2, parcours avec une boucle interne les colonnes 1 à 3. Affiche {a} fois la rangée plus {d} fois la colonne, seulement si cette colonne n'est pas la deuxième.",
        f"SET r 0\nREP 2\nSET r r + 1\nSET c 0\nREP 3\nSET c c + 1\nIF c != 2\nOUT r * {a} + c * {d}\nEND\nEND\nEND",
        [r*a+c*d for r in (1,2) for c in (1,3)], ["ForNode","IfNode"])
    yield (
        f"Crée un tableau contenant {a} et {b}. Fais une fonction de correction qui enlève {d} à la valeur reçue. Appelle-la sur le premier élément, ajoute le résultat en fin de tableau et affiche seulement sa nouvelle longueur puis son dernier élément.",
        f"DEF corriger(x)\nSET _retour x - {d}\nEND\nTAB enregistrements {a}, {b}\nGET enregistrements 0 => premier\nCALL corriger(premier) => corrige\nPUSH enregistrements corrige\nLEN enregistrements taille\nGET enregistrements taille - 1 => dernier\nOUT taille\nOUT dernier",
        [3,a-d], ["DefNode","CallNode","TabNode"])
    yield (
        f"Au départ note {a} et réserve {b}. Pendant {n} tours, retire {d} de la réserve si elle le permet ; à défaut ajoute {d} à la note. Affiche après la boucle la note puis la réserve restante.",
        f"SET note {a}\nSET reserve {b}\nREP {n}\nIF reserve >= {d}\nSET reserve reserve - {d}\nELSE\nSET note note + {d}\nEND\nEND\nOUT note\nOUT reserve",
        [a+(n-min(n,b//d))*d,b-min(n,b//d)*d], ["ForNode","IfNode"])
    yield (
        f"Prends {a} comme capital et utilise une boucle tant que pour {n} tours exactement. Retire {b} à chaque tour. À la fin, affiche « excédent » (sans guillemets) si le capital est strictement supérieur à {d} ou « seuil » sinon, puis affiche le nombre restant.",
        f'SET capital {a}\nSET tours {n}\nWHILE tours > 0\nSET capital capital - {b}\nSET tours tours - 1\nEND\nIF capital > {d}\nOUT "excédent"\nELSE\nOUT "seuil"\nEND\nOUT capital',
        ["excédent" if a-n*b>d else "seuil",a-n*b], ["WhileNode","IfNode"])


def training_rows():
    rows = []
    for i in range(128):
        a,b,d,n = 410+i, 4+i*17%51, 2+i*11%21, 2+i%4
        for j,(text,plan,trace,requires) in enumerate(_families(a,b,d,n)):
            pre = ("Je travaille mes blocs UVI. ", "Écris le script complet pour cet exercice. ",
                   "", "Voici la règle à programmer en UVI. ")[(i+j)%4]
            rows.append(_row(f"cycle4-code:train:{i:03d}", pre+text, plan, trace, requires))
    return rows


# Each case was written independently of the generated training families.
_EXTERNAL = (
    ("Depuis le tableau 811, 827, 844, affiche les différences entre éléments voisins dans l'ordre avec une boucle fixe. La différence se calcule en retranchant l'élément précédent au suivant.",
     "TAB valeurs 811, 827, 844\nSET i 0\nREP 2\nGET valeurs i => premier\nGET valeurs i + 1 => second\nOUT second - premier\nSET i i + 1\nEND", [16,17], ["TabNode","ForNode"]),
    ("Une fonction reçoit une limite. Elle part de 1 et ajoute 3 jusqu'à atteindre ou dépasser la limite. Affiche ses résultats pour 9 puis 17.",
     "DEF atteindre(limite)\nSET v 1\nWHILE v < limite\nSET v v + 3\nEND\nSET _retour v\nEND\nCALL atteindre(9) => premier\nCALL atteindre(17) => second\nOUT premier\nOUT second", [10,19], ["DefNode","CallNode","WhileNode"]),
    ("Répartis les valeurs 883, 872 et 974 dans deux tableaux, un pour les valeurs paires, l'autre pour les impaires. Parcours le tableau initial avec une boucle et affiche les effectifs : pairs puis impairs.",
     "TAB donnees 883, 872, 974\nTAB pairs\nTAB impairs\nSET i 0\nREP 3\nGET donnees i => valeur\nIF valeur % 2 == 0\nPUSH pairs valeur\nELSE\nPUSH impairs valeur\nEND\nSET i i + 1\nEND\nLEN pairs p\nLEN impairs q\nOUT p\nOUT q", [2,1], ["TabNode","ForNode","IfNode"]),
    ("Exécute quatre tours. Deux nombres commencent à 2 et 7. À chaque tour remplace le premier par l'ancien deuxième, et le deuxième par leur différence (ancien deuxième moins ancien premier). Affiche seulement la paire finale.",
     "SET a 2\nSET b 7\nREP 4\nSET delta b - a\nSET a b\nSET b delta\nEND\nOUT a\nOUT b", [-7,-5], ["ForNode"]),
    ("Le tableau contient 983, 1002, 994. Lis son dernier élément en calculant l'indice à partir de la longueur et affiche « haut » s'il est supérieur à la somme du premier élément et de 10, sinon « bas ».",
     'TAB serie 983, 1002, 994\nLEN serie taille\nGET serie taille - 1 => fin\nGET serie 0 => debut\nIF fin > debut + 10\nOUT "haut"\nELSE\nOUT "bas"\nEND', ["haut"], ["TabNode","IfNode"]),
    ("Calcule les doubles de 721, 617 et 799 via une fonction appelée dans une boucle sur le tableau. Affiche uniquement les résultats de cette fonction qui dépassent 1400.",
     "DEF doubler(n)\nSET _retour n * 2\nEND\nTAB numerique 721, 617, 799\nSET i 0\nREP 3\nGET numerique i => v\nCALL doubler(v) => double\nIF double > 1400\nOUT double\nEND\nSET i i + 1\nEND", [1442,1598], ["DefNode","CallNode","ForNode","IfNode","TabNode"]),
    ("Traverse une grille 2 par 2. Affiche « coin » quand ligne et colonne (numérotées à partir de 1) sont égales, et 0 sinon. Utilise deux boucles imbriquées.",
     'SET ligne 0\nREP 2\nSET ligne ligne + 1\nSET col 0\nREP 2\nSET col col + 1\nIF ligne == col\nOUT "coin"\nELSE\nOUT 0\nEND\nEND\nEND', ["coin",0,0,"coin"], ["ForNode","IfNode"]),
    ("Archive un compteur qui commence à 8 tant qu'il est supérieur à 1. S'il est strictement supérieur à 5, ajoute-le au tableau ; sinon ne stocke rien. Retire 2 du compteur à chaque tour. Affiche ensuite combien d'éléments sont archivés et le dernier élément.",
     "TAB archive\nSET c 8\nWHILE c > 1\nIF c > 5\nPUSH archive c\nEND\nSET c c - 2\nEND\nLEN archive total\nGET archive total - 1 => fin\nOUT total\nOUT fin", [2,6], ["TabNode","WhileNode","IfNode"]),
    ("Définis une fonction qui reçoit x, renvoie x plus 5 et affiche x avant de renvoyer. Appelle-la avec 1032, puis appelle-la de nouveau sur le résultat. Enfin affiche le second résultat.",
     "DEF ajouter(x)\nOUT x\nSET _retour x + 5\nEND\nCALL ajouter(1032) => a\nCALL ajouter(a) => b\nOUT b", [1032,1037,1042], ["DefNode","CallNode"]),
    ("Construis un tableau vide. Pour deux départs 5 puis 4, utilise une boucle tant que le compteur vaut au moins 3, ajoute chaque compteur courant au tableau puis diminue de 1. Affiche sa longueur et son indice 3.",
     "TAB trace\nSET depart 6\nREP 2\nSET depart depart - 1\nSET c depart\nWHILE c >= 3\nPUSH trace c\nSET c c - 1\nEND\nEND\nLEN trace taille\nGET trace 3 => mesure\nOUT taille\nOUT mesure", [5,4], ["TabNode","ForNode","WhileNode"]),
    ("Lis les trois valeurs 912, 886, 904 depuis un tableau. Avec une boucle, affiche le plus petit relevé en ignorant tout relevé inférieur à 900.",
     "TAB relevements 912, 886, 904\nSET minimum 10000\nSET i 0\nREP 3\nGET relevements i => v\nIF v >= 900\nIF v < minimum\nSET minimum v\nEND\nEND\nSET i i + 1\nEND\nOUT minimum", [904], ["TabNode","ForNode","IfNode"]),
    ("Avec une fonction, pars de 54 et enlève 9 tant que le total vaut au moins 30. Si le reste est divisible par 4, renvoie le mot oui ; sinon renvoie non. Appelle la fonction et affiche le mot.",
     'DEF statut(n)\nWHILE n >= 30\nSET n n - 9\nEND\nIF n % 4 == 0\nSET _retour "oui"\nELSE\nSET _retour "non"\nEND\nEND\nCALL statut(54) => mot\nOUT mot', ["non"], ["DefNode","CallNode","WhileNode","IfNode"]),
)


def external_rows():
    return [_row(f"cycle4-code:external:{index:02d}", *case)
            for index, case in enumerate(_EXTERNAL)]
