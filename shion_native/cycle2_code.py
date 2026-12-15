"""First-party compositional French generation corpus for the second Shion cycle."""
from __future__ import annotations

from .data import make_prompt, run_pure

_CONTEXT = (
    "une médiathèque", "un jardin collectif", "une cantine", "un atelier vélo",
    "un club de sciences", "un petit musée", "un marché", "une association",
    "une coopérative", "une équipe sportive", "une ludothèque", "une pépinière",
    "un groupe de randonnée", "un atelier de couture", "une épicerie",
)


def _row(group, request, body, expected, requires):
    answer = "@UVI\n" + body.strip("\n")
    result = run_pure(answer)  # Only shipped, authored gold; never model output.
    expected = [str(x) for x in expected]
    if result.trapped is not None or [str(x) for x in result.output] != expected:
        raise ValueError(f"{group} : attendu {expected!r}, obtenu {result.output!r} ({result.trapped}); {answer}")
    return dict(task="generate", group=group, prompt=make_prompt("generate", request),
                answer=answer, output=expected, requires=requires)


def _scenarios(a, b, n, k):
    yield (
        f"Deux valeurs mesurées valent {a} puis {b}. Avec un tableau et une condition, affiche la plus grande puis l'écart (sans signe).",
        f"TAB mesures = {a}, {b}\nTAB.GET mesures -> 0 -> avant\nTAB.GET mesures -> 1 -> apres\n~ avant >= apres ->\n    ! avant\n    ! avant - apres\n|| ->\n    ! apres\n    ! apres - avant",
        [max(a,b), abs(a-b)], ["TabNode", "IfNode"])
    yield (
        f"Sur {n} passages, pars de {a} et augmente la mesure de {b} à chaque passage. À chaque tour, affiche uniquement les mesures paires. Utilise une boucle et un test.",
        f"mesure = {a}\n% {n} ->\n    mesure = mesure + {b}\n    ~ mesure % 2 == 0 ->\n        ! mesure",
        [a + j*b for j in range(1,n+1) if (a+j*b)%2 == 0], ["ForNode", "IfNode"])
    yield (
        f"Définis et appelle une fonction avec {a} et {b}. Elle renvoie le reste de la division du plus grand de ses deux paramètres par le plus petit. Affiche ce reste.",
        f"DEF reste_positif(gauche, droite) ->\n    ~ gauche >= droite ->\n        _retour = gauche % droite\n    || ->\n        _retour = droite % gauche\nCALL reste_positif({a}, {b}) -> reste\n! reste",
        [max(a,b)%min(a,b)], ["DefNode", "CallNode", "IfNode"])
    yield (
        f"Crée un tableau contenant {a}, {b} et {k}. Parcours-le avec une boucle fixe, additionne toutes les valeurs puis affiche uniquement leur somme.",
        f"TAB ventes = {a}, {b}, {k}\nposition = 0\nsomme = 0\n% 3 ->\n    TAB.GET ventes -> position -> partie\n    somme = somme + partie\n    position = position + 1\n! somme",
        [a+b+k], ["ForNode", "TabNode"])
    retrait = max(b, a // 7 + 1)
    yield (
        f"Un stock commence à {a}. Retire {retrait} unités tant que c'est possible sans stock négatif. Affiche le stock restant, puis le nombre de retraits. Utilise une boucle conditionnelle.",
        f"stock = {a}\nretraits = 0\n%% stock >= {retrait} ->\n    stock = stock - {retrait}\n    retraits = retraits + 1\n! stock\n! retraits",
        [a % retrait, a // retrait], ["WhileNode"])
    yield (
        f"Fais une boucle de {n} tours. À chaque tour, appelle une fonction avec le numéro du tour (en partant de 1). La fonction renvoie le numéro fois {a}, plus {b}. Affiche chaque résultat.",
        f"DEF mesure_tour(tour) ->\n    _retour = tour * {a} + {b}\ntour = 0\n% {n} ->\n    tour = tour + 1\n    CALL mesure_tour(tour) -> mesure\n    ! mesure",
        [j*a+b for j in range(1,n+1)], ["ForNode", "DefNode", "CallNode"])
    u, v = 2 + n % 2, 2 + k % 2
    yield (
        f"Fais deux boucles imbriquées de {u} puis {v} tours. Ajoute {a} à un total initialisé à {b} à chaque tour interne, puis affiche le total après chaque boucle interne complète.",
        f"total = {b}\n% {u} ->\n    % {v} ->\n        total = total + {a}\n    ! total",
        [b + (j+1)*v*a for j in range(u)], ["ForNode"])
    yield (
        f"Écris un script qui initialise un tableau vide, y ajoute {a} puis {b}, affiche la longueur, retire la dernière valeur et affiche la valeur retirée puis la nouvelle longueur.",
        f"TAB.CREATE file\nTAB.PUSH file -> {a}\nTAB.PUSH file -> {b}\nTAB.LEN file -> taille\n! taille\nTAB.POP file -> retire\n! retire\nTAB.LEN file -> taille\n! taille",
        [2,b,1], ["TabNode"])
    yield (
        f"Règle un compteur à {n}, puis baisse-le de 1 tant qu'il est positif. À chaque tour, place le compteur multiplié par {a} dans un tableau. Affiche uniquement le premier élément, le dernier et la longueur.",
        f"TAB.CREATE journal\ncompteur = {n}\n%% compteur > 0 ->\n    TAB.PUSH journal -> compteur * {a}\n    compteur = compteur - 1\nTAB.LEN journal -> taille\nTAB.GET journal -> 0 -> premier\nTAB.GET journal -> taille - 1 -> dernier\n! premier\n! dernier\n! taille",
        [n*a,a,n], ["WhileNode", "TabNode"])
    yield (
        f"Convertis le texte \"lot{a}\" en majuscules avec STR.UPPER, puis affiche le résultat si {b} est supérieur à {k}. Sinon, affiche le texte d'origine.",
        f'origine = "lot{a}"\nSTR.UPPER origine -> majuscules\n~ {b} > {k} ->\n    ! majuscules\n|| ->\n    ! origine',
        [("LOT" if b>k else "lot")+str(a)], ["StrNode", "IfNode"])
    yield (
        f"Définis une fonction qui prend un compteur et renvoie la somme obtenue en ajoutant {b} exactement autant de fois que le compteur le demande. Appelle la fonction avec {n}, affiche le résultat, puis appelle-la avec {k} et affiche le second résultat.",
        f"DEF repeter(compte) ->\n    somme = 0\n    % compte ->\n        somme = somme + {b}\n    _retour = somme\nCALL repeter({n}) -> resultat\n! resultat\nCALL repeter({k}) -> resultat\n! resultat",
        [n*b,k*b], ["DefNode", "CallNode", "ForNode"])
    yield (
        f"Commence avec {a} dans un tableau. Pendant {n} tours, affiche l'élément à l'indice zéro, puis remplace-le par cette valeur augmentée de {k}. Utilise un vrai tableau et une boucle.",
        f"TAB registre = {a}, {b}\n% {n} ->\n    TAB.GET registre -> 0 -> valeur\n    ! valeur\n    TAB.SET registre -> 0 -> valeur + {k}",
        [a + j*k for j in range(n)], ["TabNode", "ForNode"])


def training_rows():
    rows = []
    for case in range(150):
        a = 2 + case
        b = 2 + (case * 7) % 17
        n = 2 + case % 5
        k = 2 + (case // 5) % 4
        # The complete case (including all its related prompts) stays grouped.
        for family, (instruction, body, trace, requires) in enumerate(_scenarios(a,b,n,k)):
            setting = _CONTEXT[(case+family) % len(_CONTEXT)]
            introduction = (
                f"Pour {setting}, écris un programme UVI complet. ",
                f"J'apprends UVI avec une mise en situation : {setting}. ",
                f"Voici un besoin pour {setting} : "
            )[(case+family)%3]
            rows.append(_row(f"cycle2-code:train:{case:03d}", introduction + instruction,
                             body, trace, requires))
    return rows


# Authored independently of the parameterized families; no input from a model.
_EXTERNAL = (
    ("Trois relevés valent 191, 182 et 203. Avec un tableau et une boucle, affiche seulement les relevés strictement supérieurs à 185, dans leur ordre d'origine.",
     "TAB releves = 191, 182, 203\ni = 0\n% 3 ->\n    TAB.GET releves -> i -> lecture\n    ~ lecture > 185 ->\n        ! lecture\n    i = i + 1", [191,203], ["TabNode","ForNode","IfNode"]),
    ("Un réservoir contient 17 litres. Tant qu'il reste plus de 4 litres, affiche la quantité courante puis enlève 4. Quand la boucle se termine, affiche le mot fini.",
     'litres = 17\n%% litres > 4 ->\n    ! litres\n    litres = litres - 4\n! "fini"', [17,13,9,5,"fini"], ["WhileNode"]),
    ("Écris une fonction UVI qui renvoie la valeur absolue de la différence de ses deux arguments. Appelle-la avec 197 et 241, puis avec 229 et 211, et affiche les résultats.",
     "DEF distance(a, b) ->\n    ~ a >= b ->\n        _retour = a - b\n    || ->\n        _retour = b - a\nCALL distance(197, 241) -> ecart\n! ecart\nCALL distance(229, 211) -> ecart\n! ecart", [44,18], ["DefNode","IfNode","CallNode"]),
    ("Convertis la chaîne FeNêTrE en minuscules avec une primitive STR. Affiche d'abord la chaîne convertie, puis sa longueur.",
     'mot = "FeNêTrE"\nSTR.LOWER mot -> simple\nSTR.LEN simple -> longueur\n! simple\n! longueur', ["fenêtre",7], ["StrNode"]),
    ("Crée un tableau contenant 208, 227 et 219. Remplace la valeur centrale par la somme des deux voisines et affiche le tableau dans l'ordre, un élément par ligne, avec une boucle.",
     "TAB bac = 208, 227, 219\nTAB.GET bac -> 0 -> debut\nTAB.GET bac -> 2 -> fin\nTAB.SET bac -> 1 -> debut + fin\nc = 0\n% 3 ->\n    TAB.GET bac -> c -> valeur\n    ! valeur\n    c = c + 1", [208,427,219], ["TabNode","ForNode"]),
    ("Avec deux boucles imbriquées, affiche deux rangées numérotées 1 et 2. Pour chaque rangée, affiche les trois valeurs 100 fois le numéro de rangée plus le numéro de colonne (1, 2 et 3). N'affiche rien d'autre.",
     "rangee = 0\n% 2 ->\n    rangee = rangee + 1\n    colonne = 0\n    % 3 ->\n        colonne = colonne + 1\n        ! 100 * rangee + colonne", [101,102,103,201,202,203], ["ForNode"]),
    ("Un score vaut 225. Avec une fonction, applique une remise de 20 si le score est au moins 220, sinon renvoie le score inchangé. Affiche le résultat pour ce score puis pour 215.",
     "DEF ajuster(score) ->\n    _retour = score\n    ~ score >= 220 ->\n        _retour = score - 20\nCALL ajuster(225) -> sortie\n! sortie\nCALL ajuster(215) -> sortie\n! sortie", [205,215], ["DefNode","IfNode","CallNode"]),
    ("Initialise le compteur à 7. Tant qu'il est positif, affiche-le uniquement s'il est impair, puis décrémente-le. Affiche 299 après la boucle.",
     "c = 7\n%% c > 0 ->\n    ~ c % 2 == 1 ->\n        ! c\n    c = c - 1\n! 299", [7,5,3,1,299], ["WhileNode","IfNode"]),
)


def external_rows():
    return [_row(f"cycle2-code:external:{i:02d}", *case)
            for i, case in enumerate(_EXTERNAL)]
