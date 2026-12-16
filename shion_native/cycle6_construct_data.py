"""Training-only examples for UVI routines, text primitives and terminal stops."""
import json

from .data import make_prompt, run_pure


def training_rows():
    origin = "cycle6-construct-training"
    rows = []
    for i, noun in enumerate(("bibliothèque", "menu", "étagère", "scène", "drapeau", "voie",
                              "panneau", "atelier", "jardin", "cour", "salle", "guichet",
                              "pont", "sentier", "terrasse", "projecteur")):
        n = 16 + 4*i
        word = f"{noun}-{n}"
        lessons = (
            ("routine-ajout", f"Le journal {noun} commence avec {n} pages. Définis la routine signer qui ajoute deux pages. Appelle signer une fois, affiche le total, puis appelle signer encore une fois et affiche le nouveau total.",
             f"pages = {n}\n*signer ->\n    pages = pages + 2\n*signer\n! pages\n*signer\n! pages",
             [n+2, n+4], ["RoutineDefNode", "RoutineCallNode"],
             "La routine agit sur pages dans la mémoire courante. Deux appels ajoutent successivement deux pages."),
            ("routines-composees", f"Pour {noun}, pars de {n} points. Définis doubler pour multiplier les points par deux et bonus pour ajouter trois. Appelle bonus puis doubler et affiche les points.",
             f"points = {n}\n*doubler ->\n    points = points * 2\n*bonus ->\n    points = points + 3\n*bonus\n*doubler\n! points",
             [(n+3)*2], ["RoutineDefNode", "RoutineCallNode"],
             "L’ordre des appels compte : le bonus est ajouté avant le doublement."),
            ("str-chaine-entree", f'Convertis explicitement le texte "{n}" en nombre avec STR.NUM. Affiche le nombre obtenu plus 9.',
             f'STR.NUM "{n}" -> valeur\n! valeur + 9', [n+9], ["StrNode"],
             "STR.NUM transforme le texte en nombre avant l’addition effectuée à l’affichage."),
            ("str-separe-rejoint", f'Découpe le texte "{word},entrée" avec STR.SPLIT en prenant la virgule comme séparateur, puis recolle avec STR.JOIN et le séparateur " / ". Affiche le résultat.',
             f'STR.SPLIT "{word},entrée" -> "," -> parts\nSTR.JOIN parts -> " / " -> texte\n! texte',
             [f"{word} / entrée"], ["StrNode"],
             "Le découpage crée deux éléments ; STR.JOIN les relie avec le nouveau séparateur."),
            ("str-casse", f'À partir de "{word.upper()}", obtiens d’abord la version en minuscules via STR.LOWER. Affiche-la, puis affiche la longueur de cette chaîne obtenue avec STR.LEN.',
             f'STR.LOWER "{word.upper()}" -> petit\n! petit\nSTR.LEN petit -> taille\n! taille',
             [word.lower(), len(word.lower())], ["StrNode"],
             "STR.LOWER transforme la casse ; STR.LEN mesure le texte transformé."),
            ("stop-while", f"Chronomètre de {noun} : initialise le compteur à {n}. Avance d’une unité dans une boucle %% tant qu’il est inférieur à {n+6}. Dans le corps, si le compteur vaut {n+3}, affiche-le et arrête le programme avec @STOP. L’affichage placé après la boucle doit rester inaccessible.",
             f"chrono = {n}\n%% chrono < {n+6} ->\n    chrono = chrono + 1\n    ~ chrono == {n+3} ->\n        ! chrono\n        @STOP\n! 0",
             [n+3], ["WhileNode", "IfNode", "StopNode"],
             "Le compteur atteint la valeur de garde. @STOP termine le programme entier depuis le bloc imbriqué."),
            ("stop-routine", f'Pour le bouton {noun}, écris une routine terminer qui affiche le code {n} puis exécute @STOP. Appelle-la avant une impression "suite", qui doit être inaccessible.',
             f'*terminer ->\n    ! {n}\n    @STOP\n*terminer\n! "suite"',
             [n], ["RoutineDefNode", "RoutineCallNode", "StopNode"],
             "L’arrêt dans la routine ne rend pas la main à l’appelant et la dernière impression ne s’exécute pas."),
        )
        for family, request, program, output, required, explanation in lessons:
            source = "@UVI\n" + program
            run = run_pure(source)
            assert run.trapped is None and run.output == output, (source, run)
            expected = list(map(str, output))
            group = f"{origin}:{family}:{noun}"
            rows.extend((
                dict(task="generate", group=group, origin=origin,
                     prompt=make_prompt("generate", request), answer=source,
                     output=expected, requires=required),
                dict(task="explain", group=group, origin=origin,
                     prompt=make_prompt("explain", source),
                     answer=explanation + " Sortie : " + json.dumps(expected, ensure_ascii=False),
                     output=expected, clues=[]),
            ))
    return rows
