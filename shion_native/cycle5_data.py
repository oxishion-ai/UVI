"""Fresh first-party UVI composition exercises and frozen independent probes."""
import json

import uvi_engine as U

from .data import evaluate, make_prompt, parse_source, run_pure


def _row(task, group, origin, text, answer, **metadata):
    return dict(task=task, group=f"{origin}:{group}", origin=origin,
                prompt=make_prompt(task, text, metadata.pop("history", ())),
                answer=answer, **metadata)


def _case(group, origin, request, program, output, requires, explanation, clue, bad=None):
    source = "@UVI\n" + program
    result = run_pure(source)
    assert result.trapped is None and [str(x) for x in result.output] == output, (source, result)
    yield _row("generate", group, origin, request, source, output=output, requires=requires)
    yield _row("explain", group, origin, source,
               explanation + " Sortie : " + json.dumps(output, ensure_ascii=False),
               output=output, clues=[clue])
    if bad:
        invalid = "@UVI\n" + bad
        try:
            parse_source(invalid)
        except U.UVISyntaxError as error:
            diagnostic = error.diagnostic
        else:
            raise AssertionError(invalid)
        yield _row("diagnose", group, origin, invalid,
                   f"{diagnostic.code} ligne {diagnostic.line} colonne {diagnostic.column}.",
                   diagnostic=diagnostic.to_dict())
        yield _row("repair", group, origin, invalid, source, output=output, requires=requires)


def training_rows():
    origin = "cycle5-first-party-train"
    rows = []
    for i in range(32):
        n = i + 12
        a, b = 2 + i % 4, 1 + i % 6
        group = f"scenario-{i:02d}"
        raw = f'@UVI\nunites = {n}\n! unites\n~ unites > {n-1} ->\n    ! "{a} caisses"'
        body = raw.split("\n", 1)[1]
        rows.extend(_case(group, origin,
            f"Pour préparer un bordereau, affiche {n} via une variable. Dans un bloc conditionnel, affiche ensuite « {a} caisses » si la variable dépasse {n-1}.",
            body, [str(n), f"{a} caisses"], ["AssignNode", "IfNode"],
            "Le premier affichage est inconditionnel ; la condition est vraie pour les caisses.", "condition",
            body.replace(f'    ! "{a} caisses"', f'\t! "{a} caisses"')))
        body = (f"DEF assemble(x, y) ->\n    _retour = x + y\nCALL assemble({n}, {a}) -> lot\n"
                f"CALL assemble(lot, {b}) -> final\n! lot\n! final")
        rows.extend(_case(group, origin,
            f"Définis assemble(x, y) qui additionne ses deux paramètres. Appelle-la avec {n} et {a}, puis rappelle-la avec le résultat et {b}. Affiche les deux résultats dans l’ordre.",
            body, [str(n+a), str(n+a+b)], ["DefNode", "CallNode"],
            "Le second appel réutilise la valeur du premier appel.", "second appel",
            body.replace("lot, "+str(b)+")", "lot, "+str(b))))
        body = f'TAB outils = {n}, {a}\nTAB.SET outils -> 0 -> {n+b}\nTAB.GET outils -> 0 -> lu\n! lu'
        rows.extend(_case(group, origin,
            f"Utilise un tableau outils contenant {n} et {a}. Remplace le premier élément par {n+b}, lis-le et affiche-le.",
            body, [str(n+b)], ["TabNode"],
            "TAB.SET remplace la valeur située à l’indice 0 avant la lecture.", "TAB.SET"))
        h = (("user", f"Je documente un changement : le texte du bouton était Ancien {n}."),
             ("assistant", "Je peux retenir la nouvelle formulation."),
             ("user", f"Le nouveau bouton s’appelle Revoir {n}. Ne change pas le titre de la fenêtre."),
             ("assistant", "Seul le nom du bouton change."))
        rows.append(_row("chat", group, origin, "Quel texte mets-tu dans la notice du bouton ?",
                         f"Le bouton s’intitule Revoir {n}.", history=h, clues=[f"Revoir {n}"],
                         forbidden=[f"Ancien {n}"]))
    # These are genuine single authored exchanges, not paraphrases of the holdout.
    conversations = (
        ("lecture", "Je peux accéder à un port, mais je ne sais pas de quel type.",
         "Interroge l’hôte : les autorisations de lecture et d’écriture sont indépendantes."),
        ("cause", "L’éditeur indique une faute à la colonne 8. Est-ce toujours le caractère à changer ?",
         "Non. La colonne signale où l’erreur est repérée ; sa cause peut être plus tôt dans la ligne."),
        ("revue", "Je cherche une amélioration, pas une réécriture du programme.",
         "Identifie d’abord une difficulté mesurable. Je peux proposer une petite modification et expliquer ce qu’elle préserve."),
        ("traces", "Sur le premier programme, j’ai des nombres puis une erreur. Je veux comparer l’autre version.",
         "Compare la trace complète, dans l’ordre, et le diagnostic final. Les seuls nombres ne suffisent pas."),
        ("repli", "L’éditeur n’a pas donné de sous-code pour mon erreur.",
         "Copie le texte complet, la ligne et quelques instructions autour. Je ne peux pas reconstruire le sous-code à partir de rien."),
        ("memoire", "Le tableau est une liste de valeurs pour mon exercice ?",
         "Oui. Ses éléments sont accessibles par un indice ; le premier se trouve à l’indice zéro."),
        ("condition", "Si ma condition est fausse, est-ce que le bloc sinon doit toujours exister ?",
         "Non. Sans alternative, le programme saute le corps et continue après le bloc."),
        ("systeme", "Puis-je utiliser tes réponses comme preuve d’une exécution sur mon appareil ?",
         "Non. Une explication ou une vérification isolée ne prouve pas une exécution réelle sur ton appareil."),
    )
    rows.extend(_row("chat", topic, origin, q, a) for topic,q,a in conversations)
    return rows


def external_rows():
    origin = "test-authored:cycle5-generalisation"
    rows = []
    body = ('TAB casiers = 4, 1, 6, 2\nTAB.LEN casiers -> taille\nindice = 0\n'
            'somme = 0\n%% indice < taille ->\n    TAB.GET casiers -> indice -> valeur\n'
            '    ~ valeur % 2 == 0 ->\n        somme = somme + valeur\n'
            '    indice = indice + 1\n! somme')
    rows.extend(_case("casiers", origin,
        "Dans UVI, initialise casiers à 4, 1, 6, 2. À l’aide de %% et d’un test de parité dans la boucle, ajoute seulement les nombres pairs. Affiche le total après le parcours.",
        body, ["12"], ["TabNode", "WhileNode", "IfNode"],
        "Le test de parité retient 4, 6 et 2, puis le total est affiché hors de la boucle.", "parité",
        body.replace("! somme", "! somme)")))
    body = ('DEF triage(x) ->\n    ~ x >= 9 ->\n        _retour = "prioritaire"\n    || ->\n        _retour = "standard"\n'
            'CALL triage(5) -> a\nCALL triage(9) -> b\n! b\n! a')
    rows.extend(_case("triage", origin,
        "Écris une fonction triage(x) qui renvoie prioritaire dès 9 et standard autrement. Appelle-la avec 5 puis 9, et affiche en premier le résultat de 9.",
        body, ["prioritaire", "standard"], ["DefNode", "CallNode", "IfNode"],
        "Le seuil 9 est inclus. L’ordre des sorties est l’inverse de l’ordre des appels.", "seuil",
        body.replace("    || ->", "   || ->")))
    body = ('TAB mots = "x", "y"\nTAB.PUSH mots -> "z"\nTAB.POP mots -> dernier\n'
            'TAB.LEN mots -> n\n! dernier\n! n')
    rows.extend(_case("depile", origin,
        "Dans un tableau initialisé à x, y, ajoute z. Retire immédiatement le dernier élément avec TAB.POP. Affiche la valeur retirée puis la taille restante.",
        body, ["z", "2"], ["TabNode"],
        "TAB.POP retire z, puis TAB.LEN compte les deux éléments restants.", "TAB.POP"))
    old = '@UVI\nlimite = 7\n% 4 ->\n    valeur = limite + 9\n    ! valeur\n! limite'
    new = '@UVI\nlimite = 7\nvaleur = limite + 9\n% 4 ->\n    ! valeur\n! limite'
    before, after = run_pure(old), run_pure(new)
    assert before.output == after.output and before.variables == after.variables and after.steps < before.steps
    rows.append(_row("optimize", "hoist-and-epilogue", origin, old, new,
                     output=list(map(str, before.output)), state=before.variables, steps=before.steps,
                     requires=["ForNode"]))
    questions = (
        ("edition", ("L’avancement reste nommé brouillon.", "C’est son nom actuel.",
                     "Pour le second onglet seulement, remplace le libellé Historique par Relevés.", "Je distingue les deux onglets."),
         "Rappelle le libellé du second onglet.", "Le second onglet porte maintenant le libellé Relevés.", ["Relevés"], ["Historique"]),
        ("abstention", ("Un collègue dit que mon exemple a donné 27.", "Ce n’est pas encore une trace vérifiée.",
                         "Je n’ai ni le code ni sa sortie, uniquement sa remarque.", "Il manque des éléments vérifiables."),
         "Peux-tu certifier le résultat ?", "Non. Sans le code ni une trace, je ne peux pas certifier ce résultat.",
         ["non", "trace"], ["résultat certifié"]),
        ("arithmetique", ("Il y avait cinq tours à l’origine et trois affichages par tour.", "L’ancienne trace comptait 15 affichages.",
                         "Le nouveau programme garde cinq tours, mais affiche une seule fois par tour.", "Le nombre d’affichages par tour a changé."),
         "Cela fait combien de sorties dans le nouveau programme ?", "Cinq sorties : une par tour pendant cinq tours.",
         ["cinq sorties"], ["15 sorties"]),
        ("memoire", ("Mon tampon est resté dans le bloc @admin.", "Le tampon est lié à ce bloc.",
                       "L’hôte a refusé la permission pour le nouveau programme.", "Cette exécution n’a donc pas l’autorisation requise."),
         "Puis-je supposer que le second programme alloue son tampon ?", "Non. L’autorisation requise par @admin a été refusée.",
         ["non", "refusée"], ["tampon alloué"]),
    )
    for tag, utterances, q, a, clues, forbidden in questions:
        history = tuple(("user" if i%2==0 else "assistant", x) for i,x in enumerate(utterances))
        rows.append(_row("chat", tag, origin, q, a, history=history, clues=clues, forbidden=forbidden))
    return rows + _extended_external(origin)


def _extended_external(origin):
    rows = []
    for i, label in enumerate(("ivoire", "bleu", "rouille", "pourpre", "argent")):
        n = 8 + i
        cat = ("tortue", "lynx", "brebis", "martre", "cygne")[i]
        word = ("ancre", "sable", "ciel", "lierre", "orbite")[i]
        cases = (
            ("negation", f'Affiche "{label}" seulement si {n} n’est pas inférieur à {n-1}, en écrivant explicitement NOT dans un bloc.',
             f'@UVI\nx = {n}\n~ NOT (x < {n-1}) ->\n    ! "{label}"',
             [label], ["IfNode"]),
            ("compte-rebours", f"À l’aide d’une boucle %% et d’un compteur initialisé à {n}, soustrais deux à chaque tour jusqu’à ce qu’il soit inférieur à {n-2}. Affiche le compteur final.",
             f"@UVI\ncompteur = {n}\n%% compteur >= {n-2} ->\n    compteur = compteur - 2\n! compteur",
             [str(n-4)], ["WhileNode"]),
            ("pause-sortie", f'Écris une boucle de cinq tours avec %. Affiche "{cat}", puis arrête tout le programme dans le corps avec @STOP. L’affichage placé après le bloc ne doit pas être atteint.',
             f'@UVI\n% 5 ->\n    ! "{cat}"\n    @STOP\n! "après"',
             [cat], ["ForNode", "StopNode"]),
            ("mesure-texte", f'Utilise STR.LEN pour mesurer "{word}", puis affiche sa longueur plus {i+2}, sans altérer la chaîne.',
             f'@UVI\nnom = "{word}"\nSTR.LEN nom -> mesure\n! mesure + {i+2}',
             [str(len(word)+i+2)], ["StrNode"]),
            ("routine-etat", f"Pars d’une réserve de {n}. Définis la routine entamer, qui en retire 2. Appelle la routine trois fois et n’affiche que la réserve finale.",
             f"@UVI\nreserve = {n}\n*entamer ->\n    reserve = reserve - 2\n*entamer\n*entamer\n*entamer\n! reserve",
             [str(n-6)], ["RoutineDefNode", "RoutineCallNode"]),
            ("partage-alternative", f"Dans un bloc avec branche alternative, affiche l’identifiant {n} s’il est divisible par 3, sinon affiche son reste modulo 3. Ajoute le mot « fin » dans les deux cas, en dehors du bloc.",
             f'@UVI\nid = {n}\n~ id % 3 == 0 ->\n    ! id\n|| ->\n    ! id % 3\n! "fin"',
             [str(n if n % 3 == 0 else n % 3), "fin"], ["IfNode"]),
        )
        for tag, question, source, output, required in cases:
            result = run_pure(source)
            assert result.trapped is None and [str(x) for x in result.output] == output, (source, result)
            rows.append(_row("generate", f"{tag}:{label}", origin, question, source,
                             output=output, requires=required))
        dialogues = (
            ("dernier-nom", (f"La première version s’appelle Étui {n}.", "C’est le nom du premier fichier.",
                             f"Le fichier révisé est {word}-{n}, et la première version est conservée.", "Les deux fichiers restent distincts."),
             "Quel nom cites-tu pour la version révisée ?", f"La version révisée se nomme {word}-{n}.", [f"{word}-{n}"], [f"Étui {n}"]),
            ("garder-marge", ("Je veux rester dans le bloc intérieur.", "L’affichage serait au même niveau que les autres lignes de ce bloc.",
                              "Correction : mets l’impression après les deux blocs, qui commencent à la marge.", "Le nouvel emplacement est hors des blocs."),
             f"Quel retrait devant l’affichage de {cat} ?", "Aucun espace de retrait : l’affichage revient à la marge.",
             ["aucun", "marge"], ["quatre espaces", "huit espaces"]),
            ("choix-forme", (f"Je voulais écrire {label} pendant que reste est positif.", "Ce serait une répétition conditionnelle.",
                             f"En fait je connais le nombre de tours : exactement {n}.", "Le nombre de tours est désormais fixé."),
             "Quel en-tête choisis-tu ?", f"Utilise % {n} -> pour ouvrir la boucle.", [f"% {n} ->"], ["%%"]),
            ("numeros-lecture", (f"Mon tableau avait {n} entrées, sauf erreur.", "C’est le nombre annoncé.",
                                 "Je viens de recompter : il en manque deux par rapport à ce nombre.", "La longueur réelle est donc inférieure de deux."),
             "Quelle longueur indiquer ?", f"Indique une longueur de {n-2}.", [str(n-2)], [f"longueur de {n}."]),
            ("incertitude", (f"Le bouton {label} a disparu après un changement.", "On doit vérifier ce qui a changé.",
                             "Je n’ai donné ni le code, ni le diagnostic, ni ce que j’ai modifié.", "La cause n’est pas établie."),
             f"Est-ce assurément une erreur {word} ?", "Impossible à confirmer sans extrait ni diagnostic.",
             ["sans", "diagnostic"], ["assurément", "cause certaine"]),
            ("arret-trace", (f"Le rapport part d’une attente de {n} sorties.", "C’est un objectif, pas une trace.",
                             f"J’ai vérifié : après l’affichage {cat}, le script s’arrête avec @STOP avant de produire d’autres sorties.", "L’arrêt interrompt l’exécution."),
             "Peut-on garder les sorties qui auraient suivi ?", "Non. Les sorties après @STOP ne sont pas produites.",
             ["non", "@STOP"], ["oui", "restent affichées"]),
        )
        for tag, utterances, q, answer, clues, forbidden in dialogues:
            hist = tuple(("user" if j % 2 == 0 else "assistant", x) for j, x in enumerate(utterances))
            rows.append(_row("chat", f"{tag}:{label}", origin, q, answer, history=hist,
                             clues=clues, forbidden=forbidden))
    return rows
