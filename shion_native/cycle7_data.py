"""Conditional, offline Cycle 7 first-party UVI curriculum and blind probes."""
import json

from shion_native.data import make_prompt, run_pure


def _case(task, scope, family, text, answer, **metadata):
    return dict(task=task, group=f"{scope}:{family}", origin=scope,
                prompt=make_prompt(task, text, metadata.pop("history", ())),
                answer=answer, **metadata)


def _checked(body, expected):
    source = "@UVI\n" + body
    result = run_pure(source)
    assert result.trapped is None and result.output == expected, (source, result)
    return source


def _h(*turns):
    return tuple(("user" if i % 2 == 0 else "assistant", x) for i,x in enumerate(turns))


def _gen(rows, scope, family, question, body, expected, requires):
    script = _checked(body, expected)
    rows.append(_case("generate", scope, family, question, script,
                      output=list(map(str, expected)), requires=list(requires)))
    return script


def training_rows():
    scope = "cycle7-independent-train"
    rows = []
    for i, subject in enumerate(("boussole", "pépite", "bambou", "treuil", "tambour", "loupe",
                                 "timbre", "voile", "ficelle", "pochette", "mètre", "balise")):
        n = 21 + i
        cases = (
            ("borne-conjunction", f'Si la charge de {subject} est entre 9 et {n} inclus, affiche "autorisé". Utilise deux comparaisons réunies par AND. Teste avec {n}.',
             f'charge = {n}\n~ charge >= 9 AND charge <= {n} ->\n    ! "autorisé"',
             ["autorisé"], ["IfNode"], "Le bord supérieur est inclus et les deux comparaisons sont vraies."),
            ("indices-deux-usages", f"Crée une liste avec {n}, 3 et 5. Récupère ses deux premières valeurs via TAB.GET et affiche leur différence dans l’ordre premier moins deuxième.",
             f"TAB liste = {n}, 3, 5\nTAB.GET liste -> 0 -> avant\nTAB.GET liste -> 1 -> apres\n! avant - apres",
             [n-3], ["TabNode"], "Les indices 0 et 1 donnent les deux premières valeurs avant la soustraction."),
            ("def-et-interpolation", f"Écris la fonction ranger(x) qui renvoie x plus 2. Appelle-la avec {n}. Affiche le résultat dans la phrase « Casier : nombre » avec interpolation.",
             f'DEF ranger(x) ->\n    _retour = x + 2\nCALL ranger({n}) -> resultat\n! "Casier : {{resultat}}"',
             [f"Casier : {n+2}"], ["DefNode","CallNode"], "L’appel stocke la valeur de retour ; les accolades l’insèrent dans le texte."),
            ("str-et-test", f'Mesure "{subject}-{n}" avec STR.LEN. Si la longueur dépasse trois caractères, affiche la longueur. Sinon affiche zéro.',
             f'mot = "{subject}-{n}"\nSTR.LEN mot -> lg\n~ lg > 3 ->\n    ! lg\n|| ->\n    ! 0',
             [len(subject)+3], ["StrNode","IfNode"], "STR.LEN compte les caractères et le test choisit la première branche."),
            ("routine-branche", f'Un panier contient la quantité {n}. Crée une routine remiser qui enlève 5. Appelle-la seulement si le panier dépasse {n-1}, puis affiche la quantité.',
             f'panier = {n}\n*remiser ->\n    panier = panier - 5\n~ panier > {n-1} ->\n    *remiser\n! panier',
             [n-5], ["RoutineDefNode","RoutineCallNode","IfNode"], "La condition étant vraie, la routine agit sur la quantité courante."),
            ("boucle-trace", f"Affiche {n} avant une boucle %. Une boucle de trois tours ajoute chaque fois deux à la même variable ; réaffiche une seule fois après la boucle.",
             f'total = {n}\n! total\n% 3 ->\n    total = total + 2\n! total',
             [n,n+6], ["ForNode"], "Le premier affichage précède les mises à jour et le dernier vient après les trois tours."),
        )
        for family, request, body, expected, required, why in cases:
            group = f"{family}:{subject}"
            script = _gen(rows, scope, group, request, body, expected, required)
            rows.append(_case("explain", scope, group, script,
                              why + " Sortie : " + json.dumps(list(map(str, expected)), ensure_ascii=False),
                              output=list(map(str, expected)), clues=[]))
            trace = " puis ".join(map(str, expected))
            history = _h(f"Le premier brouillon pour {subject} ne correspond plus au cahier.",
                         "Je ne prends pas ce brouillon comme référence.",
                         f"Voici le script courant, sans autre modification :\n{script}",
                         "Je distingue l’extrait courant du brouillon.")
            question = ("Selon ce code, note la sortie, sans proposer de modification.",
                        "Écris seulement la trace dans le bon ordre.", "Qu’est-ce qui apparaîtra ?")[i%3]
            rows.append(_case("chat", scope, group, question, f"Sortie : {trace}.",
                              history=history, clues=[trace]))
    authored = (
        ("incomplet", ("Je cherche à comparer deux variantes.", "Il faut leurs traces ou leurs sources.",
                       "La deuxième version n’est pas encore écrite.", "Sa sortie n’est pas déterminable."),
         "Donne une conclusion sur l’équivalence sans inventer.", "Je ne peux pas conclure sans la deuxième version."),
        ("code-masque", ("Mon script a des chaînes qui expliquent ce qu’il fait.", "Le texte imprimé peut raconter autre chose que l’action réelle.",
                          "Le texte dit « écriture réussie », mais aucune instruction d’écriture ne figure dans l’extrait.", "Les deux faits ne doivent pas être confondus."),
         "L’impression prouve-t-elle l’écriture ?", "Non. L’affichage seul ne prouve aucune écriture."),
        ("option", ("Je pensais utiliser le nom sentier.", "C’est le nom provisoire.",
                     "Je choisis plutôt carrefour, et ne modifie que le titre.", "Seul le titre change."),
         "Juste le mot à mettre, sans préface.", "carrefour"),
        ("public", ("J’ai préparé une explication pour ma collègue développeuse.", "Elle connaît déjà les variables.",
                     "Le destinataire final est un élève qui ne les connaît pas.", "Je pars d’un exemple concret."),
         "Définis variable d’un mot d’expérience, sans jargon.", "Une variable est un nom auquel le programme associe une valeur."),
    )
    rows.extend(_case("chat", scope, f"authored:{family}", q, a, history=_h(*h))
                for family,h,q,a in authored)
    return rows


def external_rows():
    """Frozen external combinations, not reused as training formulations."""
    scope = "test-authored:cycle7-blind"
    rows = []
    for i, key in enumerate(("cerné", "rugueux", "poreux")):
        n = 39 + 5*i
        token = ("drisse", "taquet", "palan")[i]
        program_cases = (
            ("texte-main-arguments", f'Définis etiqueter(x, y) qui renvoie x plus y. Appelle-la avec {n} et 8. Recopie la valeur dans la chaîne "Reçu : nombre" avec interpolation.',
             f'DEF etiqueter(x, y) ->\n    _retour = x + y\nCALL etiqueter({n}, 8) -> r\n! "Reçu : {{r}}"', [f"Reçu : {n+8}"], ["DefNode","CallNode"]),
            ("repetition-sur-limite", f"Pars de {n}. Augmente le compteur de 2 avec %% pendant qu’il est strictement sous {n+3}. Affiche le compteur avant chaque incrément et rien après.",
             f"c = {n}\n%% c < {n+3} ->\n    ! c\n    c = c + 2", [n,n+2], ["WhileNode"]),
            ("branche-et-second-test", f'Utilise un test pour afficher "{key}" si {n} est supérieur à 10. Ensuite, dans un autre test indépendant, affiche "{token}" si {n} est inférieur à 100.',
             f'x = {n}\n~ x > 10 ->\n    ! "{key}"\n~ x < 100 ->\n    ! "{token}"', [key, token], ["IfNode"]),
            ("tableau-lecture-composee", f"Dans un tableau contenant 5, {n}, 3, lis les deux dernières cases et affiche leur somme. Ne change pas le tableau.",
             f"TAB t = 5, {n}, 3\nTAB.GET t -> 1 -> a\nTAB.GET t -> 2 -> b\n! a + b", [n+3], ["TabNode"]),
            ("routine-effet-et-observation", f"Cumul démarre à {n}. Définis la routine verser qui ajoute 7. Appelle-la deux fois dans une boucle %, puis affiche cumul et cumul moins 1 après la boucle.",
             f"cumul = {n}\n*verser ->\n    cumul = cumul + 7\n% 2 ->\n    *verser\n! cumul\n! cumul - 1", [n+14,n+13], ["RoutineDefNode","RoutineCallNode","ForNode"]),
            ("chaine-transformation-et-memoire", f'Applique STR.UPPER à "{token}{n}". Mesure ensuite la longueur du résultat avec STR.LEN. Affiche d’abord la longueur, puis le texte en majuscule.',
             f'STR.UPPER "{token}{n}" -> cap\nSTR.LEN cap -> lg\n! lg\n! cap', [len(token)+2,f"{token.upper()}{n}"], ["StrNode"]),
            ("stop-avant-test", f'Prépare un compteur égal à {n}. Avec une boucle de trois tours, affiche "{token}" au début du corps puis arrête tout avec @STOP. Un affichage du compteur placé après la boucle ne doit pas se produire.',
             f'c = {n}\n% 3 ->\n    ! "{token}"\n    @STOP\n! c', [token], ["ForNode","StopNode"]),
            ("operand-mathematique", f"Utilise a={n}, b=7 et c=2. Affiche d’abord (a moins b) multiplié par c, puis le reste de a divisé par b.",
             f"a = {n}\nb = 7\nc = 2\n! (a - b) * 2\n! a % b", [(n-7)*2,n%7], ["AssignNode"]),
            ("ambigu-bloc-explicite", f'Utilise un bloc avec alternative. Si la valeur {n} est strictement inférieure à {n}, affiche "dessous"; sinon affiche "{key}". Après les deux branches, affiche "{token}".',
             f'valeur = {n}\n~ valeur < {n} ->\n    ! "dessous"\n|| ->\n    ! "{key}"\n! "{token}"', [key,token], ["IfNode"]),
            ("inverse-emboite", f"Fais une boucle % de deux tours. Dans son corps, fais deux affichages de {n} avec une seconde boucle %. Laisse l’affichage de zéro hors des deux blocs.",
             f"% 2 ->\n    % 2 ->\n        ! {n}\n! 0", [n]*4+[0], ["ForNode"]),
        )
        for family, request, program, output, required in program_cases:
            _gen(rows, scope, family, request, program, output, required)
        chats = (
            ("deux-courriels", (f"Le dossier {key} concernait l’essai sur ordinateur.", "Je distingue les plateformes.",
                                f"Le retour que je veux lire concerne seulement l’essai mobile nommé {token}.", "Le filtre est désormais le mobile."),
             "Quel dossier je dois chercher pour ce retour ?", f"Le dossier mobile {token}.", [token,"mobile"], [key]),
            ("revision-quantite", (f"La fiche annonce {n} unités.", "C’est le chiffre à vérifier.",
                                   "La quantité a été corrigée : on a retiré quatre unités.", "Il faut retrancher quatre au chiffre précédent."),
             "Combien dois-je indiquer ?", f"Indique {n-4} unités.", [str(n-4)], [f"{n} unités"]),
            ("trace-avec-diagnostic", (f"La première VM a affiché {n} puis signalé une erreur.", "La trace inclut aussi l’arrêt en erreur.",
                                       "La deuxième affiche le même nombre et termine normalement.", "Le statut final n’est pas le même."),
             "Les comportements sont-ils vraiment identiques ?", "Non. Les deux sorties ont le même nombre, mais le statut final diffère.",
             ["non","statut"], ["sont identiques"]),
            ("clarifier-nombre", (f"Le programme mentionne {n}.", "Je ne sais pas si c’est une entrée ou la sortie voulue.",
                                   "Je n’ai donné qu’un extrait de l’énoncé, pas le script.", "Il manque le rôle du nombre."),
             "Avant d’écrire, quelle question poses-tu ?", f"{n} est-il la valeur d’entrée ou le résultat attendu ?", ["entrée","résultat","?"], ["voici le script"]),
            ("duree-symbole", (f"Le script de {token} doit s’arrêter à un nombre inconnu de tours.", "Il faut tester une condition.",
                                "La condition vaut vrai tant que la lecture reste en cours.", "La boucle testera cette condition."),
             "Quel marqueur correspond à ce genre de boucle ?", "%% correspond à une boucle conditionnelle.", ["%%","conditionnelle"], ["nombre fixé"]),
            ("interpolation-indication", (f"J’ai une chaîne contenant le mot {token}.", "Il peut s’agir d’un texte affiché littéralement.",
                                         f"Le nom {token} est en réalité une variable et je veux lire sa valeur dans la chaîne.", "Il faut interpoler la variable."),
             "Qu’est-ce que j’écris autour du nom ?", f"Écris {{{token}}}, entre accolades.", ["{"+token+"}","accolades"], ["parenthèses"]),
            ("pas-droit-vfs", (f"Le script {token} utilise une commande du stockage.", "Cette commande n’est pas simplement un affichage.",
                               "L’analyse de syntaxe a réussi. Le moteur n’a pas lancé cette commande.", "Aucune opération de stockage n’est établie."),
             "Peut-on conclure que le fichier existe maintenant ?", "Non. Le parseur seul ne prouve pas qu’un fichier a été créé.",
             ["non","parseur"], ["oui"]),
            ("dernier-format", (f"Prépare une explication pour le document {key}.", "Je peux la détailler.",
                                f"Finalement, donne seulement le nouveau titre : Fiche {token}.", "Je garde seulement le titre."),
             "Donne le texte copiable.", f"Fiche {token}", [f"Fiche {token}"], [key,"voici"]),
            ("ne-pas-supposer-conversion", (f"La personne a tapé le texte {n}.", "Cela ne renseigne pas sur son type dans le programme.",
                                            "L’extrait ne montre pas de conversion.", "On ne peut pas supposer qu’un entier a été produit."),
             "Puis-je garantir l’addition numérique ?", "Non. Il faut vérifier le type ou la conversion dans le script.",
             ["non","conversion"], ["oui"]),
            ("nouveau-code-trop-vieux", (f"Un ancien extrait produisait {n} dans la console.", "Ce résultat porte sur cet extrait.",
                                         "J’ai remplacé tout le fichier, sans t’envoyer la nouvelle version.", "Je n’ai pas le nouveau code."),
             "Quelle est la nouvelle sortie exacte ?", "Je ne peux pas connaître la nouvelle sortie sans le nouveau code.",
             ["sans","nouveau code"], [f"affiche {n}"]),
        )
        for family, h, question, answer, clues, neg in chats:
            rows.append(_case("chat", scope, family, f"Pour le cas {key} : {question}", answer,
                              history=_h(*h), clues=clues, forbidden=neg))
    return rows
