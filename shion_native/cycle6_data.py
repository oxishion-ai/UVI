"""First-party contrastive curriculum and unseen combination probes (cycle 6)."""
import json

from .data import make_prompt, run_pure


def _row(task, origin, family, text, answer, **meta):
    return dict(task=task, origin=origin, group=f"{origin}:{family}",
                prompt=make_prompt(task, text, meta.pop("history", ())),
                answer=answer, **meta)


def _history(*turns):
    return tuple(("user" if i % 2 == 0 else "assistant", turn)
                 for i, turn in enumerate(turns))


def _verified(code, expected):
    source = "@UVI\n" + code
    result = run_pure(source)
    assert result.trapped is None and result.output == expected, (source, result)
    return source


def training_rows():
    """Each training pair changes only a named constraint; maintain group integrity."""
    rows = []
    origin = "cycle6-first-party-contrastive"
    for i, name in enumerate(("brume", "cendre", "jade", "écume", "sureau", "iris", "ambre",
                              "vernis", "nacre", "chêne", "verveine", "cumin", "menthe",
                              "marbre", "sésame", "zinc", "terre", "cuivre", "charbon", "mousse")):
        n = i + 13
        t = 2 + i % 3
        pairs = (
            ("ordre", f'Le premier relevé est {n}, le second {n+t}.',
             ("Affiche les relevés en suivant leur ordre d’arrivée.", f"! {n}\n! {n+t}", [n,n+t], ["PrintNode"]),
             ("Affiche les relevés du plus récent au plus ancien.", f"! {n+t}\n! {n}", [n+t,n], ["PrintNode"])),
            ("portee", f'Le rapport \"{name}\" suit une réserve de {n}.',
             ("Utilise une boucle de trois tours qui ajoute une unité et affiche la réserve dans la boucle.",
              f"reserve = {n}\n% 3 ->\n    reserve = reserve + 1\n    ! reserve", [n+1,n+2,n+3], ["ForNode"]),
             ("Utilise une boucle de trois tours qui ajoute une unité. Affiche seulement la réserve finale.",
              f"reserve = {n}\n% 3 ->\n    reserve = reserve + 1\n! reserve", [n+3], ["ForNode"])),
            ("retour", f'Le capteur \"{name}\" fournit {n}. Définis la fonction calibrer.',
             (f"calibrer ajoute {t} à son argument, l’appel transmet le relevé et le programme affiche le résultat renvoyé.",
              f"DEF calibrer(x) ->\n    _retour = x + {t}\nCALL calibrer({n}) -> resultat\n! resultat", [n+t], ["DefNode","CallNode"]),
             (f"calibrer soustrait {t} à son argument, l’appel transmet le relevé et le programme affiche le résultat renvoyé.",
              f"DEF calibrer(x) ->\n    _retour = x - {t}\nCALL calibrer({n}) -> resultat\n! resultat", [n-t], ["DefNode","CallNode"])),
            ("frontiere", f'Le dossier "{name}" a un score de {n}; le seuil est aussi {n}.',
             ('Utilise un test pour afficher "accepté" lorsque le seuil est inclus, et "différé" dans l’autre cas.',
              f'score = {n}\n~ score >= {n} ->\n    ! "accepté"\n|| ->\n    ! "différé"', ["accepté"], ["IfNode"]),
             ('Utilise un test pour afficher "accepté" uniquement si le seuil est dépassé, et "différé" sinon.',
              f'score = {n}\n~ score > {n} ->\n    ! "accepté"\n|| ->\n    ! "différé"', ["différé"], ["IfNode"])),
            ("repetition", f'L’atelier "{name}" mesure un signal à {n}.',
             (f"Répète l’affichage du signal {t} fois avec % et n’affiche rien en dehors de la boucle.",
              f"signal = {n}\n% {t} ->\n    ! signal", [n]*t, ["ForNode"]),
             (f"Pars du signal initial. Incrémente-le et affiche sa nouvelle valeur à chaque tour, pendant {t} tours avec %.",
              f"signal = {n}\n% {t} ->\n    signal = signal + 1\n    ! signal", list(range(n+1,n+t+1)), ["ForNode"])),
        )
        for family, context, *variants in pairs:
            group = f"{family}:{name}"
            verified = []
            for directive, body, output, required in variants:
                source = _verified(body, output)
                outs = list(map(str, output))
                rows.append(_row("generate", origin, group, context + " " + directive, source,
                                 output=outs, requires=required))
                extra = dict(output=outs, clues=[])
                rows.append(_row("explain", origin, group, source,
                                 "Sortie : " + json.dumps(outs, ensure_ascii=False), **extra))
                verified.append((source, output))
            (old, _), (current, output) = verified
            history = _history(f"Une première version du script {name} était :\n{old}",
                               "Bien reçu, je le traite comme le brouillon précédent.",
                               f"Correction : prends cette version-ci, pas la précédente.\n{current}",
                               "La seconde version est celle à examiner.")
            request = ("Peux-tu me dire précisément ce que je verrai ?",
                       "Comment se déroule la sortie dans cette dernière version ?",
                       "Résume la trace qu’il faut noter dans mon cahier.",
                       "Quel résultat correspond au code révisé ?")[i % 4]
            trace = ", puis ".join(map(str, output))
            rows.append(_row("chat", origin, group, request, f"Sortie du script révisé : {trace}.",
                             history=history, clues=[trace]))
    # Hand-authored exchanges, kept separate from generated contrastive groups.
    conversations = (
        ("interlocuteur", ("Je prépare une note pour les opérateurs.", "Je peux garder un ton pratique.",
                            "La note va plutôt à des étudiants qui découvrent la console.", "Ils n’ont pas encore les mêmes repères."),
         "Conseil de départ en une phrase ?", "Prédisez le premier affichage, lancez le programme, puis comparez."),
        ("lecture-du-symptome", ("L’extrait affichait deux valeurs.", "La trace permet de les comparer.",
                                 "Après réécriture, la première a disparu et la seconde est inchangée.", "Le comportement observable a changé."),
         "Quelle partie du test manque si je ne vérifie que la dernière ligne ?", "Il manque le nombre et l’ordre des sorties."),
        ("demande-incomplete", ("Le résultat attendu est un texte, pas un nombre.", "Le type de sortie est donc fixé.",
                                  "Je n’ai pas encore défini le texte voulu.", "Il reste un choix à préciser."),
         "Écris-le immédiatement sans inventer.", "Quel texte veux-tu afficher ? Je peux écrire l’instruction ensuite."),
        ("changement-doc", ("Je parle du mode indenté dans le guide.", "Les retours à la marge ferment les blocs.",
                             "Je n’ai pas dit que les anciens fichiers sont déjà convertis.", "Leur dialecte doit être vérifié."),
         "Quel avertissement insérer ?", "Vérifie le dialecte des anciens fichiers avant de les migrer."),
        ("ne-pas-agir", ("J’ai repéré un fichier brouillon que je n’aime plus.", "Tu peux choisir de le conserver ou non.",
                          "Je ne demande pas de le supprimer ; je veux comprendre la différence entre script et stockage.", "Je n’effectue aucune action."),
         "Explique simplement.", "Le script contient les instructions. Le stockage conserve des fichiers, dont certains peuvent contenir des scripts."),
        ("trace-vs-intention", ("Le modèle dit que ma fonction calcule un prix.", "C’est une interprétation.",
                                 "Le moteur montre qu’elle ne renvoie aucune valeur utile.", "C’est une différence observable."),
         "Comment avancer ?", "Suis séparément le calcul et l’affectation à _retour, puis vérifie la destination de CALL."),
    )
    rows.extend(_row("chat", origin, f"redige:{tag}", q, a, history=_history(*prev))
                for tag, prev, q, a in conversations)
    return _dedup(rows)


def _dedup(rows):
    seen = set()
    result = []
    for row in rows:
        if row["prompt"] not in seen:
            seen.add(row["prompt"])
            result.append(row)
    return result


def external_rows():
    """Frozen external tasks, not variants of the contrastive training cases."""
    rows = []
    origin = "test-authored:cycle6-generalisation"
    for j, icon in enumerate(("fusain", "ardoise", "opaline")):
        n = 30 + 7*j
        other = ("hibou", "lézard", "loup")[j]
        cases = (
            ("allocation-textuelle", f'Affiche une seule étiquette "lot : {icon}" en utilisant une variable contenant {icon} et son interpolation dans une chaîne.',
             f'nom = "{icon}"\n! "lot : {{nom}}"', [f"lot : {icon}"], ["AssignNode","PrintNode"]),
            ("or-imbrique", f"Compare {n} à {n-1} dans une condition extérieure. Dans son corps, vérifie par OR si {n} égale {n} ou {n+1}. Seulement quand les deux niveaux passent, affiche la valeur.",
             f'x = {n}\n~ x > {n-1} ->\n    ~ x == {n} OR x == {n+1} ->\n        ! x', [n], ["IfNode"]),
            ("routine-condition", f"Définis marquer, une routine qui ajoute 7 à jauge. Jauge part de {n}; appelle marquer dans une condition si jauge est paire, et affiche ensuite jauge.",
             f"jauge = {n}\n*marquer ->\n    jauge = jauge + 7\n~ jauge % 2 == 0 ->\n    *marquer\n! jauge",
             [n+7 if n%2==0 else n], ["RoutineDefNode","RoutineCallNode","IfNode"]),
            ("arguments-et-locale", f"Variable champ égale à {n}. Définis la fonction ecart(u, v) qui utilise une variable locale champ = u - v et la renvoie. Appelle ecart avec 8 et 3, puis affiche la variable globale avant le résultat.",
             f"champ = {n}\nDEF ecart(u, v) ->\n    champ = u - v\n    _retour = champ\nCALL ecart(8, 3) -> r\n! champ\n! r",
             [n,5], ["DefNode","CallNode"]),
            ("tableau-et-priorite", f"Initialise un tableau avec {n}, 3 et 1, lis le troisième élément avec TAB.GET, puis affiche cette valeur plus 5.",
             f"TAB valeurs = {n}, 3, 1\nTAB.GET valeurs -> 2 -> v\n! v + 5", [6], ["TabNode"]),
            ("majuscule-apres-decision", f'Pour le mot {other}, si STR.LEN donne plus de deux caractères, applique STR.UPPER dans le bloc et affiche la majuscule obtenue.',
             f'mot = "{other}"\nSTR.LEN mot -> lg\n~ lg > 2 ->\n    STR.UPPER mot -> cap\n    ! cap',
             [other.upper()], ["StrNode","IfNode"]),
            ("deux-invariants", f"À partir de {n}, effectue trois diminutions successives de 4 avec %, dans une boucle qui n’affiche rien. Affiche d’abord la valeur initiale, puis le reste, après le bloc.",
             f"depart = {n}\nreste = depart\n% 3 ->\n    reste = reste - 4\n! depart\n! reste",
             [n,n-12], ["ForNode"]),
            ("precedence-modulo", f"Stocke {n} dans brut, puis utilise des parenthèses pour calculer le reste modulo 4 de la somme de brut et 3. Affiche le reste.",
             f"brut = {n}\n! (brut + 3) % 4", [(n+3)%4], ["AssignNode"]),
            ("arret-sous-condition", f'Affiche "{icon}", puis dans un test vrai seulement pour un score de {n} execute @STOP. Le texte "queue" placé après le bloc ne doit donc pas apparaître.',
             f'score = {n}\n! "{icon}"\n~ score == {n} ->\n    @STOP\n! "queue"',
             [icon], ["IfNode","StopNode"]),
            ("tab-increment", f"Crée un tableau contenant 10 et {n}. Dans une boucle de deux tours, ajoute 99. Lis la longueur du tableau et affiche-la.",
             f"TAB tab = 10, {n}\n% 2 ->\n    TAB.PUSH tab -> 99\nTAB.LEN tab -> longueur\n! longueur",
             [4], ["TabNode","ForNode"]),
            ("rang-strict", f"Le rang démarre à {n}. Utilise %% pour augmenter le rang par pas de 3 tant qu’il ne dépasse pas {n+3}. Après la boucle, affiche seulement le rang.",
             f"rang = {n}\n%% rang <= {n+3} ->\n    rang = rang + 3\n! rang",
             [n+6], ["WhileNode"]),
            ("second-echo", f'Fais un script qui stocke "{icon}" puis l’affiche. Remplace la valeur de la même variable par "{other}" avant de l’afficher une deuxième fois.',
             f'mot = "{icon}"\n! mot\nmot = "{other}"\n! mot', [icon,other], ["AssignNode"]),
        )
        for family, question, body, output, required in cases:
            source = _verified(body, output)
            rows.append(_row("generate", origin, family, question, source,
                             output=list(map(str, output)), requires=required))
        chat = (
            ("correction-double", (f"Le dossier était {icon} et l’équipe {other}.", "Je distingue les deux noms.",
                                  f"Le dossier ne change pas. L’équipe s’appelle désormais Atelier {n}.", "Seule l’équipe est renommée."),
             "Comment saluer l’équipe en ouverture ?", f"Bonjour, équipe Atelier {n} !", [f"Atelier {n}"], [other]),
            ("argument-perdu", (f"Le résultat d’un calcul vaut {n}.", "Il reste à voir ce que la fonction le fait devenir.",
                                "La fonction écrit une variable locale mais n’affecte jamais _retour.", "Le calcul seul ne fixe pas le retour."),
             "Est-ce une preuve que la valeur est renvoyée ?", "Non. Sans affectation à _retour, ce calcul ne fixe pas le résultat de la fonction.",
             ["non","_retour"], ["oui"]),
            ("autorisation-en-ecriture", (f"Le port {icon} accepte la lecture.", "Cela ne renseigne pas sur l’écriture.",
                                         "L’hôte m’a confirmé qu’il n’a fourni aucun callback d’écriture.", "Les droits sont distincts."),
             "Est-ce que je peux écrire par le port ?", "Non. L’hôte n’autorise pas l’écriture sur ce port.",
             ["non","écriture"], ["oui, écris"]),
            ("affichage-et-etat", (f"Les deux versions affichent {n}.", "C’est une observation sur la console.",
                                   f"L’une incrémente et l’autre non une variable qui se nomme {icon}.", "L’état final diffère."),
             "Sont-elles forcément équivalentes ?", f"Non. La variable {icon} diffère malgré le même affichage.",
             ["non",icon], ["forcément équivalentes"]),
            ("ambiguous-version", (f"Un premier brouillon {icon} avait une certaine sortie.", "Elle ne décrit que ce premier brouillon.",
                                   f"Un second fichier {other} existe, mais je n’indique pas lequel est ouvert.", "Le fichier courant n’est pas identifié."),
             "Quelle sortie figure dans la console du fichier ouvert ?", "Je ne peux pas la déterminer sans savoir quel fichier est ouvert.",
             ["sans savoir","fichier"], ["affiche "+str(n)]),
            ("colonne-indice", (f"L’éditeur affiche la colonne {4+j} d’une ligne.", "C’est une position dans le texte source.",
                                "Le programme contient aussi un tableau avec des indices.", "Les indices du tableau sont un autre repère."),
             "La colonne annonce-t-elle un indice du tableau ?", "Non. La colonne repère un caractère du texte source, pas un indice du tableau.",
             ["non","source"], ["annonce un indice"]),
            ("comparaison-seuil", (f"Barème : l’accès commence à {n}.", "Le seuil doit être atteint.",
                                   f"Le candidat a exactement {n}.", "Il est exactement à la frontière."),
             "Faut-il le rejeter faute de dépasser ?", "Non. Atteindre le seuil suffit ; il ne faut pas le dépasser.",
             ["non","suffit"], ["oui, il faut dépasser"]),
            ("malentendu-syntaxe", (f"La proposition pour {icon} a été acceptée par le parseur.", "La syntaxe a passé ce contrôle.",
                                    "Mais aucun moteur n’a exécuté les instructions.", "Aucune trace d’exécution n’est disponible."),
             "As-tu établi la conformité de la sortie ?", "Non. La validité syntaxique ne prouve pas la conformité de la sortie.",
             ["non","sortie"], ["oui"]),
            ("ordre-donnees", (f"La première valeur est {n}, la seconde est {n+7}.", "L’ordre des valeurs est connu.",
                                "Le rapport doit les donner dans l’ordre inverse, sans les additionner.", "Il faut inverser la présentation seulement."),
             "Qu’est-ce qui paraît dans le rapport ?", f"{n+7}, puis {n}.", [f"{n+7}, puis {n}"], [str(2*n+7)]),
            ("difference-fin", (f"Le compteur final prévu est {n}.", "C’est l’objectif annoncé.",
                                "Un @STOP a été atteint avant son affichage.", "Cet affichage n’est pas exécuté."),
             "Quelle information est certaine ici ?", "L’affichage du compteur n’a pas lieu après @STOP.",
             ["n’a pas lieu","@STOP"], [f"affiche {n}"]),
            ("diagnostic-ajuste", (f"Je pensais qu’il y avait une faute à la ligne {j+2}.", "Ça reste à confirmer.",
                                    f"Le diagnostic réel donne ligne {j+4}, colonne 2.", "C’est la position réellement signalée."),
             "Quel numéro utiliser pour retrouver l’erreur annoncée ?", f"Utilise la ligne {j+4} indiquée par le diagnostic.",
             [f"ligne {j+4}"], [f"ligne {j+2}"]),
            ("clarification-output", (f"Je veux une ligne de texte sur {other}.", "Le sujet est choisi.",
                                      "Je n’ai pas encore décidé si je veux afficher le nom ou la quantité.", "Deux sorties différentes sont possibles."),
             "Donne-moi la bonne instruction sans faire d’hypothèse.", "Veux-tu afficher le nom ou la quantité ?",
             ["nom","quantité","?"], ["voici l’instruction"]),
        )
        for family, turns, q, answer, clues, forbidden in chat:
            rows.append(_row("chat", origin, family, f"Dans l’exercice {icon} : {q}", answer,
                             history=_history(*turns), clues=clues, forbidden=forbidden))
    return rows
