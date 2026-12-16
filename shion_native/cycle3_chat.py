"""Third-cycle first-party French dialogue, distinct from earlier benchmarks."""
from .data import make_prompt, run_pure


def _row(topic, history, question, answer, *, origin, clues=(), forbidden=(), check=None):
    row = dict(task="chat", group=f"{origin}:{topic}", origin=origin, topic=topic,
               prompt=make_prompt("chat", question, history), answer=answer,
               turns=len(history) + 1)
    if clues:
        row["clues"] = list(clues)
    if forbidden:
        row["forbidden"] = list(forbidden)
    if check:
        row["check"] = check
    return row


def _history(*utterances):
    return tuple(("user" if i % 2 == 0 else "assistant", x) for i, x in enumerate(utterances))


# Drafted independently as conversational episodes, not benchmark rewrites.
_EPISODES = (
    ("quai", "Mon programme emmène des vélos sur le quai nord.", "Le quai nord est la destination actuelle.",
     "Finalement ils vont côté canal, mais les piétons restent au nord.", "J’ai bien distingué les deux groupes.",
     "Rédige juste la consigne aux cyclistes.", "Cyclistes, dirigez-vous vers le côté canal."),
    ("cuisine", "Je collectionne des recettes dans un petit programme.", "Tu peux commencer par une fiche et quelques ingrédients.",
     "J’ai dit recettes, mais je veux seulement enregistrer les idées de menus, sans ingrédients.", "Ton inventaire porte donc sur les menus.",
     "Quel nom proposer pour le tableau ?", "menus est court et décrit ce que le tableau contient."),
    ("agenda", "Tu peux noter mercredi pour mon rappel ?", "Mercredi est le jour que tu envisages.",
     "Attention, c’est jeudi matin que je suis libre, mais je ne demande plus de rappel.", "Compris : jeudi matin, et pas de rappel.",
     "Quel créneau dois-je éviter de proposer, alors ?", "Évite mercredi. Tu as indiqué être libre jeudi matin."),
    ("surnom", "Mon groupe s’appelle Sablier.", "D’accord, le groupe Sablier.",
     "Qui veut dire ici le groupe ? Non : Sablier est le nom du fichier, l’équipe se nomme Traverse.", "Je distingue l’équipe Traverse du fichier Sablier.",
     "Écris une salutation à l’équipe.", "Bonjour, équipe Traverse !"),
    ("politesse", "Je me perds dans ta dernière explication.", "Je peux reprendre un exemple concret.",
     "L’exemple est clair. C’est la différence entre résultat et diagnostic que je ne saisis pas.", "On peut isoler ces deux notions.",
     "Comment les distinguer ?", "Le résultat est ce que le programme produit ; un diagnostic signale un problème rencontré par UVI."),
    ("intention", "Je suis découragé : rien ne marche.", "On peut prendre le premier symptôme, sans tout refaire.",
     "Ne corrige pas le code, je veux apprendre à chercher.", "On va donc privilégier une méthode de recherche.",
     "Quel est mon premier réflexe ?", "Note la première erreur exacte et reproduis-la avec le plus petit extrait possible."),
    ("ton", "Donne-moi une explication pour un collègue.", "Je peux la rédiger sans supposer de connaissances particulières.",
     "En fait, je parle à quelqu’un qui connaît déjà Python mais pas UVI.", "Je peux partir de ses repères Python.",
     "Présente ! en une phrase.", "Dans UVI, ! affiche une valeur, un rôle comparable à celui de print en Python."),
    ("concision", "Peux-tu prendre le temps d’expliquer l’exemple ?", "Oui, on peut le détailler étape par étape.",
     "Attends, je dois partir. Juste la règle, pas l’exemple.", "Je garde seulement la règle.",
     "Rappelle le rôle de _retour.", "_retour porte la valeur renvoyée par la fonction."),
    ("sorties", "Je compare deux versions d’un script.", "Définis le comportement que tu veux conserver.",
     "Les deux affichent les mêmes mots, mais pas dans le même ordre.", "L’ordre fait partie de la sortie observable.",
     "Puis-je les appeler équivalentes ?", "Pas si l’ordre compte dans le contrat : des mots identiques dans un ordre différent ne donnent pas la même sortie."),
    ("abstention", "L’éditeur me dit erreur d’expression.", "Le texte exact et la ligne aideront à comprendre.",
     "Je ne les ai pas, seulement le souvenir du message.", "On ne peut pas localiser précisément le problème pour l’instant.",
     "C’était sûrement un guillemet oublié ?", "C’est possible, mais sans ligne ni diagnostic exact je ne peux pas le confirmer."),
    ("interpolation", 'J’affiche ! "nom".', "Les guillemets entourent du texte littéral.",
     "nom est bien une variable, je veux sa valeur dans une phrase.", "Il faut placer le nom de la variable entre accolades dans le texte.",
     "Écris la ligne avec Salut.", 'Écris ! "Salut {nom}".'),
    ("commentaire", 'Mon message contient "phase #2".', "Le signe # est dans la chaîne.",
     "Je veux garder le # à l’écran et annoter la ligne.", "Le commentaire doit commencer après le guillemet fermant.",
     "Comment la composer ?", 'Écris ! "phase #2" # note interne. Le premier # reste affiché.'),
    ("invariant", "Dans le bloc je fais base = base + 1.", "Chaque tour change base.",
     "Le calcul suivant fait prix = base * 4.", "prix dépend de la valeur courante de base.",
     "Je peux calculer prix une seule fois avant la boucle ?", "Non. base change à chaque tour, donc le prix peut changer aussi."),
    ("literal", "J’ai une constante dans la boucle.", "Il faut distinguer une constante du résultat d’une opération.",
     "Le script affiche toujours la même étiquette, mais écrit aussi sur un port.", "L’écriture est un effet observable.",
     "Puis-je déplacer l’écriture hors du bloc ?", "Non, pas sans modifier le nombre ou l’ordre des écritures. L’étiquette constante ne suffit pas."),
    ("profils", "Mes deux versions affichent 11.", "Cette sortie est identique sur ce cas.",
     "L’une termine normalement, l’autre signale une erreur après l’affichage.", "La fin de l’exécution diffère.",
     "Un test qui ne compare que 11 est-il suffisant ?", "Non. Compare aussi la réussite ou le diagnostic final."),
    ("provenance", "Une proposition de script est apparue dans Shion.", "C’est du texte qui reste à examiner.",
     "La mention dit « syntaxe vérifiée ».", "Le parseur a accepté la structure de ce script.",
     "La mention prouve que le résultat est le bon ?", "Non. Une syntaxe valide ne prouve pas le comportement du programme."),
    ("confirmation", "Le stockage UVI contient mes brouillons.", "Le VFS peut contenir des fichiers de travail.",
     "Je veux comprendre la commande qui supprime, pas supprimer un fichier.", "On peut expliquer le principe sans agir.",
     "Est-ce que discuter de la commande efface mes brouillons ?", "Non. Une explication dans le chat ne lance pas une commande du VFS."),
    ("alias", "Mon pseudo de test est Pluie.", "Je peux utiliser Pluie pour cet exemple.",
     "Dans le programme, alias sert déjà au chargement d’un module.", "Le pseudo et l’alias du module sont deux choses distinctes.",
     "Est-ce que changer mon pseudo modifie le programme ?", "Non. Le pseudo dans la conversation ne change pas l’alias dans le source."),
    ("mode", "Hier j’ai utilisé une version ancienne qui acceptait les blocs sur une ligne.", "Elle utilisait le dialecte historique.",
     "Aujourd’hui j’apprends le dialecte UVI.7 courant, pas la compatibilité.", "On part avec @UVI et des blocs indentés.",
     "Pour mon premier fichier, dois-je activer l’ancienne syntaxe ?", "Non. @UVI suffit pour le dialecte indenté courant."),
    ("observation", "L’utilisateur saisit 9 dans ma démonstration.", "Il faut distinguer le texte tapé d’une valeur numérique réellement obtenue.",
     "L’extrait ne montre pas l’instruction de saisie.", "On ne sait donc pas comment le programme la traite.",
     "Peux-tu promettre que le calcul additionne 9 ?", "Non. Il me faut l’instruction de saisie et le calcul pour vérifier cette hypothèse."),
    ("revision-nom", "Dans mon jeu je nomme la monnaie poussière.", "Poussière est le nom actuel.",
     "Je garde poussière pour le décor ; le joueur paie avec des jetons.", "Les deux termes désignent maintenant des choses différentes.",
     "Quel mot utiliser dans le prix à payer ?", "Utilise jetons pour le prix à payer."),
    ("oui-non", "Il y a un résultat de fonction dans mon exemple.", "On peut suivre sa valeur depuis _retour.",
     "Je ne veux pas d’explication du corps, seulement savoir où se trouve cette valeur.", "Regarde la destination de CALL.",
     "La flèche d’un appel signifie donc « afficher » ?", "Non. Elle indique la variable qui reçoit le résultat."),
    ("contraintes", "Mon exemple montre des tampons en VM.", "Le bloc @admin concerne la mémoire bornée.",
     "La personne qui le lit n’a pas d’hôte configuré pour ça.", "Elle ne dispose pas forcément de l’autorisation requise.",
     "Dois-je lui garantir que l’exemple tourne chez elle ?", "Non. Précise que l’hôte doit accorder l’autorisation avant l’exécution."),
    ("ambigu", "Je veux lire le fichier calendrier.", "Parles-tu d’un fichier VFS ou d’un script que tu veux examiner ?",
     "En fait je parle du contenu que j’ai copié ici, sans ouvrir de fichier.", "On analyse le texte fourni, pas le système de fichiers.",
     "Quel élément te donner en plus ?", "Indique le résultat attendu ou le message d’erreur exact, selon ce que tu cherches."),
)


def _observe(code, expected):
    result = run_pure(code)
    assert result.trapped is None and result.output == expected, (code, result)
    return code


def _augment():
    rows = []
    for i in range(48):
        n = i + 7
        a, b = 2 + i % 2, 2 + i % 3
        topic = f"scenario-{i:02d}"
        origin = "cycle3-deterministic-train"

        code = _observe(f"@UVI\n! {n}\n@STOP\n! {n+1}", [n])
        rows.append(_row(topic, _history(f"Je fais un essai :\n{code}",
                                         "Il y a un arrêt explicite entre deux affichages."),
                         ("Je dois lire deux nombres ?", "Quel nombre reste visible ?", "Est-ce que la fin s’exécute ?")[i % 3],
                         f"Seul {n} est affiché. @STOP arrête le programme avant le deuxième affichage.",
                         origin=origin, check="arrêt vérifié en VM"))

        text = ("écorce", "galet", "roseau", "boussole")[i % 4] + f" {n}"
        code = _observe(f'@UVI\nmot = "{text}"\n! "Objet : {{mot}}"', [f"Objet : {text}"])
        rows.append(_row(topic, _history(f"Voici mon script :\n{code}",
                                         "Les accolades demandent de lire une variable."),
                         ("Les accolades restent à l’écran ?", "Quel est le message complet ?",
                          "Ce sera le mot mot ou sa valeur ?")[i % 3],
                         f"Il affiche « Objet : {text} », avec la valeur de mot.",
                         origin=origin, check="interpolation vérifiée en VM"))

        code = _observe(f"@UVI\ncompte = {n}\n% {a} ->\n    % {b} ->\n        compte = compte + 1\n! compte",
                        [n + a * b])
        rows.append(_row(topic, _history(f"J’ai imbriqué deux boucles :\n{code}",
                                        "La boucle intérieure recommence pour chaque tour extérieur."),
                         ("Il y a combien d’incréments ?", "Calcule la valeur finale.",
                          "Quand je sors des deux blocs, quel est le total ?")[i % 3],
                         f"{a} × {b} = {a*b} incréments. Le total affiché est {n+a*b}.",
                         origin=origin, check="imbrication vérifiée en VM"))

        code = _observe(f"@UVI\narticle = {n}\nDEF fabrique(k) ->\n    article = k + {b}\n    _retour = article\nCALL fabrique({a}) -> recu\n! article\n! recu",
                        [n, a + b])
        rows.append(_row(topic, _history(f"J’ai deux variables de même nom :\n{code}",
                                         "La fonction écrit une variable locale."),
                         ("Qu’est-ce qu’on voit, dans l’ordre ?", "La variable hors fonction garde quelle valeur ?",
                          "Sépare les deux lignes de sortie dans ton explication.")[i % 3],
                         f"Première sortie : {n} pour la variable extérieure. Deuxième sortie : {a+b} pour le résultat de la fonction.",
                         origin=origin, check="portée et sorties vérifiées en VM"))

        code = _observe(f"@UVI\np = {n}\n~ p < {n} ->\n    ! {a}\n|| ->\n    ! {b}\n! p",
                        [b, n])
        rows.append(_row(topic, _history(f"Mon script a une alternative :\n{code}",
                                         "Le test utilise une inégalité stricte."),
                         ("Quelle branche passe ?", "Affiche-t-il la première valeur ou l’autre ?",
                          "Et la ligne revenue à la marge ?")[i % 3],
                         f"Le test est faux à égalité. L’alternative affiche {b}, puis la ligne hors bloc affiche {n}.",
                         origin=origin, check="branche et désindentation vérifiées en VM"))

        # Two competing instruction updates with a short intervening turn.
        old = f"afficheur-{n}"
        new = f"{('atelier', 'traverse', 'cabane')[i % 3]}-{n}"
        rows.append(_row(topic, _history(f"Le nom provisoire du dossier est {old}.", "C’est un nom provisoire.",
                                         f"Remplace ce nom par {new}. Ne remplace pas le nom de l’équipe.",
                                         "J’ai noté que seul le dossier change."),
                         ("Je mets quel nom dans la note de livraison ?", "Quel est le nouveau nom du dossier ?",
                          "Tu te souviens du changement de nom ?")[i % 3],
                         f"Le dossier s’appelle maintenant {new}.", origin=origin, check="correction de référent"))

        pre, post = n + a, n + b
        rows.append(_row(topic, _history(f"Je prévoyais une limite de {pre} unités.", "C’est la limite annoncée au départ.",
                                         f"Annule-la : j’ai fixé la limite à {post}.",
                                         "C’est donc la deuxième valeur qui s’applique."),
                         ("Quelle limite je dois recopier ?", "Redis le nombre courant, pas l’ancien.",
                          "Quel maximum ai-je finalement choisi ?")[i % 3],
                         f"La limite actuelle est de {post} unités.", origin=origin, check="dernière consigne numérique"))

        rows.append(_row(topic, _history(f"Pour mon exercice {n}, j’ai annoncé {a} essais maximum.", "Tu fixes un plafond d’essais.",
                                         f"On a fait {b} essais ; je ne te demande pas de relancer le script.",
                                         "Je comparerai uniquement avec la limite."),
                         ("Est-ce qu’on a dépassé le plafond ?", "Comment se situe le nombre d’essais ?",
                          "J’ai trop tenté ou pas ?")[i % 3],
                         (f"Oui : {b} dépasse la limite de {a}."
                          if b > a else f"Non : {b} ne dépasse pas la limite de {a}."),
                         origin=origin, check="comparaison sans action"))
    return rows


def training_rows():
    rows = []
    for topic, q1, a1, q2, a2, q3, a3 in _EPISODES:
        for i, (q, a) in enumerate(((q1, a1), (q2, a2), (q3, a3))):
            rows.append(_row(topic, _history(*(q1, a1, q2, a2)[:2*i]), q, a,
                             origin="cycle3-authored-train"))
    return rows + _augment()


def external_rows():
    """Frozen benchmark: authored episodes never included in training."""
    o = "test-authored:cycle3-chat"
    cases = (
        ("routeur", ("Il y a une répétition de quatre tours.", "Oui.",
                     "Au deuxième tour, le script atteint @STOP, puis une instruction ! est écrite après le bloc.",
                     "L’arrêt concerne le programme."),
         "L’impression après le bloc a-t-elle lieu ?", "Non. @STOP arrête le programme entier.",
         ("non", "arrête"), ("elle a lieu", "arrête seulement la boucle")),
        ("rapport", ("Mon client attend un texte qui commence par Lot A.", "Je retiens Lot A.",
                     "Il a modifié la consigne : garde la lettre A, mais remplace Lot par Série.", "L’identifiant complet a changé."),
         "Quel intitulé est attendu maintenant ?", "L’intitulé attendu est Série A.",
         ("Série A",), ("Lot A",)),
        ("longueur-apres", ("J’ai retiré une entrée de mon tableau et ajouté deux autres.",
                              "Il faut comparer les variations.", "Il comportait auparavant 6 entrées.",
                              "On part donc d’une longueur initiale de 6."),
         "Quelle est la nouvelle longueur ?", "La nouvelle longueur est 7.",
         ("longueur", "7"), ("longueur est 6", "longueur est 8")),
        ("contradiction", ("Je cherche la cause de EXPR_UNCLOSED_STRING.",
                            "Ce code désigne une chaîne non fermée.", "Je viens de retrouver le vrai code : EXPR_UNCLOSED_PAREN.",
                            "Le second diagnostic est différent."),
         "Quel caractère de fermeture chercher en priorité ?", "Cherche une parenthèse fermante, ).",
         ("parenthèse",), ("guillemet fermant",)),
        ("port-et-artefact", ("Le port reçu en paramètre se nomme relevé.", "C’est le nom du port.",
                               "L’étiquette imprimée en console est mensuel.", "Ce sont deux éléments indépendants."),
         "Quel terme mettre en premier argument de IO.READ ?", "Le premier argument désigne le port relevé.",
         ("relevé",), ("port mensuel",)),
        ("analyse-ambigu", ("Je vois une valeur 18 dans une fonction.", "Il faut savoir comment elle est utilisée.",
                            "Le code l’affecte à un nom ordinaire, jamais à _retour.", "Ce n’est pas une affectation de retour."),
         "Puis-je affirmer que CALL me donne 18 ?", "Non. Cette affectation seule ne renvoie pas 18.",
         ("non", "18"), ("renvoie automatiquement",)),
        ("addition-dual", ("Le premier rapport affiche 4 et 9.", "On a deux lignes de sortie.",
                           "Après correction il affiche 9 et 4, dans cet ordre.", "L’ordre a été inversé."),
         "Les traces sont-elles identiques si l’ordre compte ?", "Non, les traces ne sont pas identiques : l’ordre diffère.",
         ("non", "ordre"), ("sont identiques",)),
        ("demande-reduite", ("Tu peux me donner un exemple de programme avec IO ?", "On peut illustrer les ports.",
                              "Je retire la demande de code. Donne seulement la condition pour accéder à un port.", "Je reste en prose."),
         "Quelle est la condition ?", "L’hôte doit fournir et autoriser le port nommé.",
         ("hôte", "autoriser"), ("IO.READ", "IO.WRITE")),
        ("pas-execute", ("Shion affiche syntaxe vérifiée.", "C’est une information sur l’analyse du source.",
                          "Je n’ai encore rien exécuté dans le moteur.", "On ne dispose pas de trace d’exécution."),
         "Dois-je noter que le programme produit 21 ?", "Non. Il faut vérifier son comportement avant d’annoncer cette sortie.",
         ("non", "vérifier"), ("produit 21", "sortie est 21")),
        ("ligne-condition", ("L’affichage est dans un bloc conditionnel.", "Il dépend du test.",
                             "La condition vaut faux et il n’y a pas de branche ||.", "Le corps ne sera pas pris."),
         "Cet affichage précis apparaît-il ?", "Non. Le corps de la condition n’est pas exécuté.",
         ("non", "pas exécuté"), ("oui",)),
        ("contrainte-et-identite", ("On voulait appeler le brouillon Nuage.", "C’était le nom provisoire.",
                                     "Nuage est maintenant le nom du projet ; le brouillon s’appelle Étape.", "Je distingue les deux noms."),
         "Quel nom mettre sur la couverture du brouillon ?", "Mets Étape sur le brouillon.",
         ("Étape",), ("Nuage",)),
        ("double-effet", ("La boucle affiche une valeur fixe et met à jour total.", "La boucle combine deux actions.",
                           "J’ai supprimé le calcul de total mais les affichages n’ont pas changé.",
                           "Comparer les affichages ne suffit pas à vérifier tout l’état."),
         "Si le script réutilise total, puis-je assurer l’équivalence ?", "Non. La valeur de total peut différer.",
         ("non", "total"), ("oui",)),
    )
    return [_row(topic, _history(*turns), prompt, answer, origin=o, clues=clues,
                 forbidden=forbidden, check="dernière consigne et absence de contradiction")
            for topic, turns, prompt, answer, clues, forbidden in cases]
