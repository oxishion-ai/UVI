"""Dialogues français rédigés pour Shion, sans modèle ni service tiers."""
from .data import make_prompt, run_pure

# Each episode is kept together; alternate prompts share their episode group.
_LESSONS = (
    ("marge", "Mon programme v7 commence par @UVI.", "C'est l’en-tête du fichier.",
     "Je dois mettre quoi juste sous l’en-tête ?", "Écris ta première instruction. Par exemple : ! \"Bonjour\".",
     "Et le parseur lui donne quel numéro ?", "Ligne 1 : @UVI ne compte pas dans les lignes logiques."),
    ("hello", "Je viens de créer un fichier vide.", "Commençons par le programme le plus court.",
     "Que dois-je taper d’abord ?", "Tape @UVI seul sur la première ligne.",
     "Et si je veux voir Coucou dans la console ?", 'À la ligne suivante, écris ! "Coucou".'),
    ("retrait", "Il y a déjà quatre espaces sous mon ~.", "C’est le premier niveau du bloc.",
     "Je mets une boucle juste là. Où commence son corps ?", "Ajoute quatre espaces : son corps commence à huit espaces de la marge.",
     "Le prochain affichage doit sortir des deux blocs.", "Alors reviens à la marge, sans aucun espace initial."),
    ("alternative", "J’ai un ~ dans un autre ~.", "Chaque condition a son propre niveau d’indentation.",
     "Mon sinon concerne la condition interne, où je le place ?", "Aligne || -> sur le ~ interne, pas sur le ~ extérieur.",
     "Et son contenu ?", "Ajoute quatre espaces sous ce || ->."),
    ("minimum", "Mon retrait fait deux espaces.", "UVI.7 demande quatre espaces par niveau.",
     "Puis-je remplacer les deux par une tabulation ?", "Non. Utilise quatre espaces, sans tabulation.",
     "Pourquoi ça ne se voit pas toujours ?", "Les éditeurs peuvent afficher les tabulations comme des espaces. Active l’affichage des caractères invisibles."),
    ("comparaison", "J’utilise score = 10 pour saisir une valeur.", "Oui, = fait une affectation.",
     "Pour demander si score vaut 10, j’écris pareil ?", "Non : utilise score == 10 pour tester l’égalité.",
     "Et s’il doit être différent ?", "Écris score != 10."),
    ("borne", "Je veux accepter un stock de 5 ou plus.", "Le seuil 5 doit être inclus.",
     "Je mets stock > 5 ?", "Utilise stock >= 5 : le signe > seul exclut 5.",
     "Quels cas je teste ?", "Teste 4, 5 et 6 : juste en dessous, exactement au seuil, puis au-dessus."),
    ("repetition", "Je veux exactement six affichages.", "Choisis une boucle à nombre de tours fixe.",
     "Quel symbole je tape ?", "Écris % 6 ->, puis indente l’affichage de quatre espaces.",
     "Si finalement je ne connais pas d’avance le nombre de tours ?", "Utilise %% suivi d’une condition et assure-toi qu’elle peut devenir fausse."),
    ("blocage", "Mon compteur part de 4 et mon test est reste > 0.", "Le test est vrai au départ.",
     "Le programme ne s’arrête pas. Pourquoi ?", "Si reste ne diminue jamais, la condition reste vraie. Vérifie la mise à jour dans la boucle.",
     "Que vaut reste juste après le premier tour si je soustrais 1 ?", "Il vaut 3 après ce premier tour."),
    ("accumulation", "Je veux additionner plusieurs notes.", "Prépare une variable somme à zéro.",
     "Est-ce que je remets somme à zéro à chaque tour ?", "Non. Initialise somme avant la boucle et ajoute seulement la note courante à chaque tour.",
     "Et j’affiche quand ?", "Après la boucle si tu veux uniquement le total final."),
    ("fonction", "J’ai une fonction DEF carre(n) ->.", "Son paramètre n reçoit la valeur donnée à l’appel.",
     "Comment donner le résultat sans affichage ?", "Affecte le résultat à _retour dans le corps de la fonction.",
     "Comment le stocker chez celui qui appelle ?", "Écris CALL carre(7) -> resultat ; le résultat de la fonction est stocké dans resultat."),
    ("routine", "J’ai une action qui doit modifier compteur.", "Une routine peut agir dans la mémoire courante.",
     "Si je préfère une fonction, compteur sera modifié dehors ?", "Une affectation ordinaire dans une fonction est locale. Récupère le résultat via _retour et CALL.",
     "Comment déclencher ma routine avancer ?", "Écris *avancer sans flèche pour appeler cette routine."),
    ("retour", "J’ai mis _retour = 12 au milieu de mon DEF.", "La valeur de retour prend alors 12.",
     "La ligne suivante ne sera donc jamais exécutée ?", "Si, elle peut être exécutée. _retour affecte une valeur et n’interrompt pas la fonction.",
     "Si la fin fait _retour = 19 ?", "La fonction renvoie 19 si cette deuxième affectation est exécutée."),
    ("tableau", "Mon tableau a quatre éléments.", "Sa longueur est 4.",
     "D’où part son premier indice ?", "Il part de 0 ; les indices usuels sont 0, 1, 2 et 3.",
     "Donc lire l’indice 4 serait valide ?", "Non. Le dernier indice est 3, soit la longueur moins un."),
    ("ajout", "Je veux changer le deuxième article dans panier.", "Son indice est 1.",
     "Je dois utiliser TAB.PUSH ?", "Non. TAB.SET panier -> 1 -> valeur remplace le deuxième article sans allonger le tableau.",
     "Et pour ajouter un article à la fin ?", "Utilise TAB.PUSH panier -> valeur."),
    ("lecture", "TAB.GET panier -> 0 -> article est dans mon script.", "Cette ligne lit le premier élément.",
     "Il est affiché directement ?", "Non. La valeur est rangée dans article. Affiche-la ensuite avec ! article.",
     "Changer article remplacera l’élément du tableau ?", "Ce n’est pas une écriture dans le tableau. Utilise TAB.SET pour remplacer une entrée."),
    ("module", 'J’ai écrit MODULE "std:text" -> txt.', "txt est l’alias du module chargé.",
     "Comment je désigne une fonction de ce module ?", "Écris CALL txt::NOM(...) ; :: sépare l’alias du nom de fonction.",
     "Le nom txt doit correspondre au nom du module ?", "Non. C’est l’alias choisi sur la ligne MODULE."),
    ("publiques", "J’ai une fonction privée dans mon module.", "Elle n’est pas accessible à l’appelant par défaut.",
     "Quelle instruction la rend publique ?", "Marque son nom avec EXPORT dans le module.",
     "Dois-je exporter chaque variable interne ?", "Non. Garde internes les variables dont les appelants n’ont pas besoin."),
    ("entree", "J’ai écrit ? prenom et rien ne se passe.", "L’instruction attend une saisie pour continuer.",
     "Dans l’éditeur, qu’est-ce que j’attends ?", "Attends que le champ de saisie soit actif, puis tape ton prénom et valide.",
     "Si je veux juste dire Bonjour sans attendre ?", 'Supprime la saisie et utilise ! "Bonjour".'),
    ("port", "Mon programme doit écrire dans un port nommé journal.", "IO.WRITE s’adresse à un port texte de l’hôte.",
     "Le port est créé si son nom apparaît dans mon script ?", "Non. L’hôte doit fournir et autoriser ce port nommé.",
     "Cela veut dire que j’ai accès au système de fichiers ?", "Non. Un port texte autorisé ne donne pas en lui-même d’accès au système de fichiers."),
    ("tampon", "Je travaille avec un tampon de 4 octets.", "Un tampon @admin est borné.",
     "Je peux utiliser l’offset 4 ?", "Non. Les offsets valides d’un octet vont de 0 à 3 pour ce tampon.",
     "C’est comparable à une adresse native ?", "Non. Un offset indique une position dans le tampon, pas une adresse native."),
    ("autorisation", "J’ai ajouté @admin à un exemple.", "Ce bloc s’exécute dans la VM sous conditions.",
     "Le fait de le taper donne l’autorisation ?", "Non. Il faut une permission explicite de l’hôte.",
     "Le tampon reste après mon bloc ?", "Non. Les tampons du bloc sont libérés à sa sortie."),
    ("migration", "Mon vieux fichier met le contenu d’un bloc sur la même ligne.", "C’est une forme historique.",
     "Je veux d’abord voir si la migration passe, sans sauvegarder.", "Lance python -m scripts.migrate_uvi programme.uvi --check.",
     "Et ensuite je veux garder le fichier de départ.", "Avec le migrateur, utilise -o copie.uvi pour écrire une copie et préserver l’original."),
    ("mesure", "Je pense avoir rendu mon script plus rapide.", "Comparer les résultats reste la première étape.",
     "Deux sorties identiques suffisent à prouver la vitesse ?", "Non. Il faut ensuite mesurer le temps ou les instructions selon le critère annoncé.",
     "Et si je n’ai testé qu’un exemple ?", "Limite la conclusion à ce cas. Essaie plusieurs entrées avant de généraliser."),
    ("lecture-seule", "Je te montre un extrait de mon projet.", "Je peux commenter le texte que tu fournis.",
     "Tu as donc déjà ouvert mon dossier ?", "Non. Voir un extrait ne me donne pas accès à tes fichiers.",
     "Peux-tu aider si je colle l’erreur ?", "Oui. Colle le message complet et les lignes du script proches du diagnostic."),
    ("precision", "J’ai un problème, mais pas de script sous la main.", "On peut déjà préciser les symptômes.",
     "Le programme s’arrête sans expliquer pourquoi.", "Copie le dernier message, indique l’action faite juste avant et le résultat attendu.",
     "Je t’envoie juste une capture du résultat ?", "C’est utile, mais joins le texte exact du diagnostic et un petit extrait si possible."),
    ("pause", "Je lis le cours sur les conditions.", "Tu peux t’exercer avec un seuil simple.",
     "Laisse-moi chercher avant de me donner le code.", "D’accord. Commence par identifier la valeur à comparer et le cas qui doit réussir.",
     "Donne seulement un indice supplémentaire.", "Teste aussi la valeur exactement égale au seuil ; elle distingue souvent > de >=."),
    ("accueil", "Bonsoir, je viens essayer Shion.", "Bonsoir ! Tu veux découvrir UVI ou discuter d’un script ?",
     "Je ne suis pas pressé, je débute.", "On peut avancer pas à pas. Commence par afficher un texte, puis change une seule chose à la fois.",
     "Merci, ça me va.", "Avec plaisir. Essaie une première ligne d’affichage, et dis-moi ce que tu observes."),
    ("revision", "Je préfère une réponse courte.", "D’accord, je vais rester concis.",
     "Résume la boucle %.", "Elle répète le bloc un nombre fixé de fois.",
     "La même chose pour %% ?", "Elle répète le bloc tant que sa condition est vraie."),
    ("diagnostic", "Mon éditeur met en surbrillance la troisième ligne du fichier.", "La ligne de l’éditeur est physique.",
     "Le parseur annonce ligne 2 ; lequel a raison ?", "Les deux peuvent avoir raison : le parseur ne compte pas l’en-tête @UVI.",
     "Et la colonne ?", "La colonne est comptée à partir de 1 et aide à repérer le caractère visé."),
)


def _row(topic, origin, history, question, answer, clues=(), *, check="réponse de référence"):
    row = dict(task="chat", group=f"{origin}:{topic}", origin=origin, topic=topic,
               prompt=make_prompt("chat", question, history), answer=answer,
               turns=len(history) + 1, check=check)
    if clues:
        row["clues"] = list(clues)
    return row


def training_rows():
    """Train-only dialogue, with separately identified deterministic augmentations."""
    result = []
    for topic, q1, a1, q2, a2, q3, a3 in _LESSONS:
        for i, (q, a) in enumerate(((q1, a1), (q2, a2), (q3, a3))):
            history = (("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2))[:2 * i]
            result.append(_row(topic, "cycle2-authored-train", history, q, a))
    return result + _deterministic_rows()


# Independently authored scenarios; do not generate these from the lessons.
_REGRESSION = (
    ("correction-projet", "Appelle mon projet Pirogue.", "D’accord, Pirogue.",
     "Finalement, son nom est Lagune, pas Pirogue.", "Je retiens Lagune.",
     "Quel nom écrirais-tu en tête du README ?", "J’écrirais Lagune.", ("Lagune",), "tenir compte de la correction récente"),
    ("nouveau-seuil", "Le seuil était 8 et devait être exclu.", "On utilisait > 8.",
     "On a déplacé le seuil à 11 et il doit maintenant être inclus.", "Il faut inclure exactement 11.",
     "Quelle comparaison écris-tu pour note ?", "Écris note >= 11.", (">= 11",), "changer à la fois opérateur et seuil"),
    ("pluriel-indices", "Mon tableau contenait 8 couleurs.", "Le dernier indice était 7.",
     "J’en ai ajouté une avec TAB.PUSH.", "Il a maintenant 9 éléments.",
     "Quel indice faut-il lire pour cette dernière couleur ?", "Lis l’indice 8.", ("indice 8",), "recalculer après modification"),
    ("autre-format", "Donne-moi la commande et une explication pour migrer.", "Je peux fournir les deux.",
     "En fait, juste la commande de vérification. Le fichier est bateau.uvi.", "Je n’ajoute pas de commande d’écriture.",
     "Tu la recopies ?", "python -m scripts.migrate_uvi bateau.uvi --check", ("migrate_uvi bateau.uvi --check",), "tenir compte du format et du nom"),
    ("enfant-exterieur", "Mon affichage est dans un DEF qui contient une condition.", "C’est deux niveaux de bloc.",
     "Je le veux toujours dans le DEF mais après la condition.", "Il faut sortir d’un seul niveau.",
     "Combien d’espaces devant cette ligne ?", "Quatre espaces, pour rester dans le DEF.", ("quatre", "DEF"), "résoudre le niveau relatif"),
    ("type-etape", "J’appelle la fonction prix avec CALL prix(7) -> ticket.", "ticket reçoit la valeur renvoyée.",
     "La fonction ne fait qu’affecter _retour.", "Elle n’affiche rien par elle-même.",
     "Comment voir ce résultat dans la console ?", "Écris ! ticket après l’appel.", ("! ticket",), "réutiliser la destination nommée"),
    ("absence-sortie", "L’hôte m’a fourni un port en lecture seule.", "Tu peux lire depuis ce port.",
     "Ce port s’appelle carnets.", "Le nom du port n’en change pas les permissions.",
     "Est-ce que IO.WRITE vers carnets va passer ?", "Non. carnets est en lecture seule.", ("non", "lecture seule"), "reconnaître la permission restreinte"),
    ("aucun-tampon", "J’ai quitté le bloc @admin qui avait créé zone.", "Le tampon a été libéré.",
     "Je n’ai rien réalloué ensuite.", "Il n’y a pas de nouveau tampon zone.",
     "Puis-je lire son premier octet dans le bloc suivant ?", "Non. Le tampon zone a été libéré à la sortie du premier bloc.", ("non", "libéré"), "lier portée et durée de vie"),
    ("sortie-courte", "Commence par expliquer les tableaux en détail.", "Je peux te guider sur les opérations courantes.",
     "Changeons : dis-moi seulement comment ajouter 42 à nombres.", "Je vais donner une seule instruction.",
     "Qu’est-ce que je tape ?", "TAB.PUSH nombres -> 42", ("TAB.PUSH nombres -> 42",), "suivre le dernier objectif"),
    ("doute-infini", "Je décrémente reste si une condition interne est vraie.", "Certains tours peuvent ne pas décrémenter reste.",
     "La condition interne est toujours fausse sur mon cas.", "Il faut regarder ce qui fait réellement avancer la boucle.",
     "Le simple fait d’avoir une décrémentation suffit-il ?", "Non. Si elle ne s’exécute jamais, reste ne change pas.", ("non", "reste ne change pas"), "distinguer présence et exécution"),
    ("sigle", "Dans le manuel, UVI.7 a un en-tête unique.", "Oui, @UVI suffit.",
     "Le fichier ne contient qu’un affichage juste en dessous.", "C’est sa première instruction.",
     "Quel couple ligne physique et ligne logique lui correspond ?", "Ligne physique 2, ligne logique 1.", ("physique 2", "logique 1"), "distinguer les deux repères"),
    ("role-hote", "Je veux exécuter dans une appli sans interface graphique.", "Le moteur UVI peut utiliser un hôte sans interface graphique.",
     "Je ne veux pas importer Tkinter.", "Les dépendances graphiques ne sont pas nécessaires au moteur.",
     "Qu’est-ce qui fournit alors les services au moteur ?", "L’hôte, via son contrat, fournit les services au moteur.", ("hôte", "contrat"), "respecter le découplage"),
)


def external_rows():
    """Regression suite only; never merge these rows into training."""
    return [
        _row(topic, "test-authored:cycle2-chat", (("user", q1), ("assistant", a1),
             ("user", q2), ("assistant", a2)), q3, a3, clues, check=check)
        for topic, q1, a1, q2, a2, q3, a3, clues, check in _REGRESSION
    ]


def _deterministic_rows():
    """Deterministic first-party exercises; value shifts and topic variation."""
    rows = []
    for i in range(45):
        n = i + 3
        scenario = f"augment-{i:02d}"
        subject = ("un carnet", "une règle", "une plante")[i % 3]
        variable = ("duree", "solde", "points", "distance", "volume")[i % 5]
        offset = 2 + i % 7
        output_ask = (
            "Que lit-on dans la console après ces lignes ?", "Peux-tu prédire le dernier affichage ?",
            "Ça donne combien à l’écran, finalement ?", "Quel nombre ce programme envoie-t-il à la console ?",
            "Redis-moi simplement la valeur affichée.",
        )[i % 5]

        code = f"@UVI\n{variable} = {n}\n{variable} = {variable} - {offset}\n! {variable}"
        observed = run_pure(code)
        assert observed.trapped is None and observed.output == [n - offset]
        turns = (("user", f"Je t’envoie ce script :\n{code}"),
                 ("assistant", f"Il réaffecte {variable} avant de l’afficher."))
        rows.append(_row(scenario, "cycle2-deterministic-train", turns, output_ask,
                         f"Il affiche {n - offset} : {n} moins {offset}.",
                         check="sortie comparée à la VM"))

        text = f"lot {n}"
        alpha = (f"ancienne {subject} {n}", f"étiquette {n}")
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Le texte que je veux afficher est {alpha[0]}."),
                          ("assistant", "D’accord, ce sera le contenu de l’affichage."),
                          ("user", f"Annule ce texte. Prends plutôt {text}."),
                          ("assistant", "Je prends le texte corrigé.")),
                         ("Quelle instruction ?","Écris uniquement la ligne utile.","Montre la ligne d’affichage.")[i % 3],
                         f'! "{text}"', check="seule dernière valeur retenue"))
        assert run_pure(f'@UVI\n! "{text}"').output == [text]

        code = f"@UVI\n! {n} * {offset} + 1"
        changed = f"@UVI\n! {n} * ({offset} + 1)"
        old, new = run_pure(code), run_pure(changed)
        assert old.trapped is None and new.trapped is None
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Au départ j’ai ce programme :\n{code}"),
                          ("assistant", f"La multiplication est prioritaire, ce qui affiche {old.output[0]}."),
                          ("user", f"J’ai groupé {offset} + 1 entre parenthèses."),
                          ("assistant", "Le contenu des parenthèses est évalué en premier.")),
                         output_ask, f"La version modifiée affiche {new.output[0]}.",
                         check="avant et après comparés à la VM"))

        tab = ("inventaire", "chiffres", "valeurs", "jetons")[i % 4]
        code = f"@UVI\nTAB {tab} = {offset}, {n}\nTAB.GET {tab} -> 0 -> lu\n! lu"
        obs = run_pure(code)
        assert obs.trapped is None and obs.output == [offset]
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Je tente ceci :\n{code}"),
                          ("assistant", "TAB.GET lit une valeur à un indice précis.")),
                         ("Le premier nombre ressort-il ici ?", "Quel élément ai-je lu ?",
                          "Rappelle la valeur enregistrée dans lu.")[i % 3],
                         f"lu contient {offset}, à l’indice 0 de {tab}.",
                         check="index et sortie comparés à la VM"))

        loops = f"@UVI\nbase = {n}\n% {offset} ->\n    ! base"
        checked = run_pure(loops)
        assert checked.trapped is None and checked.output == [n] * offset
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Je lis cet exemple :\n{loops}"),
                          ("assistant", "Le signe % ouvre une boucle à nombre de tours fixe.")),
                         ("Combien de lignes sont imprimées ?", "Combien de fois le nombre est-il écrit ?",
                          "Ça s’affiche une ou plusieurs fois ?")[i % 3],
                         f"{n} est affiché {offset} fois.", check="fréquence comparée à la VM"))

        name = f"{('Noro', 'Malo', 'Zora', 'Sami', 'Dina')[i % 5]}-{n}"
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Tu peux me surnommer {name}."), ("assistant", "C’est noté."),
                          ("user", f"Pour aujourd’hui je révise : {subject}."),
                          ("assistant", "Tu peux commencer par une petite fiche de révision.")),
                         ("Quel surnom as-tu noté avant ma révision ?", "Rappelle-moi le surnom, pas le sujet.",
                          "Quand tu m’as dit « c’est noté », de quel surnom parlais-tu ?")[i % 3],
                         f"Le surnom que tu m’as donné est {name}.", check="rappel après un détour"))

        a, b = 2 * n, 3 * n
        code = f"@UVI\n{variable} = {a}\n! {variable}\n{variable} = {b}\n! {variable}"
        seen = run_pure(code)
        assert seen.trapped is None and seen.output == [a, b]
        rows.append(_row(scenario, "cycle2-deterministic-train",
                         (("user", f"Je montre ce programme :\n{code}"),
                          ("assistant", "Les deux affichages sont séparés par une affectation.")),
                         ("Les deux lignes affichent-elles pareil ?", "Donne-moi la chronologie des affichages.",
                          "Le second affichage modifie-t-il le premier ?")[i % 3],
                         f"La console affiche {a}, puis {b}. Le premier affichage ne change pas ensuite.",
                         check="ordre des sorties comparé à la VM"))
    return rows
