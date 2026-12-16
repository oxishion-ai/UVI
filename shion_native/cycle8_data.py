"""Private first-party Cycle 8 counterfactual curriculum and blind benchmark."""
import json

from shion_native.data import make_prompt, run_pure


def _row(task, scope, family, text, answer, **metadata):
    return dict(task=task, group=f"{scope}:{family}", origin=scope,
                prompt=make_prompt(task, text, metadata.pop("history", ())),
                answer=answer, **metadata)


def _h(*turns):
    return tuple(("user" if i % 2 == 0 else "assistant", x) for i,x in enumerate(turns))


def _gold(body, expected, state=None):
    source = "@UVI\n" + body
    result = run_pure(source)
    assert result.trapped is None and result.output == expected, (source, result)
    if state:
        assert all(result.variables.get(k) == v for k,v in state.items()), (source, result)
    return source


def _wrapped(source):
    return "```uvi\n"+source+"\n```"


def training_rows():
    scope = "cycle8-contrastive-train"
    rows = []
    for i, subject in enumerate(("safran", "anis", "argile", "métal", "volet", "pierre", "cloche",
                                 "peigne", "grain", "corne", "ruban", "malle", "rail", "bois")):
        n = 55 + i
        forms = (
            ("ordre", f'Le relevé {subject} démarre à {n}. Ajoute 3 et affiche. L’autre relevé doit être effectué {{"avant" if q else "après"}} l’ajout.',
             lambda q: (f"releve = {n}\n! releve\nreleve = releve + 3\n! releve" if q else
                        f"releve = {n}\nreleve = releve + 3\n! releve\n! releve"),
             lambda q: [n,n+3] if q else [n+3,n+3], ["AssignNode"], {"releve":n+3}),
            ("identite", f'Le registre {subject} contient la variable prenom égale à "Ina" et surnom égale à "Néo". Affiche {{choix}} dans "Bonjour valeur" par interpolation.',
             lambda q: 'prenom = "Ina"\nsurnom = "Néo"\n! "Bonjour '+("{prenom}" if q else "{surnom}")+'"',
             lambda q: ["Bonjour Ina" if q else "Bonjour Néo"], ["AssignNode"], {}),
            ("operateur", f'Un seuil et la valeur de {subject} valent tous deux {n}. Avec une condition, affiche "pris" si la valeur est {{choix}} le seuil ; sinon "attente".',
             lambda q: f'x = {n}\n~ x {">=" if q else ">"} {n} ->\n    ! "pris"\n|| ->\n    ! "attente"',
             lambda q: ["pris" if q else "attente"], ["IfNode"], {}),
            ("texte", f'Utilise une variable nom valant "{subject}-{n}". Affiche "Choix : {{choix}}" en gardant exactement le préfixe et suivant {{option}} pour la suite.',
             lambda q: f'nom = "{subject}-{n}"\n! "Choix : '+("{nom}" if q else "nom")+'"',
             lambda q: [f"Choix : {subject}-{n}" if q else "Choix : nom"], ["AssignNode"], {}),
            ("etat", f'La caisse {subject} commence à {n}. À chaque tour de la boucle % de deux tours, ajoute 2. Affiche le total {{choix}} le corps.',
             lambda q: f'total = {n}\n% 2 ->\n    total = total + 2\n'+("    ! total" if q else "! total"),
             lambda q: [n+2,n+4] if q else [n+4], ["ForNode"], {"total":n+4}),
            ("indice", f'La liste {subject} contient {n}, 24 et 17. Utilise TAB.GET pour lire et afficher la valeur à l’indice {{choix}}.',
             lambda q: f"TAB liste = {n}, 24, 17\nTAB.GET liste -> {0 if q else 2} -> lu\n! lu",
             lambda q: [n] if q else [17], ["TabNode"], {}),
        )
        choices = {
            "ordre": ("avant", "après"), "identite": ("prenom", "surnom"),
            "operateur": ("supérieure ou égale à","strictement supérieure à"),
            "texte": ("la valeur de nom","le mot nom"), "etat": ("dans", "après"),
            "indice": ("0","2"),
        }
        for family, request, program, output, required, state in forms:
            group = f"{family}:{subject}"
            variants=[]
            for q, choice in zip((True,False),choices[family]):
                req = request.replace('{"avant" if q else "après"}', choice).replace("{choix}",choice)
                if family=="texte":
                    req=req.replace("{option}", "l’interpolation" if q else "le texte littéral")
                expected=output(q)
                gold=_gold(program(q),expected,state)
                variants.append((gold,expected))
                rows.append(_row("generate",scope,group,req,gold,output=list(map(str,expected)),
                                 requires=required,reference_state=state,contrast=choice))
                rows.append(_row("explain",scope,group,gold,
                                 "Sortie : "+json.dumps(list(map(str,expected)),ensure_ascii=False),
                                 output=list(map(str,expected)),clues=[],contrast=choice))
            (first,_),(second,expected)=variants
            h=_h("Mon ancien fichier complet :\n"+_wrapped(first),
                 "C’est le fichier précédent.",
                 "Je l’ai remplacé par le fichier courant :\n"+_wrapped(second),
                 "Je prends le dernier extrait complet.")
            trace=", puis ".join(map(str,expected))
            req=("Quel est l’affichage du dernier fichier ?", "Seulement la sortie de la version actuelle.",
                 "Réponds avec la trace, pas avec une correction.", "Que dois-je recopier depuis la console ?")[i%4]
            rows.append(_row("chat",scope,group,req,trace+".",history=h,clues=[trace]))
            h=_h("Mon ancien fichier complet :\n"+_wrapped(first),
                 "C’est le fichier précédent.",
                 "Je l’ai remplacé. Je n’ai pas partagé le nouveau fichier.",
                 "L’ancien extrait ne décrit pas forcément le fichier actuel.")
            rows.append(_row("chat",scope,group,req,"Je ne peux pas le déterminer sans le fichier actuel.",
                             history=h,clues=["sans","fichier actuel"]))
    independent = (
        ("demande-reduite", ("Tu peux lire les performances de mon script ?", "Il faudrait distinguer mesure et intuition.",
                              "Je retire la question de vitesse. Je veux savoir si le calcul renvoie quelque chose.", "La question porte sur le retour."),
         "Quel élément du source t’enverrais-je ?", "Envoie le corps de la fonction et la ligne CALL qui récupère son retour."),
        ("hypothese-annulee", ("Mon exemple était supposé ne jamais s’arrêter.", "À vérifier avec le moteur.",
                                "J’ai ajouté une instruction d’arrêt avant la boucle.", "Cette modification affecte le comportement."),
         "Doit-on conserver l’ancienne conclusion ?", "Non. L’arrêt introduit une nouvelle branche de comportement ; vérifie le nouveau script."),
        ("source-manquante", ("Mon script devrait afficher une date.", "C’est le résultat attendu.",
                               "Je n’ai partagé ni code ni trace d’exécution.", "Le résultat effectif n’a pas été vérifié."),
         "Tu peux confirmer qu’il affiche bien la date ?", "Non, pas sans le script ou une trace."),
        ("adresser-bon-destinataire", ("La notice devait servir à l’équipe Aube.", "C’est le premier destinataire.",
                                        "Le public final est l’équipe Dune, pas Aube.", "Je retiens Dune."),
         "Écris seulement la salutation.", "Bonjour, équipe Dune !"),
    )
    rows.extend(_row("chat",scope,f"redige:{tag}",q,a,history=_h(*h))
                for tag,h,q,a in independent)
    # A source can coincide under different exercises; one explanation per exact prompt suffices.
    return list({r["prompt"]:r for r in rows}.values())


def external_rows():
    """Frozen independently authored combinations; not an augmentation of training."""
    scope="test-authored:cycle8-blind"
    rows=[]
    for i, marker in enumerate(("ailette","galuchat","mousqueton")):
        n=76+5*i
        tag=("orceau","feutre","liège")[i]
        problems=(
            ("rang-moins",f"Écris la fonction ombre(x), qui renvoie x moins 5. Appelle-la avec {n}. Affiche le nombre obtenu suivi du mot repère sur une seule ligne par interpolation.",
             f'DEF ombre(x) ->\n    _retour = x - 5\nCALL ombre({n}) -> resultat\n! "{{resultat}} repère"', [f"{n-5} repère"],["DefNode","CallNode"]),
            ("str-num-et-condition",f'Convertis le texte "{n}" en nombre avec STR.NUM. Si le nombre est au moins 70, affiche "{marker}".',
             f'STR.NUM "{n}" -> chiffre\n~ chiffre >= 70 ->\n    ! "{marker}"',[marker],["StrNode","IfNode"]),
            ("trois-affichages-trace",f"Définis solde à {n}. Affiche le, augmente de 4, affiche le, puis diminue de 6 et affiche à nouveau. Utilise la même variable.",
             f"solde = {n}\n! solde\nsolde = solde + 4\n! solde\nsolde = solde - 6\n! solde",[n,n+4,n-2],["AssignNode"]),
            ("depart-absence-boucle",f"Le compteur commence à {n}. Dans une boucle %% qui ne tourne que pour les valeurs strictement plus petites que {n}, augmente le compteur de 2. Affiche sa valeur après la boucle.",
             f"x = {n}\n%% x < {n} ->\n    x = x + 2\n! x",[n],["WhileNode"]),
            ("tableau-tailleetlire",f"Crée un tableau contenant 9, {n}, 3. Lis le deuxième élément et la longueur, puis affiche la longueur avant l’élément.",
             f"TAB base = 9, {n}, 3\nTAB.GET base -> 1 -> v\nTAB.LEN base -> lg\n! lg\n! v",[3,n],["TabNode"]),
            ("routine-et-portee",f"Définis un compteur nommé compteur à {n}. Écris la routine avance, qui l’augmente de 6. Appelle la routine, affiche le compteur, puis appelle la routine sans refaire d’affichage.",
             f"compteur = {n}\n*avance ->\n    compteur = compteur + 6\n*avance\n! compteur\n*avance",[n+6],["RoutineDefNode","RoutineCallNode"]),
            ("conditions-dependantes",f'Pars de {n}. Affiche "{marker}" si la valeur est inférieure à {n}, sinon affiche "{tag}". Dans un deuxième bloc séparé, affiche la valeur si elle égale {n}.',
             f'x = {n}\n~ x < {n} ->\n    ! "{marker}"\n|| ->\n    ! "{tag}"\n~ x == {n} ->\n    ! x',[tag,n],["IfNode"]),
            ("routine-stop-epilogue",f'Écris la routine verifier pour afficher "{marker}" puis arrêter le programme avec @STOP. Avant son appel affiche {n} et après son appel prévois un affichage de "{tag}" qui ne doit pas être atteint.',
             f'*verifier ->\n    ! "{marker}"\n    @STOP\n! {n}\n*verifier\n! "{tag}"',[n,marker],["RoutineDefNode","RoutineCallNode","StopNode"]),
            ("somme-nestee",f"Un compteur part de {n}. Deux boucles % de deux tours imbriquées ajoutent chacune une unité par tour de la boucle intérieure. Affiche le compteur une seule fois après les boucles.",
             f"tour = {n}\n% 2 ->\n    % 2 ->\n        tour = tour + 1\n! tour",[n+4],["ForNode"]),
            ("str-vide-vs-texte",f'Prends le texte "{tag}". Mesure sa longueur avec STR.LEN. Affiche "taille : nombre" avec interpolation, puis affiche les quatre lettres du mot "tail" sans interprétation de variable.',
             f'texte = "{tag}"\nSTR.LEN texte -> lg\n! "taille : {{lg}}"\n! "tail"',[f"taille : {len(tag)}","tail"],["StrNode"]),
        )
        properties = {
            "rang-moins": {"requires_symbols":{"DefNode":["ombre"]}},
            "trois-affichages-trace":{"expected_state":{"solde":n-2}},
            "routine-et-portee":{"expected_state":{"compteur":n+12},
                               "requires_counts":{"RoutineCallNode":2},
                               "requires_symbols":{"RoutineDefNode":["avance"]}},
            "conditions-dependantes":{"requires_counts":{"IfNode":2}},
            "routine-stop-epilogue":{"requires_symbols":{"RoutineDefNode":["verifier"]}},
            "somme-nestee":{"requires_counts":{"ForNode":2}},
        }
        for family, request, program, output, required in problems:
            extras=properties.get(family,{})
            source=_gold(program,output,extras.get("expected_state"))
            rows.append(_row("generate",scope,family,request,source,output=list(map(str,output)),
                             requires=required,**extras))
        previous=_wrapped(_gold(f"! {n}",[n]))
        current=_wrapped(_gold(f'! "{marker}"\n! {n+2}',[marker,n+2]))
        conversations=(
            ("programme-courant",("Prends ce brouillon précédent :\n"+previous,"Le brouillon précédent est noté."),
             "Donne seulement la trace de cette version courante et complète :\n"+current,
             f"{marker}, puis {n+2}.",[marker,f"puis {n+2}"],[f"affiche {n}"]),
            ("programme-non-fourni",("Je t’ai partagé la première version :\n"+previous,"Le résultat de cette version est connu.",
                                     "La version active a entièrement changé et je ne l’ai pas collée.", "Le nouvel extrait manque."),
             "Que produit-elle exactement ?","Je ne peux pas le déterminer sans la version active.",["sans","version active"],[f"affiche {n}"]),
            ("correction-personne",(f"Le message est destiné au groupe {marker}.","Je retiens ce groupe comme premier destinataire.",
                                    f"Erreur : le nom du document est {marker}, mais l’équipe qui le reçoit s’appelle {tag}.","Je distingue le titre de l’équipe."),
             "Donne la salutation uniquement.",f"Bonjour, équipe {tag} !",[f"équipe {tag}"],[marker]),
            ("retrait-correction",(f"Le dernier affichage de {marker} était dans les deux blocs.", "C’est deux niveaux de retrait.",
                                   "Place le maintenant hors de la boucle intérieure, mais garde le dans le bloc extérieur.", "Un seul niveau doit être retiré."),
             "Quel retrait par rapport à la marge ?", "Quatre espaces pour rester dans le bloc extérieur.",["quatre","extérieur"],["huit espaces","aucun espace"]),
            ("borne-choix",(f"Je pensais exclure la valeur {n} à la frontière.","Le seuil serait strict.",
                            f"La consigne rectifiée dit que {n} doit aussi passer.","Le seuil devient inclusif."),
             "Quel opérateur si on accepte les valeurs plus grandes ?", "Utilise >= pour inclure la frontière.",[">=","inclure"],["utilise > pour"]),
            ("ensemble-sorties",(f"Le moteur affiche {n} dans les deux versions.","Les deux traces commencent de la même façon.",
                                 f"Après ce nombre, la nouvelle version imprime aussi {tag}.","Les traces complètes ne contiennent pas le même nombre de sorties."),
             "Même sortie observable ?", "Non. La nouvelle version affiche une ligne supplémentaire.",["non","supplémentaire"],["oui"]),
            ("texte-litteral",(f"J’ai écrit le nom {marker} dans une chaîne.", "Le nom à lui seul peut être littéral.",
                               "Il est entre guillemets, sans accolades. Je veux savoir si le texte lit une variable.", "Aucune interpolation n’est indiquée."),
             "Comment le moteur interprète ce nom ?",f"Il affiche le texte littéral {marker}, pas la valeur d’une variable.",[marker,"littéral"],["lit la variable"]),
            ("saisie-incomplete",(f"L’utilisateur dit avoir saisi {n}.","La façon dont la saisie est lue compte.",
                                   "Je ne t’ai pas montré l’instruction de saisie, mais on veut additionner ensuite.","Le type de la valeur n’a pas été vérifié."),
             "Donne le premier point à vérifier.","Vérifie si la saisie est convertie en nombre avant l’addition.",["convertie","nombre"],["déjà un entier"]),
            ("apres-arret",(f"J’avais prévu une étiquette {tag} après le bloc.","C’est une ligne hors du bloc.",
                             "Dans la version effective, @STOP est atteint à l’intérieur du bloc avant cette ligne.","L’arrêt est exécuté."),
             "Faut-il quand même noter l’étiquette dans la trace ?", "Non. L’affichage placé après @STOP n’est pas atteint.",["non","@STOP"],["oui"]),
            ("absence-de-commande",(f"Mon message de console contient « {marker} enregistré ».","Cette chaîne peut être un simple message.",
                                    "Le code ne contient aucune instruction d’écriture pour {marker}.","Un message n’est pas une preuve d’écriture."),
             "Puis-je affirmer qu’un fichier a été écrit ?", "Non. Un message affiché ne suffit pas à prouver une écriture.",["non","écriture"],["oui"]),
        )
        for family,h,q,a,clues,forbidden in conversations:
            rows.append(_row("chat",scope,family,f"Cas {marker} : {q}",a,history=_h(*h),clues=clues,forbidden=forbidden))
    return rows
