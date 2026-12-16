"""First-party, grouped minimal pairs for experimental native training only."""
from .data import _nodes, make_prompt, parse_source, run_pure
from .plan_v2 import from_source_v2


def _code(group, dimension, text, body, output, requires=(), inputs=()):
    source = "@UVI\n" + body
    nodes = {type(n).__name__ for n in _nodes(parse_source(source))}
    if not set(requires) <= nodes:
        raise ValueError(f"{group} construct missing")
    if inputs:
        # Parameterized open programs get independent behavioral traces on each
        # input; the inputs belong in metadata only, never the request.
        for args, trace in inputs:
            declarations = "".join(f"{key} = {value}\n" for key,value in args.items())
            result = run_pure("@UVI\n" + declarations + body)
            if result.trapped or [str(x) for x in result.output] != list(map(str,trace)):
                raise ValueError(f"{group} wrong counterexample {args}")
    else:
        result = run_pure(source)
        if result.trapped or [str(x) for x in result.output] != list(map(str,output)):
            raise ValueError(f"{group} wrong trace")
    return dict(task="generate",group=group,contrast=dimension,prompt=make_prompt("generate",text),
                answer=source,plan_answer=from_source_v2(source),output=list(map(str,output)),
                requires=list(requires),behavior_cases=[
                    {"inputs":args,"output":list(map(str,trace))} for args,trace in inputs
                ])


def _chat(group, dimension, text, answer, clues, forbidden):
    folded = answer.casefold()
    if not all(c.casefold() in folded for c in clues) or any(c.casefold() in folded for c in forbidden):
        raise ValueError(f"{group} wrong dialogue facts")
    return dict(task="chat",group=group,contrast=dimension,prompt=make_prompt("chat",text),
                answer=answer,clues=clues,forbidden=forbidden)


def contrastive_rows():
    rows = []
    for i in range(72):
        a,b,d = 1470+i, 21+(i*19)%47, 3+i%6
        g = f"pilot-contrast:{i:03d}"
        for value in (a,a+137):
            rows.append(_code(g+":value","value",f"Pars de {b}. Additionne {value}. N'affiche que le résultat.",
                              f"! {b} + {value}",[b+value]))
        for direction, order in (("avant",(a,b)),("après",(b,a))):
            rows.append(_code(g+":order","order",f"Affiche {a} {direction} {b}, sur deux lignes.",
                              "\n".join(f"! {x}" for x in order),order))
        for word, op, tie in (("strictement supérieur",">",0),("supérieur ou égal",">=",1)):
            rows.append(_code(g+":condition","condition",
                f"Le banc fournit l'entier niveau. Avec une condition, affiche {b} si niveau est {word} à {a}. Sinon affiche {d}.",
                f"~ niveau {op} {a} ->\n    ! {b}\n|| ->\n    ! {d}",[],["IfNode"],
                [({"niveau":a-1},[d]),({"niveau":a},[b if tie else d]),({"niveau":a+1},[b])]))
        for wording, body, required in (
            ("une boucle fixe",f"% {d} ->\n    ! {a}",["ForNode"]),
            ("une boucle tant que",f"c = {d}\n%% c > 0 ->\n    ! {a}\n    c = c - 1",["WhileNode"]),
        ):
            rows.append(_code(g+":construct","construct",f"Affiche {a} exactement {d} fois avec {wording}.",
                              body,[a]*d,required))
        if i < 48:
            # Fenced source/proof is present in exactly one prompt of this pair.
            total = a+b+d
            question = f"La version précédente affichait {a}. Que produit le bloc UVI courant ?"
            rows.extend((
                _chat(g+":evidence","evidence",question,
                      "La sortie du bloc courant n’est pas vérifiable : aucun bloc courant n’est fourni.",
                      ["pas vérifiable","aucun bloc"],[str(total),str(a)]),
                _chat(g+":evidence","evidence",
                      question + f"\n```uvi\n@UVI\n! {a} + {b} + {d}\n```",
                      f"Le bloc courant affiche {total}.",[str(total)],[str(a)]),
             ))
            observed = run_pure(f"@UVI\n! {a} + {b} + {d}")
            if observed.trapped or list(map(str,observed.output)) != [str(total)]:
                raise ValueError(f"{g} evidence not backed by production VM")
        if i < 32:
            for label, other in ((f"Ambrette-{a}",f"Amarante-{a}"),(f"Amarante-{a}",f"Ambrette-{a}")):
                rows.append(_chat(g+":quote","quote",f"Mon carnet a pour titre « {label} ». Redonne le titre exact.",
                                  f"Le carnet a pour titre {label}.",[label],[other]))
    return rows


def composed_rows():
    """Additional composed contracts: ordered effects, parameters and grounded reply."""
    rows = []
    subjects = ("atelier", "jardin", "dépôt", "kiosque", "carrière", "pépinière",
                "hangar", "cuisine", "ponton", "chalet", "galerie", "verger")
    forms = (
        "Le registre du {site} contient la variable stock à {initial}. Enlève {cout}, puis ajoute {gain}. "
        "Sur une ligne chacun, affiche le stock initial et les deux états suivants en ordre {sens}.",
        "Pour le {site}, stock démarre à {initial}, baisse de {cout}, puis monte de {gain}. "
        "Calcule les trois états successifs et affiche-les en ordre {sens}, trois lignes.",
        "Dans le suivi du {site}, initialise stock à {initial}, consomme {cout}, puis crédite {gain}. "
        "L'écran doit montrer les trois états distincts en ordre {sens}, chacun sur sa ligne.",
    )
    for i, site in enumerate(subjects):
        tag = f"pilot-composed:{site}"
        start, spend, earn = 52 + i * 7, 3 + i % 4, 17 + i % 5
        values = [start, start - spend, start - spend + earn]
        state = f"stock = {start}\navant = stock\nstock = stock - {spend}\nmilieu = stock\nstock = stock + {earn}\n"
        for direction, names, expected in (("chronologique", ("avant", "milieu", "stock"), values),
                                            ("inverse", ("stock", "milieu", "avant"), values[::-1])):
            prompt = forms[i % len(forms)].format(site=site, initial=start, cout=spend, gain=earn, sens=direction)
            rows.append(_code(tag+":trace", "trace-three", prompt, state+"\n".join(f"! {x}" for x in names),
                              expected, ("AssignNode",)))
        # Require a behavior that depends on a value the prompt does not reveal.
        for change in ("ajoute", "soustrais"):
            plus = change=="ajoute"
            op = "+" if plus else "-"
            prompt = (f"Pour le {site}, le banc fournit reserve et dose. Avec une boucle de {2+i%3} tours, "
                      f"{change} dose au cumul initialement égal à reserve. Affiche le cumul uniquement à la fin.")
            body = f"cumul = reserve\n% {2+i%3} ->\n    cumul = cumul {op} dose\n! cumul"
            cases = [({"reserve": a, "dose": d}, [a + ((2+i%3) * d if plus else -(2+i%3) * d)])
                     for a, d in ((start, spend), (0, -earn), (-start, 0))]
            rows.append(_code(tag+":open", "parameter-effect", prompt, body, [], ("ForNode",), cases))
        q = (f"Je reprends le dossier du {site}. Le vieux tableau indiquait {start}. "
             "Quel est le résultat de ce programme ? Donne seulement la valeur, sans explication.")
        script = f"@UVI\nreserve = {start}\n% 2 ->\n    reserve = reserve - {spend}\n! reserve"
        wanted = start-2*spend
        result = run_pure(script)
        if result.trapped or result.output != [wanted]:
            raise ValueError(f"{tag}: référence de dialogue invalide")
        rows.extend((
            _chat(tag+":evidence", "precise-evidence", q+"\n```uvi\n"+script+"\n```", str(wanted),
                  [str(wanted)], [str(start)]),
            _chat(tag+":evidence", "precise-evidence", q, "Il manque le script courant pour vérifier.",
                  ["manque","script courant"], [str(start),str(wanted)]),
        ))
    return rows
