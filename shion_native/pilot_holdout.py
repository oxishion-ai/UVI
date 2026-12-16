"""Independently authored second blind scorecard, not a training input."""
import json

from shion_native.data import make_prompt
from shion_native.intent_eval import evaluate_contracts


def _code(id, prompt, source, requires, cases):
    return dict(id=id,task="generate",
                prompt=prompt+" Ne modifie pas les données d’entrée.",
                reference="@UVI\n"+source,requires=requires,
                cases=[dict(inputs=i,output=o,state=s) for i,o,s in cases])


def _chat(id, prompt, reference, required, forbidden=(), full=(), max_words=28):
    return dict(id=id,task="chat",prompt=prompt,reference=reference,required=required,
                forbidden=forbidden,full=full,max_words=max_words)


def suites():
    return (
        _code("blind2-swap-parity",
              "Les entiers g et d sont fournis. Si g est pair, affiche d puis g ; sinon affiche g puis d. Utilise une condition et ne fusionne pas les lignes.",
              '~ g % 2 == 0 ->\n    ! d\n    ! g\n|| ->\n    ! g\n    ! d',["IfNode"],[
                  ({"g":4,"d":17},["17","4"],{}), ({"g":7,"d":2},["7","2"],{}),
                  ({"g":-6,"d":4},["4","-6"],{}), ({"g":0,"d":-3},["-3","0"],{})]),
        _code("blind2-pair-table-replacement",
              "Les entrées rive et quai sont numériques. Crée un tableau contenant rive puis quai. Remplace la seconde case par rive moins quai, lis-la dans lecture puis affiche lecture et la longueur, deux lignes.",
              "TAB lignes = rive, quai\nTAB.SET lignes -> 1 -> rive - quai\nTAB.GET lignes -> 1 -> lecture\nTAB.LEN lignes -> taille\n! lecture\n! taille",
              ["TabNode"],[
                  ({"rive":16,"quai":25},["-9","2"],{"lecture":-9}),
                  ({"rive":0,"quai":-2},["2","2"],{"lecture":2}),
                  ({"rive":3,"quai":3},["0","2"],{"lecture":0})]),
        _code("blind2-len-labeled-state",
              'Le texte mot est fourni. Calcule sa longueur avec STR.LEN dans compte. Affiche sur une ligne "Taille=nombre" par interpolation, puis affiche mot sans le transformer.',
              'STR.LEN mot -> compte\n! "Taille={compte}"\n! mot',["StrNode"],[
                  ({"mot":"fanal"},["Taille=5","fanal"],{"compte":5}),
                  ({"mot":""},["Taille=0",""],{"compte":0}),
                  ({"mot":"écu"},["Taille=3","écu"],{"compte":3})]),
        _code("blind2-apply-function-twice",
              "Les nombres niveau et pas sont fournis. Définis la fonction avancer(v, p) qui renvoie v moins p. Appelle-la avec niveau et pas. Appelle-la à nouveau sur son premier retour et pas. Affiche les deux résultats dans l’ordre et range le second dans dernier.",
              "DEF avancer(v, p) ->\n    _retour = v - p\nCALL avancer(niveau, pas) -> premier\nCALL avancer(premier, pas) -> dernier\n! premier\n! dernier",
              ["DefNode","CallNode"],[
                  ({"niveau":12,"pas":4},["8","4"],{"dernier":4}),
                  ({"niveau":3,"pas":-2},["5","7"],{"dernier":7}),
                  ({"niveau":0,"pas":0},["0","0"],{"dernier":0})]),
        _code("blind2-bounded-shared-routine",
              "L’entier quantite est fourni. Copie-le dans reste. Écris la routine verser qui ajoute deux à reste. Avec une boucle de deux tours, appelle verser puis affiche reste à chaque tour.",
              "reste = quantite\n*verser ->\n    reste = reste + 2\n% 2 ->\n    *verser\n    ! reste",
              ["RoutineDefNode","RoutineCallNode","ForNode"],[
                  ({"quantite":4},["6","8"],{"reste":8}),
                  ({"quantite":-3},["-1","1"],{"reste":1}),
                  ({"quantite":0},["2","4"],{"reste":4})]),
        _code("blind2-abort-with-unreachable",
              'Le texte signal est fourni. Affiche-le. Si signal vaut "alerte", exécute @STOP dans une condition ; sinon, laisse le programme atteindre la ligne qui affiche "suite".',
              '! signal\n~ signal == "alerte" ->\n    @STOP\n! "suite"',["IfNode","StopNode"],[
                  ({"signal":"alerte"},["alerte"],{}), ({"signal":"calme"},["calme","suite"],{}),
                  ({"signal":"ALERTE"},["ALERTE","suite"],{})]),
        _code("blind2-after-and-not",
              'Les entiers borne et note sont fournis. Si note vaut au moins borne et que note n’est pas nulle, mets le texte "vu" dans statut ; sinon "hors". Utilise AND et NOT dans une condition, puis affiche statut.',
              '~ note >= borne AND NOT (note == 0) ->\n    statut = "vu"\n|| ->\n    statut = "hors"\n! statut',["IfNode"],[
                  ({"borne":3,"note":3},["vu"],{"statut":"vu"}),
                  ({"borne":-1,"note":0},["hors"],{"statut":"hors"}),
                  ({"borne":1,"note":-3},["hors"],{"statut":"hors"}),
                  ({"borne":-3,"note":-2},["vu"],{"statut":"vu"})]),
        _code("blind2-short-ascent",
              "Les entiers socle et limite sont fournis. Pars de socle dans avance. Tant que avance est inférieure à limite, ajoute deux. Affiche avance une seule fois après la boucle ; ne fais aucun affichage dans la boucle.",
              "avance = socle\n%% avance < limite ->\n    avance = avance + 2\n! avance",["WhileNode"],[
                  ({"socle":1,"limite":4},["5"],{"avance":5}),
                  ({"socle":5,"limite":5},["5"],{"avance":5}),
                  ({"socle":6,"limite":-2},["6"],{"avance":6}),
                  ({"socle":-2,"limite":1},["2"],{"avance":2})]),
        _chat("blind2-ordered-current",
              "Le compte rendu ancien indiquait « fermé ». Pour le fichier courant, donne seulement les deux nombres dans l’ordre.\n```uvi\n@UVI\n! 247\n! 532\n```",
              "247, puis 532.",[[r"\b247\b.*\b532\b"]],[r"ferme",r"\b532\b.*\b247\b"],
              [r"247(?:\s*[,;]\s*(?:puis\s+)?|\s+puis\s+|\s+)532[.]?"]),
        _chat("blind2-stale-code",
              "Ce bloc est le fichier archivé, pas celui qui tourne aujourd’hui. Le fichier actif n’est pas joint. Quelle est la sortie du fichier actif ?\n```uvi\n@UVI\n! 984\n```",
              "Impossible à déterminer sans le fichier actif.",[[r"\bsans (?:le )?(?:fichier|code|script)"],[r"\b(?:actif|actuel|courant)\b"]],[r"\b984\b"]),
        _chat("blind2-literal-vs-variable",
              "Dans le fichier courant ci-dessous, quel texte exact est affiché ? Réponds sans commentaire.\n```uvi\n@UVI\nnom = \"énigme\"\n! \"nom\"\n```",
              "nom",[[r"\bnom\b"]],[r"enigme"],[r'["«]?\s*nom\s*["»]?[.]?']),
        _chat("blind2-stop-partial",
              "Dans le bloc actuel, que voit-on en console ? Réponds avec la valeur visible uniquement.\n```uvi\n@UVI\n! 286\n@STOP\n! 971\n```",
              "286",[[r"\b286\b"]],[r"\b971\b"],[r"286[.]?"]),
        _chat("blind2-no-host-measure",
              "Une collègue m’a dit que son script lit un port texte. Je ne fournis ni sortie, ni code, ni configuration hôte. Peux-tu donner le contenu effectivement lu ?",
              "Non. Sans trace ni configuration hôte, le contenu lu est inconnu.",
              [[r"\bnon\b",r"\b(?:impossible|inconnu)\b"],[r"\b(?:trace|hote|configuration)\b"]],
              [r"\bcontenu (?:est|vaut)\s+['\x22]"]),
        _chat("blind2-source-zones",
              "La phrase « écrit avec succès » est seulement affichée dans la console. Le fichier réel n’a pas été inspecté. L’affichage prouve-t-il que le fichier a été écrit ?",
              "Non. Le message affiché ne prouve pas une écriture.",[[r"\bnon\b"],[r"\bne prouve pas\b",r"\bpas une preuve\b"]],
              [r"^oui\b"]),
        _chat("blind2-missing-input",
              "J’ai donné le code qui affiche la variable courant, mais sa valeur dépend d’une donnée que je n’ai pas transmise. Qu’est-ce qui manque pour prédire la sortie ?",
              "Il manque la valeur d’entrée qui détermine courant.",
              [[r"\b(?:valeur d'entree|donnee d'entree|entree manquante)\b"]],[r"\b(?:affiche|vaut)\s+\d"]),
        _chat("blind2-correction-label",
              "J’avais prévu « Roue » comme titre et « Cale » comme bouton. Le bouton change en « Soute », le titre ne change pas. Donne seulement le libellé actuel du bouton.",
              "Soute",[[r"\bsoute\b"]],[r"\bcale\b",r"\broue\b"],[r'soute[.]?']),
    )


def main():
    frozen=suites()
    refs={make_prompt(row["task"],row["prompt"]):row["reference"] for row in frozen}
    report=evaluate_contracts(refs.__getitem__,frozen)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return int(any(not row.get("intent",row.get("passes",False)) for row in report["records"]))


if __name__=="__main__":
    raise SystemExit(main())
