"""Contrat hors prompt : vérification AST/VM, sans réécriture.

Ylan 7873585742 : l'ajout du contrat au prompt est écarté. La
consigne reste brute ; le contrat extrait de la consigne sert
uniquement, après génération, à expliquer le premier écart du
script produit. Aucune réécriture, aucune réparation, aucune
nouvelle tentative : un verdict et une catégorie d'écart.

Verdict à trois états (Ylan 6426016364) : ``verified`` (tout
contrôle applicable a réussi, trace attendue comprise), ``gap``
(premier écart), ``unverifiable`` (un contrôle applicable n'a pas
pu être tranché : trace attendue absente, initialisation non
littérale). ``ok`` ne vaut que pour ``verified`` : sans trace
attendue on n'affirme jamais « Contrat respecté ».

Ordre des étapes (premier écart rapporté), statique d'abord :
1. parse (parseur seul, aucune exécution) ;
2. cohérence DEF/CALL (nom et nombre d'arguments) ;
3. nom imposé et signature exacte (paramètres) ;
4. constructions exigées présentes dans l'AST (boucle WHILE,
   répétition, condition, DEF+CALL) : une bonne sortie sans la
   construction imposée n'est pas vérifiée (Ylan 6426043899).
   Présence != emploi effectif (Ylan 6426072555) : la présence
   est étiquetée ``construct_presence:``, le nombre littéral
   d'une répétition ``% N`` est contrôlé quand il est lisible,
   et l'emploi effectif (tours réellement exécutés, branche
   réellement prise) est ``unverifiable`` faute d'instrumentation
   de couverture — un WHILE à zéro tour suivi d'un affichage
   constant correct n'est donc jamais ``verified`` ;
5. état protégé : exactement une écriture, non répétable
   (hors boucle et hors corps de fonction), inventaire
   d'effets explicite par instruction (affectation, retour de
   CALL ``-> dest``, saisie) ; tout nœud hors du sous-ensemble
   suivi rend le contrôle non vérifiable, jamais un succès ;
6. initialisations explicites : présence au niveau supérieur
   (portée), type et valeur exacts (``"42"`` != ``42``) ;
7. exécution VM — seulement si le statique passe ; un CALL imposé
   hors premier appel direct du préfixe linéaire reste non vérifiable ;
8. trace (muette / longueur / ordre / valeur), si attendue.

Le verdict ne certifie que les obligations couvertes, listées
dans ``covered`` ; une obligation extraite mais non couverte
(construction inconnue, effet non suivi) donne
``unverifiable``, pas ``verified``.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal

from shion_data.instruction_scaffold import _DECIMAL, extract_scaffold

CATEGORIES = (
    "ok", "unverifiable", "parse_error", "def_call_incoherent",
    "imposed_name_mismatch", "signature_mismatch",
    "state_init_mismatch", "typed_state_mismatch",
    "protected_state_modified", "construct_missing",
    "construct_literal_mismatch",
    "execution_error",
    "trace_silent", "trace_length", "trace_order",
    "trace_value",
)


def _ast_facts(code):
    """Faits AST statiques, sans aucune exécution.

    Lève l'exception du parseur si le script ne parse pas.
    Chaque écriture porte son contexte : niveau supérieur ou
    non (portée), répétable ou non (boucle / corps de fonction).
    """
    import uvi_engine as engine
    nodes = engine.UVIParser(engine.UVILexer()).parse_program(
        code.splitlines())
    facts = {"defs": {}, "definitions": {}, "definition_arities": {},
             "calls": [],
             "call_shapes": {}, "writes": Counter(),
             "write_sites": {}, "unknown": False,
             "constructs": [], "untracked": []}
    calls_from = {}
    # Inventaire explicite des effets suivis (Ylan 6426043899) :
    # affectation, retour de CALL -> dest, saisie. Tout autre
    # nœud à effet possible (TAB/STR/DRAW/routine/...) est
    # hors sous-ensemble suivi : non vérifiable, pas un succès.
    tracked = (engine.SignatureNode, engine.AssignNode,
               engine.PrintNode, engine.IfNode, engine.WhileNode,
               engine.ForNode, engine.DefNode, engine.CallNode,
               engine.InputNode, engine.StopNode,
               engine.SleepNode)

    def add_write(var, expr, kind, top_level, repeatable):
        if not var:
            return
        facts["writes"][var] += 1
        facts["write_sites"].setdefault(var, []).append(
            {"expr": expr, "kind": kind,
             "top_level": top_level, "repeatable": repeatable})

    def record_call(node, in_def):
        if node.name not in facts["calls"]:
            facts["calls"].append(node.name)
        facts["call_shapes"].setdefault((node.name, len(node.args)), None)
        calls_from.setdefault(in_def, set()).add(node.name)

    def visit(children, top_level, repeatable, in_def=None):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                facts["unknown"] = True
            elif isinstance(node, engine.DefNode):
                params = list(node.params or [])
                facts["defs"].setdefault(node.name, params)
                facts["definitions"].setdefault(node.name, []).append(params)
                facts["definition_arities"].setdefault(
                    node.name, set()).add(len(params))
                visit(node.body, False, True, node.name)
                continue
            elif isinstance(node, engine.CallNode):
                record_call(node, in_def)
                # CALL f(...) -> dest écrit dest (Ylan 6426043899).
                add_write(node.dest, "", "call_return",
                          top_level, repeatable)
            elif isinstance(node, engine.AssignNode):
                if node.is_call and isinstance(node.call_node, engine.CallNode):
                    record_call(node.call_node, in_def)
                    add_write(node.var, "", "call_return",
                              top_level, repeatable)
                else:
                    add_write(node.var, (node.expr or "").strip(),
                              "assign", top_level, repeatable)
            elif isinstance(node, engine.InputNode):
                add_write(node.var, "", "input",
                          top_level, repeatable)
            elif isinstance(node, engine.WhileNode):
                facts["constructs"].append(
                    ("while", in_def, node.condition or ""))
                visit(node.body, False, True, in_def)
                continue
            elif isinstance(node, engine.ForNode):
                facts["constructs"].append(
                    ("for", in_def, node.count_expr or ""))
                visit(node.body, False, True, in_def)
                continue
            elif isinstance(node, engine.IfNode):
                facts["constructs"].append(
                    ("if", in_def, node.condition or ""))
                visit(node.then_block, False, repeatable, in_def)
                visit(node.else_block, False, repeatable, in_def)
                continue
            elif not isinstance(node, tracked):
                facts["untracked"].append(type(node).__name__)
                for field in ("then_block", "else_block", "body",
                              "nodes"):
                    sub = getattr(node, field, None)
                    if isinstance(sub, list):
                        visit(sub, False, True, in_def)
                continue
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, False, repeatable, in_def)

    visit(nodes, True, False)
    # Seul le premier appel direct d'un préfixe linéaire connu
    # est candidat à la preuve ; le RET de la VM doit la confirmer.
    # Une bifurcation, un STOP, un effet inconnu ou un appel
    # précédent peut empêcher d'atteindre les appels suivants.
    facts["straight_initializations"] = set()
    facts["first_straight_call"] = None
    facts["straight_call_output"] = False
    dest = None
    for node in nodes:
        if facts["first_straight_call"] is None:
            if isinstance(node, engine.CallNode):
                facts["first_straight_call"] = node.name
                dest = node.dest
                continue
            if isinstance(node, engine.AssignNode) and node.is_call:
                if isinstance(node.call_node, engine.CallNode):
                    facts["first_straight_call"] = node.call_node.name
                    dest = node.var
                    continue
                break
            if not isinstance(node, (engine.SignatureNode, engine.DefNode,
                                     engine.AssignNode, engine.PrintNode)):
                break
            if isinstance(node, engine.AssignNode):
                facts["straight_initializations"].add(node.var)
        else:
            # La preuve s'arrête à une réécriture, un deuxième appel,
            # une bifurcation ou tout effet que l'on ne suit pas.
            if not dest:
                break
            if isinstance(node, engine.PrintNode):
                if node.expr.strip() == dest:
                    facts["straight_call_output"] = True
                    break
            elif (not isinstance(node, engine.AssignNode)
                  or node.is_call or node.var == dest):
                break
    # Portée statique des appels depuis le code hors DEF. Une branche
    # conditionnelle est possible, pas réputée exécutée. Une DEF isolée
    # n'entre pas dans le graphe par sa seule récursion.
    pending = list(calls_from.get(None, ()))
    reachable_defs = set()
    while pending:
        name = pending.pop()
        if name in facts["defs"] and name not in reachable_defs:
            reachable_defs.add(name)
            pending.extend(calls_from.get(name, ()))
    facts["reachable_defs"] = reachable_defs
    facts["constructs_reachable"] = [
        (kind, detail) for kind, in_def, detail
        in facts["constructs"]
        if in_def is None or in_def in reachable_defs]
    facts["constructs_present"] = {
        kind for kind, _detail in facts["constructs_reachable"]}
    if reachable_defs:
        facts["constructs_present"].add("def_call")
    return facts


def _literal_kind(expr):
    """Type d'un littéral d'affectation initiale, sinon None."""
    if re.fullmatch(r'"[^"]*"', expr or ""):
        return "chaîne"
    if re.fullmatch(_DECIMAL, expr or ""):
        return "réel"
    if re.fullmatch(r"-?\d+", expr or ""):
        return "entier"
    return None


def _literal_value(expr):
    """Valeur littérale de chaîne, entier ou décimal simple."""
    kind = _literal_kind(expr)
    if kind == "entier":
        return str(int(expr))
    if kind == "chaîne":
        return expr[1:-1]
    if kind == "réel":
        return Decimal(expr)
    return None


def _verdict(category, explanation, checks):
    status = ("verified" if category == "ok"
              else "unverifiable" if category == "unverifiable"
              else "gap")
    covered = sorted(k for k, v in checks.items() if v is True)
    return {"ok": status == "verified", "status": status,
            "first_gap": category,
            "explanation": explanation, "checks": checks,
            "covered": covered, "rewritten": False}


def verify_contract(prompt, code, expected_output=None):
    """Explique le premier écart de ``code`` au contrat de la
    consigne. Ne modifie jamais ``code``. Contrôles statiques
    d'abord : le moteur d'exécution n'est appelé que s'ils
    passent (Ylan 6426016364)."""
    contract = extract_scaffold(prompt)
    checks = {}
    unverifiable = []
    # 1. Parse seul, aucune exécution.
    try:
        facts = _ast_facts(code)
    except Exception as exc:
        checks["parse"] = False
        return _verdict("parse_error",
                        "Le script ne parse pas : %s" % exc,
                        checks)
    checks["parse"] = not facts["unknown"]
    if facts["unknown"]:
        return _verdict("parse_error",
                        "Nœud inconnu dans l'AST.", checks)
    # 2. Cohérence DEF/CALL, avant le nom imposé.
    unknown_calls = [c for c in facts["calls"]
                     if c not in facts["defs"]]
    reachable_defs = facts["reachable_defs"]
    uncalled_defs = [d for d in facts["defs"]
                     if d not in reachable_defs]
    checks["def_call_coherent"] = not unknown_calls
    if unknown_calls:
        return _verdict(
            "def_call_incoherent",
            "Appel(s) sans définition : %s (définies : %s)."
            % (", ".join(unknown_calls),
               ", ".join(facts["defs"]) or "aucune"), checks)
    for name, count in facts["call_shapes"]:
        expected = facts["definition_arities"][name]
        if count not in expected:
            checks["def_call_coherent"] = False
            return _verdict(
                "def_call_incoherent",
                "CALL %s : %d argument(s), nombre attendu par les "
                "définitions déclarées : %s."
                % (name, count, ", ".join(map(str, sorted(expected)))),
                checks)
    if contract["defs"] and uncalled_defs and not reachable_defs:
        return _verdict(
            "def_call_incoherent",
            "Fonction définie mais jamais appelée : %s."
            % ", ".join(uncalled_defs), checks)
    # 3. Nom imposé + signature exacte (paramètres et portée :
    # la définition doit exister sous ce nom, avec ces
    # paramètres, et être appelée).
    for imposed in contract["defs"]:
        name = imposed["name"]
        ok = name in reachable_defs
        checks["imposed_name:%s" % name] = bool(ok)
        if not ok:
            return _verdict(
                "imposed_name_mismatch",
                "Nom imposé %s absent en DEF+CALL (définies : %s ; "
                "atteignables : %s), même si la fonction écrite est "
                "cohérente." % (name,
                                ", ".join(facts["defs"]) or "aucune",
                                ", ".join(sorted(reachable_defs)) or "aucune"),
                checks)
        declarations = facts["definitions"][name]
        sig_key = "signature:%s" % name
        if list(imposed["params"]) not in declarations:
            checks[sig_key] = False
            return _verdict(
                "signature_mismatch",
                "Signature de %s : paramètres déclarés %s, alors "
                "que la consigne impose %s."
                % (name, declarations, list(imposed["params"])), checks)
        if len(declarations) > 1:
            checks[sig_key] = "unverifiable"
            unverifiable.append(
                "plusieurs DEF nommées %s : signature de la "
                "déclaration appelée non vérifiable" % name)
        else:
            checks[sig_key] = True
    # 4. Constructions exigées : présence AST étiquetée comme
    # telle, jamais confondue avec l'emploi effectif
    # (Ylan 6426043899, 6426072555). Une bonne sortie sans la
    # construction imposée est un écart ; une construction
    # présente mais peut-être jamais exécutée (WHILE à zéro
    # tour, branche non prise) rend l'emploi effectif non
    # vérifiable faute d'instrumentation de couverture.
    # Construction extraite mais non couverte : non vérifiable.
    for target in contract["scoped_whiles"]:
        present = target in reachable_defs and any(
            kind == "while" and owner == target
            for kind, owner, _detail in facts["constructs"])
        key = "construct_scope:while:%s" % target
        if present and len(facts["definitions"][target]) > 1:
            checks[key] = "unverifiable"
            unverifiable.append(
                "plusieurs DEF nommées %s : attribution de la "
                "boucle WHILE non vérifiable" % target)
        else:
            checks[key] = present
        if not present:
            return _verdict(
                "construct_missing",
                "Boucle WHILE exigée dans le corps de %s : une "
                "boucle ailleurs ne répond pas à la consigne." % target,
                checks)
    for label in contract["constructs"]:
        if label.startswith("boucle WHILE"):
            kind = "while"
        elif label.startswith("répétition"):
            kind = "for"
        elif label.startswith("condition"):
            kind = "if"
        elif label.startswith("fonction DEF"):
            kind = "def_call"
        else:
            kind = None
        key = "construct_presence:%s" % label
        if kind is None:
            checks[key] = "unverifiable"
            unverifiable.append(
                "construction exigée %r non couverte par le "
                "vérificateur" % label)
            continue
        present = kind in facts["constructs_present"]
        checks[key] = bool(present)
        if not present:
            return _verdict(
                "construct_missing",
                "Construction exigée absente de l'AST : %s, "
                "même si la sortie semble bonne." % label,
                checks)
        if kind == "for":
            # Nombre littéral demandé contrôlé quand la
            # consigne le donne (`% 7`) : `% 1` ne couvre pas
            # l'obligation, même présent dans l'AST.
            wanted = re.search(r"%\s*(\d+)", label)
            counts = [detail.strip() for k, detail
                      in facts["constructs_reachable"]
                      if k == "for"]
            literal_key = "construct_literal:%s" % label
            if wanted and wanted.group(1) in counts:
                checks[literal_key] = True
            elif wanted and any(re.fullmatch(r"\d+", c)
                                for c in counts):
                checks[literal_key] = False
                return _verdict(
                    "construct_literal_mismatch",
                    "Répétition présente mais nombre littéral "
                    "%s au lieu du %s exigé (%s)."
                    % (", ".join(counts), wanted.group(1),
                       label), checks)
            else:
                checks[literal_key] = "unverifiable"
                unverifiable.append(
                    "nombre de répétitions non littéral (%s) : "
                    "valeur demandée non vérifiable "
                    "statiquement" % ", ".join(counts))
        if kind in ("while", "for", "if"):
            checks["construct_effective_use:%s" % label] = \
                "unverifiable"
            unverifiable.append(
                "emploi effectif de %s non vérifiable : "
                "présence AST seulement, tours/branche "
                "réellement exécutés non instrumentés" % label)
    # Effets hors sous-ensemble suivi : l'état (protégé ou
    # initialisé) ne peut pas être certifié.
    if facts["untracked"] and (contract["protected"]
                                or contract["state"]):
        checks["effects_tracked"] = "unverifiable"
        unverifiable.append(
            "effets non suivis (%s) : écritures possibles hors "
            "inventaire, état non certifiable"
            % ", ".join(sorted(set(facts["untracked"]))))
    # 5. État protégé (avant l'initialisation :
    # une écriture protégée répétable est l'écart premier) : exactement une écriture AST, et non
    # répétable. Une unique affectation dans une boucle de
    # deux tours écrit deux fois à l'exécution : rejet
    # prudent (Ylan 6426016364), de même dans un corps de
    # fonction. Modifié puis restauré = violation.
    for name in contract["protected"]:
        sites = facts["write_sites"].get(name, [])
        repeatable = any(w["repeatable"] for w in sites)
        ok = len(sites) == 1 and not repeatable
        key = "protected:%s" % name
        checks[key] = ok
        if ok and (facts["untracked"]
                   or name not in facts["straight_initializations"]):
            checks[key] = "unverifiable"
            if name not in facts["straight_initializations"]:
                unverifiable.append(
                    "initialisation de l'état protégé %s non prouvée : "
                    "écriture hors préfixe linéaire connu" % name)
        if not ok:
            why = ("écriture répétable (boucle ou fonction) : "
                   "plusieurs écritures à l'exécution possibles"
                   if repeatable and len(sites) == 1 else
                   "%d écritures (1 attendue, l'initiale)"
                   % len(sites))
            return _verdict(
                "protected_state_modified",
                "%s : %s ; modification même restaurée "
                "interdite." % (name, why), checks)
    # 6. Initialisations explicites : présence au niveau
    # supérieur, type et valeur exacts. Absente ou fausse =
    # écart ; non littérale = non vérifiable, jamais un succès.
    for state in contract["state"]:
        name = state["name"]
        sites = facts["write_sites"].get(name, [])
        top = [w for w in sites if w["top_level"]]
        key = "state_init:%s" % name
        if (name in contract["protected"]
                and name not in facts["straight_initializations"]):
            # L'inventaire statique a prouvé une écriture unique,
            # pas que le programme l'a atteinte.
            checks[key] = "unverifiable"
            continue
        if not top:
            checks[key] = False
            return _verdict(
                "state_init_mismatch",
                "%s jamais initialisée au niveau supérieur alors "
                "que la consigne exige %s = %s (type %s)."
                % (name, name, state["value"], state["type"]),
                checks)
        expr = top[0]["expr"]
        kind = _literal_kind(expr)
        if kind is None:
            checks[key] = "unverifiable"
            unverifiable.append(
                "%s initialisée par l'expression non littérale "
                "%s : valeur/type non vérifiables statiquement"
                % (name, expr))
            continue
        if kind != state["type"]:
            checks[key] = False
            return _verdict(
                "typed_state_mismatch",
                "%s initialisée par %s (type %s) alors que la "
                "consigne exige %s = %s (type %s) : un texte "
                "numérique n'est pas un entier."
                % (name, expr, kind, name, state["value"],
                   state["type"]), checks)
        # Le contrat conserve les guillemets pour le texte d'aide ;
        # le verdict compare le contenu après le contrôle de type.
        wanted = str(state["value"])
        if kind in ("chaîne", "réel"):
            wanted = _literal_value(wanted)
        if _literal_value(expr) != wanted:
            checks[key] = False
            return _verdict(
                "state_init_mismatch",
                "%s initialisée à %s alors que la consigne "
                "exige %s = %s."
                % (name, expr, name, state["value"]), checks)
        checks[key] = ("unverifiable" if facts["untracked"]
                       else True)
    # 7. Exécution VM, seulement après le statique.
    from shion_data.contract_runtime import verify_code
    probe = verify_code(
        code, expected_output if expected_output is not None
        else [])
    checks["run"] = bool(probe["run"])
    checks["vm_agree"] = bool(probe["vm_agree"])
    if not (probe["run"] and probe["vm_agree"]):
        return _verdict(
            "execution_error",
            "Échec d'exécution : %s" % probe.get("error", ""),
            checks)
    for imposed in contract["defs"]:
        name = imposed["name"]
        key = "call_effective_use:%s" % name
        if (name == facts["first_straight_call"]
                and len(facts["definitions"][name]) == 1
                and probe.get("vm_returned_from_root_call") is True):
            checks[key] = True
        else:
            checks[key] = "unverifiable"
            unverifiable.append(
                "emploi effectif de CALL %s non vérifiable : "
                "déclaration ambiguë, préfixe linéaire ou retour non prouvé" % name)
    # Seulement la formulation explicite et non ambiguë du
    # contrat à une fonction. Les alias ne sont pas prouvés.
    prose = re.sub(r"```.*?```", " ", prompt, flags=re.S)
    prose = re.sub(r'"[^"\r\n]*"', " ", prose)
    if len(contract["defs"]) == 1 and re.search(
            r"\baffiche\s+le\s+résultat\b", prose,
            flags=re.IGNORECASE):
        name = contract["defs"][0]["name"]
        key = "call_result_output:%s" % name
        if (checks["call_effective_use:%s" % name] is True
                and facts["straight_call_output"]):
            checks[key] = True
        else:
            checks[key] = "unverifiable"
            unverifiable.append(
                "l'affichage du résultat de CALL %s n'est pas prouvé : "
                "destination directe intacte non observée" % name)
    # 8. Trace : sans attendue, non vérifiable — jamais
    # « Contrat respecté » sur une trace quelconque.
    if expected_output is None:
        checks["trace"] = "unverifiable"
        unverifiable.append(
            "aucune trace attendue fournie : la trace produite "
            "n'est pas vérifiée")
    else:
        expected = [str(x) for x in expected_output]
        actual = list(probe.get("actual_output") or [])
        checks["trace"] = actual == expected
        if actual != expected:
            if not actual:
                category, why = "trace_silent", "trace muette"
            elif sorted(actual) == sorted(expected):
                category, why = "trace_order", "mêmes lignes, ordre différent"
            elif len(actual) != len(expected):
                category, why = ("trace_length",
                                 "longueur %d != %d attendue"
                                 % (len(actual), len(expected)))
            else:
                category, why = "trace_value", "valeur divergente"
            return _verdict(
                category,
                "Premier écart de trace : %s." % why, checks)
    if unverifiable:
        return _verdict(
            "unverifiable",
            "Aucun écart constaté, mais non vérifiable : %s."
            % " ; ".join(unverifiable), checks)
    return _verdict(
        "ok",
        "Obligations couvertes vérifiées, aucun écart : %s."
        % ", ".join(sorted(k for k, v in checks.items()
                           if v is True)), checks)


def replay_saved_outputs(rows):
    """Rejeu lecture seule de sorties brutes conservées.

    ``rows`` : dicts avec ``prompt`` et ``code`` (et
    ``expected_output`` optionnel). Ne retourne que des
    catégories et agrégats, jamais les sorties elles-mêmes.
    Sans sorties conservées, ne pas régénérer (Ylan 7873585742).
    """
    counts = Counter()
    for row in rows:
        verdict = verify_contract(
            row["prompt"], row["code"],
            row.get("expected_output"))
        counts[verdict["first_gap"]] += 1
    return {"n": len(rows),
            "by_first_gap": {c: counts.get(c, 0)
                             for c in CATEGORIES}}
