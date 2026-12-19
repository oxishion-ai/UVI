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
2. cohérence DEF/CALL ;
3. nom imposé et signature exacte (paramètres) ;
4. état protégé : exactement une écriture, non répétable
   (hors boucle et hors corps de fonction) ;
5. initialisations explicites : présence au niveau supérieur
   (portée), type et valeur exacts (``"42"`` != ``42``) ;
6. exécution VM — seulement si le statique passe ;
7. trace (muette / longueur / ordre / valeur), si attendue.
"""
from __future__ import annotations

import re
from collections import Counter

from shion_data.instruction_scaffold import extract_scaffold

CATEGORIES = (
    "ok", "unverifiable", "parse_error", "def_call_incoherent",
    "imposed_name_mismatch", "signature_mismatch",
    "state_init_mismatch", "typed_state_mismatch",
    "protected_state_modified", "execution_error",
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
    facts = {"defs": {}, "calls": [], "writes": Counter(),
             "write_sites": {}, "unknown": False}

    def visit(children, top_level, repeatable):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                facts["unknown"] = True
            elif isinstance(node, engine.DefNode):
                facts["defs"].setdefault(
                    node.name, list(node.params or []))
                visit(node.body, False, True)
                continue
            elif isinstance(node, engine.CallNode):
                if node.name not in facts["calls"]:
                    facts["calls"].append(node.name)
            elif isinstance(node, engine.AssignNode):
                facts["writes"][node.var] += 1
                facts["write_sites"].setdefault(node.var, []).append(
                    {"expr": (node.expr or "").strip(),
                     "top_level": top_level,
                     "repeatable": repeatable})
            elif isinstance(node, (engine.ForNode,
                                   engine.WhileNode)):
                visit(node.body, False, True)
                continue
            elif isinstance(node, engine.IfNode):
                visit(node.then_block, False, repeatable)
                visit(node.else_block, False, repeatable)
                continue
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, False, repeatable)

    visit(nodes, True, False)
    return facts


def _literal_kind(expr):
    """Type d'un littéral d'affectation initiale, sinon None."""
    if re.fullmatch(r'"[^"]*"', expr or ""):
        return "chaîne"
    if re.fullmatch(r"-?\d+", expr or ""):
        return "entier"
    return None


def _literal_value(expr):
    """Valeur d'un littéral entier/chaîne, sinon None."""
    kind = _literal_kind(expr)
    if kind == "entier":
        return str(int(expr))
    if kind == "chaîne":
        return expr[1:-1]
    return None


def _verdict(category, explanation, checks):
    status = ("verified" if category == "ok"
              else "unverifiable" if category == "unverifiable"
              else "gap")
    return {"ok": status == "verified", "status": status,
            "first_gap": category,
            "explanation": explanation, "checks": checks,
            "rewritten": False}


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
    uncalled_defs = [d for d in facts["defs"]
                     if d not in facts["calls"]]
    checks["def_call_coherent"] = not unknown_calls
    if unknown_calls:
        return _verdict(
            "def_call_incoherent",
            "Appel(s) sans définition : %s (définies : %s)."
            % (", ".join(unknown_calls),
               ", ".join(facts["defs"]) or "aucune"), checks)
    if contract["defs"] and uncalled_defs and not facts["calls"]:
        return _verdict(
            "def_call_incoherent",
            "Fonction définie mais jamais appelée : %s."
            % ", ".join(uncalled_defs), checks)
    # 3. Nom imposé + signature exacte (paramètres et portée :
    # la définition doit exister sous ce nom, avec ces
    # paramètres, et être appelée).
    for imposed in contract["defs"]:
        name = imposed["name"]
        ok = name in facts["defs"] and name in facts["calls"]
        checks["imposed_name:%s" % name] = bool(ok)
        if not ok:
            return _verdict(
                "imposed_name_mismatch",
                "Nom imposé %s absent en DEF+CALL (définies : %s ; "
                "appelées : %s), même si la fonction écrite est "
                "cohérente." % (name,
                                ", ".join(facts["defs"]) or "aucune",
                                ", ".join(facts["calls"]) or "aucune"),
                checks)
        params = facts["defs"][name]
        sig_ok = params == list(imposed["params"])
        checks["signature:%s" % name] = bool(sig_ok)
        if not sig_ok:
            return _verdict(
                "signature_mismatch",
                "Signature de %s : paramètres %s alors que la "
                "consigne impose %s."
                % (name, params, list(imposed["params"])), checks)
    # 4. État protégé (avant l'initialisation :
    # une écriture protégée répétable est l'écart premier) : exactement une écriture AST, et non
    # répétable. Une unique affectation dans une boucle de
    # deux tours écrit deux fois à l'exécution : rejet
    # prudent (Ylan 6426016364), de même dans un corps de
    # fonction. Modifié puis restauré = violation.
    for name in contract["protected"]:
        sites = facts["write_sites"].get(name, [])
        repeatable = any(w["repeatable"] for w in sites)
        ok = len(sites) == 1 and not repeatable
        checks["protected:%s" % name] = bool(ok)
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
    # 5. Initialisations explicites : présence au niveau
    # supérieur, type et valeur exacts. Absente ou fausse =
    # écart ; non littérale = non vérifiable, jamais un succès.
    for state in contract["state"]:
        name = state["name"]
        sites = facts["write_sites"].get(name, [])
        top = [w for w in sites if w["top_level"]]
        key = "state_init:%s" % name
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
        if _literal_value(expr) != str(state["value"]):
            checks[key] = False
            return _verdict(
                "state_init_mismatch",
                "%s initialisée à %s alors que la consigne "
                "exige %s = %s."
                % (name, expr, name, state["value"]), checks)
        checks[key] = True
    # 6. Exécution VM, seulement après le statique.
    from shion_data.synthetic import verify_code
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
    # 7. Trace : sans attendue, non vérifiable — jamais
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
    return _verdict("ok", "Contrat vérifié, aucun écart.", checks)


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
