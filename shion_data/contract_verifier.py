"""Contrat hors prompt : vérification AST/VM, sans réécriture.

Ylan 7873585742 : l'ajout du contrat au prompt est écarté. La
consigne reste brute ; le contrat extrait de la consigne sert
uniquement, après génération, à expliquer le premier écart du
script produit. Aucune réécriture, aucune réparation, aucune
nouvelle tentative : un verdict et une catégorie d'écart.

Ordre des étapes (premier écart rapporté) :
1. parse ;
2. cohérence DEF/CALL (appel sans définition, définition
   jamais appelée) ;
3. nom imposé (fonction cohérente mais autre nom) ;
4. état typé (texte numérique ``"42"`` != entier ``42``) ;
5. état protégé (écritures AST comptées : modifié puis
   restauré reste une violation, la trace finale ne suffit pas) ;
6. exécution VM ;
7. trace (muette / longueur / ordre / valeur), si attendue.
"""
from __future__ import annotations

import re
from collections import Counter

from shion_data.instruction_scaffold import extract_scaffold

CATEGORIES = (
    "ok", "parse_error", "def_call_incoherent",
    "imposed_name_mismatch", "typed_state_mismatch",
    "protected_state_modified", "execution_error",
    "trace_silent", "trace_length", "trace_order",
    "trace_value",
)


def _ast_facts(code):
    """Faits AST : définitions, appels, écritures par variable."""
    import uvi_engine as engine
    nodes = engine.UVIParser(engine.UVILexer()).parse_program(
        code.splitlines())
    facts = {"defs": [], "calls": [], "writes": Counter(),
             "first_assign_expr": {}, "unknown": False}

    def visit(children):
        for node in children or []:
            if type(node).__name__ == "UnknownNode":
                facts["unknown"] = True
            elif isinstance(node, engine.DefNode):
                if node.name not in facts["defs"]:
                    facts["defs"].append(node.name)
            elif isinstance(node, engine.CallNode):
                if node.name not in facts["calls"]:
                    facts["calls"].append(node.name)
            elif isinstance(node, engine.AssignNode):
                facts["writes"][node.var] += 1
                facts["first_assign_expr"].setdefault(
                    node.var, (node.expr or "").strip())
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub)

    visit(nodes)
    return facts


def _literal_kind(expr):
    """Type d'un littéral d'affectation initiale, sinon None."""
    if re.fullmatch(r'"[^"]*"', expr or ""):
        return "chaîne"
    if re.fullmatch(r"-?\d+", expr or ""):
        return "entier"
    return None


def _verdict(category, explanation, checks):
    return {"ok": category == "ok", "first_gap": category,
            "explanation": explanation, "checks": checks,
            "rewritten": False}


def verify_contract(prompt, code, expected_output=None):
    """Explique le premier écart de ``code`` au contrat de la
    consigne. Ne modifie jamais ``code``."""
    from shion_data.synthetic import verify_code
    contract = extract_scaffold(prompt)
    checks = {}
    probe = verify_code(
        code, expected_output if expected_output is not None
        else [])
    checks["parse"] = bool(probe["parse"])
    if not probe["parse"]:
        return _verdict(
            "parse_error",
            "Le script ne parse pas : %s" % probe.get("error", ""),
            checks)
    facts = _ast_facts(code)
    if facts["unknown"]:
        checks["parse"] = False
        return _verdict("parse_error",
                        "Nœud inconnu dans l'AST.", checks)
    # 2. Cohérence DEF/CALL, avant le nom imposé : appeler une
    # fonction non définie est l'écart premier, même si le nom
    # imposé est par ailleurs défini.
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
    # 3. Nom imposé : une fonction cohérente sous un autre nom
    # reste un écart de copie, pas un succès.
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
    # 4. État typé : le texte numérique n'est pas l'entier.
    for state in contract["state"]:
        expr = facts["first_assign_expr"].get(state["name"])
        if expr is None:
            continue
        kind = _literal_kind(expr)
        ok = kind is None or kind == state["type"]
        checks["typed_state:%s" % state["name"]] = bool(ok)
        if not ok:
            return _verdict(
                "typed_state_mismatch",
                "%s initialisée par %s (type %s) alors que la "
                "consigne exige %s = %s (type %s) : un texte "
                "numérique n'est pas un entier."
                % (state["name"], expr, kind, state["name"],
                   state["value"], state["type"]), checks)
    # 5. État protégé : écritures comptées dans l'AST, blocs
    # imbriqués compris. Modifié puis restauré = violation,
    # même si la trace finale est correcte.
    for name in contract["protected"]:
        writes = facts["writes"].get(name, 0)
        checks["protected:%s" % name] = writes == 1
        if writes != 1:
            return _verdict(
                "protected_state_modified",
                "%s écrite %d fois (1 attendue, l'initiale) : "
                "modification même restaurée interdite."
                % (name, writes), checks)
    # 6. Exécution VM.
    checks["run"] = bool(probe["run"])
    checks["vm_agree"] = bool(probe["vm_agree"])
    if not (probe["run"] and probe["vm_agree"]):
        return _verdict(
            "execution_error",
            "Échec d'exécution : %s" % probe.get("error", ""),
            checks)
    # 7. Trace, premier écart.
    if expected_output is not None:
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
    return _verdict("ok", "Contrat respecté, aucun écart.", checks)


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
