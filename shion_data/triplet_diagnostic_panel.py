"""Lot diagnostic distinct : triplet assignation/_retour/CALL.

Recommandation Ylan 7875269154 après le diagnostic 3+3 :
le rappel syntaxe aide (parse 0/6 -> 3/6) mais les deux
WHILE valides échouent sur le triplet — affichage à la
place de `_retour`, appel en expression plutôt que `CALL`.
Isoler assignation / `_retour` / `CALL` dans un prochain
test de développement, avant d'envisager un entraînement.

Plan seulement : lot neuf figé avant génération, aucun
modèle chargé, aucune inférence ni entraînement avant la
revue de Ylan. 7B référence externe uniquement, cas du
comparatif 24 et du diagnostic 3+3 non recyclés, Shion
désactivé, banc figé fermé.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random

from shion_data.contract_ablation_panel import normalized_signature
from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

PANEL_VERSION = "triplet-diagnostic-dev-2026-12-19"
SEED = 20261261
HEADER = "@UVI\n@SYNTAX INDENT\n"
CATEGORIES = ("assignment_only", "retour_only", "call_only",
              "triplet_combined")
PER_CATEGORY = 3
REQUIRED = {
    "assignment_only": ("function",),
    "retour_only": ("function",),
    "call_only": ("function",),
    "triplet_combined": ("function",),
}
_NAMES = [
    "PeserColis", "TarerBalance", "JaugerReservoir",
    "MesurerDebit", "CompterJetons", "EvaluerCharge",
    "EstimerVolume", "CalibrerCapteur", "IndexerPaquets",
]
_CTX = (
    "Banc d'essai fictif, exercice inédit : écris un "
    "programme UVI unique en syntaxe indentée, sans boucle "
    "ni condition. ")

PROTOCOL = {
    "panel_version": PANEL_VERSION,
    "origin": "recommandation Ylan 7875269154 : isoler le "
              "triplet assignation / _retour / CALL avant "
              "d'envisager un entraînement",
    "cases": 12,
    "cases_per_family": 3,
    "families": {
        "assignment_only": "même squelette commun, parties "
                           "_retour et CALL déjà écrites ; "
                           "seules les assignations dans la "
                           "DEF imposée sont à écrire",
        "retour_only": "même squelette commun, assignations "
                       "et CALL déjà écrits ; seul _retour "
                       "dans la DEF imposée est à écrire",
        "call_only": "même squelette commun, DEF complète "
                     "déjà écrite ; seuls CALL -> destination "
                     "et affichages sont à écrire",
        "triplet_combined": "même squelette commun, en-tête "
                            "seul donné ; assignations, "
                            "_retour, CALL et affichages à "
                            "écrire",
    },
    "causal_isolation": "3 groupes appariés : dans chaque "
                        "groupe, les 4 familles partagent "
                        "nom, signature (arité 2), calcul "
                        "(produit + marge), appels et appel "
                        "hors exemples ; seul le trou du "
                        "squelette diffère. Même squelette "
                        "dans les deux bras rappel/sans "
                        "rappel d'une paire (Ylan 6426697054)",
    "conditions_per_case": ["syntax_reminder", "no_reminder"],
    "condition_order": "alterné par cas (index global pair : "
                       "rappel d'abord ; impair : sans rappel "
                       "d'abord), figé au manifeste",
    "generations_per_backend": 24,
    "total_generations_max": 24,
    "backends": {
        "qwen2_5_coder_7b": "même 7B, référence externe "
                             "uniquement, pas une dépendance "
                             "du runtime UVI ; même décodage "
                             "épinglé (greedy, plafond 192 "
                             "tokens, contexte 2048, 1 slot, "
                             "no warmup)",
    },
    "micro": "hors protocole (diagnostic 7B d'abord) ; aucun "
             "run Micro décidé ici",
    "primary_criteria": ["parse", "component_diagnostic",
                         "provided_parts_preserved",
                         "component_isolation"],
    "component_diagnostics": {
        "assignment_form": "assignation(s) intermédiaire(s) "
                           "dans le corps de la DEF imposée "
                           "(jamais au niveau supérieur) ; "
                           "l'affichage ne remplace pas "
                           "l'assignation",
        "retour_form": "_retour assigné dans le corps de la "
                       "DEF imposée ; aucun affichage dans "
                       "la fonction",
        "call_form": "exactement deux CALL au niveau "
                     "supérieur, nom et destination imposés "
                     "(`aire`), arguments exacts dans "
                     "l'ordre demandé, chacun immédiatement "
                     "suivi de l'affichage de la destination "
                     "imposée, aucune autre action de niveau "
                     "supérieur ; aucun appel en expression ; "
                     "renommage, affichage en dur, arguments "
                     "permutés ou appel supplémentaire "
                     "échouent (audits 7878142035/7878220965, "
                     "contrat Ylan 3788343, feu vert Axel "
                     "2026-12-20)",
    },
    "provided_parts_preserved": "contrainte d'isolation "
        "(Ylan 6426774743) : les instructions fournies hors "
        "trous du squelette doivent être préservées telles "
        "quelles (signatures AST, mise en forme tolérée) "
        "dans leur portée et leur ordre, les nœuds "
        "supplémentaires ne vivant que dans les trous ; "
        "une réécriture (ex. commutation des opérandes "
        "d'une assignation fournie sur retour_only) est "
        "classée provided_parts_rewritten, non conforme, "
        "et conditionne component_diagnostic et "
        "full_compliance ; aucun effet de composition ne "
        "s'infère de cas non conformes",
    "separate_diagnostics": ["stop_reason", "tokens",
                             "parser_errors",
                             "extraction_only",
                             "provided_parts_rewritten",
                             "component_isolation_violation",
                             "first_syntax_error_id",
                             "format_only_recoverable_parse",
                             "vm_behavior_class"],
    "secondary_metrics": ["run", "vm_faithful_dev",
                          "imposed_name_compliance",
                          "signature_compliance",
                          "semantic_check_passed",
                          "full_compliance"],
    "full_compliance": "parse AND run AND vm_faithful_dev "
                       "(appel hors exemples inclus) AND "
                       "imposed_name_compliance AND "
                       "signature_compliance AND "
                       "assignment_form AND retour_form AND "
                       "call_form AND provided_parts_preserved "
                       "AND component_isolation "
                       "AND no forbidden construct "
                       "(boucle/condition/DEF supplémentaire/"
                       "UnknownNode), même cas, toutes "
                       "familles ; deux sorties littérales "
                       "sans assignation échouent même si "
                       "les valeurs sont justes",
    "reading_preregistered": "par groupe apparié et "
        "condition : parse puis diagnostic du composant "
        "testé ; composants isolés réussis et combiné échoué "
        "sur le même calcul/arité = indice de composition, "
        "composant isolé échoué = composant à travailler ; "
        "cas provided_parts_rewritten ou en violation "
        "d'isolation du composant exclus de toute "
        "lecture de composition ; pas de généralisation à "
        "partir de 12 cas",
    "exclusions": [
        "les 24 cas du comparatif et les 6 du diagnostic 3+3 "
        "ne sont ni recyclés ni réutilisés comme "
        "entraînement",
        "aucun entraînement avant analyse et nouveau plan "
        "relu par Ylan",
        "Shion reste désactivé par défaut",
        "banc figé fermé",
    ],
    "component_isolation": "audit §3 (7878220965), "
        "négatifs avant toute mesure (Ylan 7878547813, feu "
        "vert Axel 2026-12-20) : dans le trou assignation, "
        "aucune écriture de _retour (celle fournie suit) ; "
        "dans le trou retour, aucune réaffectation de la "
        "variable intermédiaire fournie ni d'autre écriture "
        "que _retour ; en combiné, le _retour final doit "
        "dépendre de la variable intermédiaire demandée "
        "(référencée, sans refaire le calcul depuis les "
        "paramètres). Une violation est classée "
        "component_isolation_violation, diagnostic séparé "
        "des formes brutes, et conditionne "
        "component_diagnostic et full_compliance ; les 9 "
        "variantes (3 par famille) sont des négatifs "
        "committés ; contrat e866577 (Ylan 6427648929) : "
        "chaîne d'intermédiaires vivante sans réécriture "
        "de paramètre ni affectation morte, retour = copie "
        "directe unique de l'intermédiaire, arguments CALL "
        "structurés ancrés (expected_call_args) ; 9 "
        "contrôles supplémentaires rejetés",
    "call_pair_contract": "exactly two top-level calls, "
        "specified arguments in order, each directly "
        "followed by printing its imposed destination",
    "budget": {"retries": 0, "repairs": 0, "training": 0,
               "frozen_bench_access": 0,
               "wall_clock_max_minutes_per_execution": 90},
    "reporting": "agrégats appariés par famille et "
                 "condition ; aucun contenu brut, corrigé, "
                 "poids ou sortie brute publié",
    "journal_diagnostics": "Ylan 6427729108 : même journal "
        "que le lot boucles — premier identifiant d'erreur "
        "UVI assaini brut et normalisé (unique bloc "
        "CRLF/casse, diagnostic seul), "
        "format_only_recoverable_parse et vm_behavior_class "
        "(arrêt/désaccord VM/trace/contrat) ; extraction et "
        "score brut inchangés, aucun message journalisé",
    "gate": "aucune inférence ni entraînement avant revue "
            "Ylan de ce plan et preuve du lanceur à blanc",
}


def _rec(cat, idx, prompt, code, expected, semantic,
         group_id, skeleton, expected_call_args):
    check = verify_code(code, expected)
    if not (check["parse"] and check["run"] and check["vm_agree"]
            and check["output_match"]):
        raise ValueError("référence non vérifiée %s %s"
                         % (cat, check))
    return {
        "id": "triplet-%s-%04d" % (cat, idx), "category": cat,
        "group_id": group_id,
        "tested_component": {
            "assignment_only": "assignment",
            "retour_only": "retour",
            "call_only": "call",
            "triplet_combined": "triplet"}[cat],
        "skeleton": skeleton,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": "```uvi\n" + code + "```"}],
        "expected_output": expected,
        "expected_call_args": [list(a) for a in expected_call_args],
        "imposed_name_applicable": True,
        "required_constructs": list(REQUIRED[cat]),
        "semantic_check": semantic}


def _groups(rng):
    """3 groupes appariés : même nom/signature/calcul/appels
    pour les 4 familles d'un groupe (Ylan 6426697054)."""
    groups = []
    for i in range(PER_CATEGORY):
        k = rng.randint(2, 11)
        x, y = rng.randint(3, 12), rng.randint(2, 9)
        x2, y2 = x + rng.randint(2, 6), y + rng.randint(1, 5)
        extra = (x2 + 3, y2 + 2)
        groups.append({
            "index": i, "fn": _NAMES[i], "k": k,
            "calls": [(x, y), (x2, y2)], "extra": extra})
    return groups


def _reference(group):
    fn, k = group["fn"], group["k"]
    (x, y), (x2, y2) = group["calls"]
    code = (HEADER + "DEF %s(largeur, hauteur) ->\n"
            "    surface = largeur * hauteur\n"
            "    surface = surface + %d\n"
            "    _retour = surface\n"
            "CALL %s(%d, %d) -> aire\n! aire\n"
            "CALL %s(%d, %d) -> aire\n! aire\n"
            % (fn, k, fn, x, y, fn, x2, y2))
    expected = [str(x * y + k), str(x2 * y2 + k)]
    semantic = {"type": "extra_call",
                "args": list(group["extra"]),
                "expected_extra": str(
                    group["extra"][0] * group["extra"][1] + k)}
    return code, expected, semantic


def _skeleton(category, group):
    """Squelette commun : parties non testées déjà écrites,
    trou explicite sur le seul composant testé (combiné :
    corps et appels à écrire). Même squelette dans les deux
    bras rappel/sans rappel."""
    fn, k = group["fn"], group["k"]
    (x, y), (x2, y2) = group["calls"]
    head = HEADER + "DEF %s(largeur, hauteur) ->\n" % fn
    assigns = ("    surface = largeur * hauteur\n"
               "    surface = surface + %d\n" % k)
    retour = "    _retour = surface\n"
    calls = ("CALL %s(%d, %d) -> aire\n! aire\n"
             "CALL %s(%d, %d) -> aire\n! aire\n"
             % (fn, x, y, fn, x2, y2))
    if category == "assignment_only":
        return head + "    ... assignations à écrire ...\n" \
            + retour + calls
    if category == "retour_only":
        return head + assigns \
            + "    ... _retour à écrire ...\n" + calls
    if category == "call_only":
        return head + assigns + retour \
            + "... CALL et affichages à écrire ...\n"
    return head + "    ... corps à écrire ...\n" \
        + "... CALL et affichages à écrire ...\n"


_TASKS = {
    "assignment_only": "remplace la ligne des assignations "
                       "par les assignations dans la "
                       "fonction",
    "retour_only": "remplace la ligne du retour par le "
                   "renseignement de _retour",
    "call_only": "remplace la ligne finale par les deux "
                 "appels et leurs affichages",
    "triplet_combined": "remplace les deux lignes en "
                        "pointillés par le corps de la "
                        "fonction puis les deux appels et "
                        "leurs affichages",
}


def generate_panel(eval_prompt_hashes=(), eval_output_hashes=()):
    rng = random.Random(SEED)
    groups = _groups(rng)
    records = []
    for category in CATEGORIES:
        for group in groups:
            fn, k = group["fn"], group["k"]
            (x, y), (x2, y2) = group["calls"]
            code, expected, semantic = _reference(group)
            skeleton = _skeleton(category, group)
            prompt = _CTX + (
                "La fonction imposée est `DEF %s(largeur, "
                "hauteur)` : elle calcule le produit des "
                "deux côtés, ajoute %d de marge dans une "
                "variable intermédiaire, et renvoie le "
                "total. Appels : (%d, %d) puis (%d, %d), "
                "résultat rangé dans `aire` et affiché à "
                "chaque fois. Complète ce squelette : %s. "
                "Fais renvoyer directement la valeur déjà calculée dans "
                "la variable intermédiaire, sans la recalculer au retour. "
                "Renvoie le programme complet, sans ligne "
                "en pointillés.\n```uvi\n%s```"
                % (fn, k, x, y, x2, y2, _TASKS[category],
                   skeleton))
            records.append(_rec(
                category, group["index"], prompt, code,
                expected, semantic,
                "triplet-group-%04d" % group["index"],
                skeleton, group["calls"]))

    prompts = [r["messages"][1]["content"] for r in records]
    if len(set(prompts)) != len(prompts):
        raise ValueError("doublon exact de prompt dans le lot")
    # Codes de référence volontairement identiques entre les
    # 4 familles d'un groupe : même calcul, même arité.
    ph, oh = set(eval_prompt_hashes), set(eval_output_hashes)
    for r in records:
        if prompt_digest(r["messages"][1]["content"]) in ph:
            raise ValueError("collision prompt éval %s" % r["id"])
        if output_digest(r["expected_output"]) in oh:
            raise ValueError("collision trace éval %s" % r["id"])
    return records


SYNTAX_REMINDERS = {
    "assignment_only": (
        " Rappel ciblé de syntaxe : assignations indentées "
        "dans la fonction, `surface = largeur * hauteur` "
        "puis `surface = surface + n`."),
    "retour_only": (
        " Rappel ciblé de syntaxe : en-tête "
        "`DEF Nom(largeur, hauteur) ->`, corps indenté de "
        "4 espaces, `_retour = surface` dans la fonction."),
    "call_only": (
        " Rappel ciblé de syntaxe : appel "
        "`CALL Nom(largeur, hauteur) -> aire`, puis "
        "affichage `! aire` ; un appel ne s'écrit pas comme "
        "une expression."),
    "triplet_combined": (
        " Rappel ciblé de syntaxe : "
        "`DEF Nom(largeur, hauteur) ->`, assignations "
        "indentées, `_retour = surface`, puis "
        "`CALL Nom(...) -> aire` et `! aire`."),
}


def condition_schedule(records):
    schedule = []
    for index, record in enumerate(records):
        base = record["messages"][1]["content"]
        variants = {
            "no_reminder": base,
            "syntax_reminder": base + SYNTAX_REMINDERS[
                record["category"]],
        }
        order = (["syntax_reminder", "no_reminder"]
                 if index % 2 == 0
                 else ["no_reminder", "syntax_reminder"])
        for position, condition in enumerate(order):
            schedule.append({
                "case_id": record["id"],
                "category": record["category"],
                "condition": condition,
                "position_in_case": position,
                "prompt_sha256": prompt_digest(
                    variants[condition]),
            })
    return schedule


def panel_manifest(records):
    return {
        "version": PANEL_VERSION, "seed": SEED,
        "count": len(records),
        "by_category": {c: sum(1 for r in records
                               if r["category"] == c)
                        for c in CATEGORIES},
        "imposed_name_cases": sum(
            1 for r in records if r["imposed_name_applicable"]),
        "distinct_prompts": len({
            r["messages"][1]["content"] for r in records}),
        "normalized_prompt_templates": len({
            normalized_signature(r["messages"][1]["content"])
            for r in records}),
        "normalized_code_templates": len({
            normalized_signature(r["messages"][2]["content"])
            for r in records}),
        "condition_schedule": condition_schedule(records),
        "protocol_sha256": hashlib.sha256(json.dumps(
            PROTOCOL, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest(),
        "scope": "lot diagnostic distinct figé avant "
                 "génération ; cas du comparatif et du 3+3 "
                 "non recyclés ; mesure ciblée, pas de "
                 "généralisation",
        "cases": [{
            "id": r["id"], "category": r["category"],
            "group_id": r["group_id"],
            "tested_component": r["tested_component"],
            "skeleton_sha256": hashlib.sha256(
                r["skeleton"].encode()).hexdigest(),
            "prompt_sha256": prompt_digest(
                r["messages"][1]["content"]),
            "code_sha256": code_digest(
                r["messages"][2]["content"]),
            "output_sha256": output_digest(r["expected_output"]),
            "prompt_normalized_sha256": normalized_signature(
                r["messages"][1]["content"]),
            "code_normalized_sha256": normalized_signature(
                r["messages"][2]["content"]),
            "expected_call_args_sha256": hashlib.sha256(json.dumps(
                r["expected_call_args"], separators=(",", ":")
            ).encode()).hexdigest(),
            "required_constructs": r["required_constructs"],
            "imposed_name_applicable":
                r["imposed_name_applicable"],
            "semantic_check_type": (r["semantic_check"]["type"]
                                    if r["semantic_check"]
                                    else None),
            "semantic_check_sha256": hashlib.sha256(json.dumps(
                r["semantic_check"], sort_keys=True
            ).encode()).hexdigest(),
        } for r in records]}


def manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()


def _norm_expr(expr):
    """Expression canonique tolérant la mise en forme :
    espaces retirés, ordre des opérandes et parenthèses
    conservés (une commutation reste une réécriture)."""
    return "".join(str(expr).split())


def _node_signature(node, engine):
    if isinstance(node, engine.AssignNode):
        return ("assign", node.var, _norm_expr(node.expr),
                bool(node.is_call))
    if isinstance(node, engine.CallNode):
        return ("call", node.name,
                tuple(_norm_expr(a) for a in node.args),
                node.dest)
    if isinstance(node, engine.PrintNode):
        return ("print", _norm_expr(node.expr))
    if isinstance(node, engine.DefNode):
        return ("def", node.name, tuple(node.params))
    return (type(node).__name__,)


def _provided_parts(record, engine):
    """Parties fournies hors trous, lues du squelette.

    Retourne (en-tête DEF, préfixe/suffixe fournis du corps,
    préfixe/suffixe fournis du niveau supérieur) en
    signatures AST ; le trou de chaque portée est l'écart
    entre préfixe et suffixe (portée sans trou : préfixe =
    tout, suffixe vide, égalité exacte exigée)."""
    lines = record["skeleton"].splitlines()
    kept, body_hole, top_hole = [], None, None
    body_before = top_before = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("DEF "):
            kept.append(line)
            continue
        if stripped.startswith("..."):
            if line[:1] in (" ", "\t"):
                body_hole = body_before
            else:
                top_hole = top_before
            continue
        if not stripped or stripped.startswith("@"):
            kept.append(line)
            continue
        if line[:1] in (" ", "\t"):
            body_before += 1
        else:
            top_before += 1
        kept.append(line)
    placeholder = body_before == 0 and body_hole is not None
    if placeholder:
        # Corps entièrement en trou (combiné) : le parseur
        # exige un corps ; instruction factice retirée
        # ensuite des parties fournies.
        at = next(i for i, line in enumerate(kept)
                  if line.strip().startswith("DEF "))
        kept.insert(at + 1, "    _retour = 0")
    nodes = engine.UVIParser(engine.UVILexer()).parse_program(kept)
    defs = [n for n in nodes if isinstance(n, engine.DefNode)]
    if len(defs) != 1:
        raise ValueError("squelette sans DEF unique: %s"
                         % record["id"])
    body = [_node_signature(n, engine) for n in defs[0].body]
    if placeholder:
        body = body[1:]
    top = [_node_signature(n, engine) for n in nodes
           if not isinstance(n, engine.DefNode)]

    def split(seq, hole):
        if hole is None:
            return seq, [], False
        return seq[:hole], seq[hole:], True

    return (_node_signature(defs[0], engine),
            split(body, body_hole), split(top, top_hole))


def _scope_preserved(candidate, prefix, suffix, has_hole):
    """Préfixe/suffixe fournis intacts, dans l'ordre ; les
    nœuds supplémentaires ne vivent que dans le trou.
    Portée sans trou : égalité exacte."""
    if not has_hole:
        return candidate == prefix
    if len(candidate) < len(prefix) + len(suffix):
        return False
    if candidate[:len(prefix)] != prefix:
        return False
    if suffix and candidate[len(candidate) - len(suffix):] \
            != suffix:
        return False
    return True


def _provided_parts_preserved(record, nodes, engine):
    header, body_parts, top_parts = _provided_parts(
        record, engine)
    defs = [n for n in nodes if isinstance(n, engine.DefNode)]
    if len(defs) != 1:
        return False
    if _node_signature(defs[0], engine) != header:
        return False
    body = [_node_signature(n, engine) for n in defs[0].body]
    top = [_node_signature(n, engine) for n in nodes
           if not isinstance(n, engine.DefNode)]
    return bool(_scope_preserved(body, *body_parts)
                and _scope_preserved(top, *top_parts))


def _copy_target(node, engine):
    """Cible si node est `_retour = <nom>` (copie directe)."""
    if (not isinstance(node, engine.AssignNode) or node.is_call
            or node.var != "_retour"):
        return None
    try:
        rhs = ast.parse(node.expr.strip(), mode="eval").body
    except SyntaxError:
        return None
    return rhs.id if isinstance(rhs, ast.Name) else None


def _live_intermediates(assignments, target, params, engine):
    """Chaîne rectiligne vivante d'intermédiaires (e866577).

    Lecture avant écriture vers l'avant, puis définitions
    suivies à rebours : une réécriture de paramètre, une
    affectation morte/écrasée ou inutilisée échoue, même si
    la VM reste fidèle.
    """
    if not assignments or not target or target in params:
        return False
    known = set(params)
    reads = []
    for node in assignments:
        if (not isinstance(node, engine.AssignNode) or node.is_call
                or node.var == "_retour" or node.var in params):
            return False
        try:
            rhs = ast.parse(node.expr.strip(), mode="eval")
        except SyntaxError:
            return False
        if any(not isinstance(n, (ast.Expression, ast.Name, ast.Load,
                                 ast.Constant, ast.BinOp, ast.UnaryOp,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div,
                                 ast.Mod, ast.UAdd, ast.USub))
               for n in ast.walk(rhs)):
            return False
        deps = {n.id for n in ast.walk(rhs) if isinstance(n, ast.Name)}
        if not deps <= known:
            return False
        reads.append((node.var, deps))
        known.add(node.var)
    if target not in known:
        return False
    live = {target}
    for dst, deps in reversed(reads):
        if dst not in live:
            return False
        live.remove(dst)
        live.update(deps)
    return bool(live) and live <= set(params)


def _component_isolated(record, body, params, engine, call_form):
    """Isolation stricte du composant (contrat e866577).

    - assignment_only / triplet_combined : corps = chaîne
      vivante d'intermédiaires locaux puis copie directe
      unique `_retour = <intermédiaire>` en dernier ;
    - retour_only : exactement une instruction ajoutée au
      préfixe fourni, copie directe de son intermédiaire
      (double écriture de _retour rejetée) ;
    - call_only : contrat de paires CALL exactes.
    """
    category = record["category"]
    if category == "call_only":
        return call_form
    if not body:
        return False
    target = _copy_target(body[-1], engine)
    if category == "retour_only":
        _, (prefix, suffix, has_hole), _ = _provided_parts(record, engine)
        return bool(has_hole and not suffix and prefix
                    and len(body) == len(prefix) + 1
                    and prefix[-1][0] == "assign"
                    and target == prefix[-1][1])
    return _live_intermediates(body[:-1], target, params, engine)


def score_triplet(record, text):
    """Scorer du lot triplet, contrat fixé avant test à blanc
    (Ylan 6426697054). Aucune génération ici.

    - assignment_form : assignations intermédiaires dans le
      corps de la DEF imposée, jamais au niveau supérieur
      (vaut aussi pour le combiné) ;
    - retour_form : _retour assigné dans la DEF imposée,
      aucun affichage dans la fonction ;
    - call_form : exactement deux CALL au niveau
      supérieur, nom et destination imposés (`aire`),
      arguments exacts dans l'ordre demandé, chacun
      immédiatement suivi de l'affichage de la destination
      imposée, aucune autre action de niveau supérieur,
      aucun appel en expression (contrat Ylan 3788343) ;
      renommage, premier affichage en dur, arguments
      permutés ou appel supplémentaire échouent même si la
      trace est juste ; référence absente du record =
      refus fail-closed, pas d'exception non contrôlée ;
    - component_isolation : audit §3 — le trou ne contient
      que le composant demandé (pas d'écriture _retour
      dans le trou assignation, pas de réaffectation dans
      le trou retour, _retour combiné dépendant de
      l'intermédiaire) ; violation classée séparément des
      formes brutes, conditionne component_diagnostic et
      full_compliance ;
    - provided_parts_preserved : contrainte d'isolation
      (Ylan 6426774743) — instructions fournies hors trous
      préservées en signatures AST (mise en forme tolérée,
      commutation d'opérandes = réécriture classée
      provided_parts_rewritten) ; conditionne
      component_diagnostic et full_compliance ;
    - full_compliance : règle explicite du protocole, toutes
      familles ; deux sorties littérales sans assignation et
      les constructions interdites (boucle/condition/DEF
      supplémentaire/UnknownNode) échouent même si les
      valeurs affichées sont justes.
    """
    import re

    import uvi_engine as engine
    from shion_data.dev_evaluator import extract_code

    if record["category"] not in CATEGORIES:
        raise ValueError(
            "catégorie triplet inconnue: %r (fail-closed)"
            % (record["category"],))
    code = extract_code(text or "")
    if code.strip():
        check = verify_code(code, record["expected_output"])
    else:
        check = {"parse": False, "run": False,
                 "vm_agree": False, "output_match": False}
    match = re.search(r"DEF\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
                      record["messages"][1]["content"])
    imposed = match.group(1)
    params = [p.strip() for p in match.group(2).split(",")
              if p.strip()]
    nodes = []
    if check["parse"]:
        try:
            nodes = engine.UVIParser(
                engine.UVILexer()).parse_program(
                    code.splitlines())
        except Exception:
            nodes = []
    defs = [n for n in nodes if isinstance(n, engine.DefNode)]
    imposed_defs = [n for n in defs if n.name == imposed]
    body = imposed_defs[0].body if len(imposed_defs) == 1 else []

    def walk(children):
        for node in children or []:
            yield node
            for field in ("body", "then_block", "else_block"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    yield from walk(sub)

    all_nodes = list(walk(nodes))
    forbidden = bool(
        len(defs) > 1
        or any(isinstance(n, (engine.WhileNode, engine.ForNode,
                              engine.IfNode))
               or type(n).__name__ == "UnknownNode"
               for n in all_nodes))
    intermediate = [
        n for n in body
        if isinstance(n, engine.AssignNode)
        and n.var != "_retour" and not n.is_call
        and any(re.search(r"\b%s\b" % re.escape(p), n.expr)
                or re.search(r"\b%s\b" % re.escape(n.var),
                             n.expr)
                for p in params)]
    top_assignments = [
        n for n in nodes if isinstance(n, engine.AssignNode)]
    assignment_form = bool(
        len(imposed_defs) == 1 and intermediate
        and not top_assignments)
    retour_form = bool(
        len(imposed_defs) == 1
        and any(isinstance(n, engine.AssignNode)
                and n.var == "_retour" for n in body)
        and not any(isinstance(n, engine.PrintNode)
                    for n in body))
    top_calls = [n for n in nodes
                 if isinstance(n, engine.CallNode)
                 and n.name == imposed and n.dest]
    # Destination imposée par la consigne (« résultat rangé
    # dans `aire` ») : sans elle, fail-closed (audit
    # 7878142035 — un renommage affichait juste et passait).
    dest_match = re.search(
        r"résultat rangé dans `([A-Za-z_]\w*)`",
        record["messages"][1]["content"])
    imposed_dest = dest_match.group(1) if dest_match else None
    call_in_expression = any(
        isinstance(n, engine.AssignNode)
        and (n.is_call
             or re.search(r"\b%s\s*\(" % re.escape(imposed),
                          n.expr))
        for n in all_nodes)
    # Contrat de paires exactes (Ylan 3788343 + e866577) :
    # exactement deux paires CALL/affichage, arguments
    # structurés ancrés dans le record (expected_call_args,
    # aucun corrigé parsé, aucun accès côté modèle) ;
    # absence/invalidité = refus fail-closed propre.
    actions = [n for n in nodes
               if not isinstance(
                   n, (engine.DefNode, engine.SignatureNode))]
    expected_calls = record.get("expected_call_args")
    valid_expected = (isinstance(expected_calls, list)
                      and len(expected_calls) == 2
                      and all(isinstance(a, list)
                              and len(a) == len(params)
                              and all(type(v) is int for v in a)
                              for a in expected_calls))
    pairs_ok = valid_expected and len(actions) == 4 and all(
        isinstance(call, engine.CallNode)
        and call.name == imposed and call.dest == imposed_dest
        and tuple(_norm_expr(a) for a in call.args)
            == tuple(str(v) for v in target)
        and isinstance(show, engine.PrintNode)
        and show.expr.strip() == imposed_dest
        for call, show, target in zip(
            actions[::2], actions[1::2], expected_calls))
    call_form = bool(imposed_dest is not None and pairs_ok
                     and not call_in_expression)
    name_ok = bool(len(imposed_defs) == 1 and top_calls)
    signature_ok = bool(
        len(imposed_defs) == 1
        and list(imposed_defs[0].params) == params)
    semantic_ok = False
    if check["parse"] and imposed_defs:
        semantic = record["semantic_check"]
        variant = (code.rstrip("\n")
                   + "\nCALL %s(%s) -> controle_triplet\n"
                     "! controle_triplet\n"
                   % (imposed, ", ".join(
                       str(a) for a in semantic["args"])))
        extra = verify_code(
            variant, list(record["expected_output"])
            + [semantic["expected_extra"]])
        semantic_ok = bool(extra["parse"] and extra["run"]
                           and extra["vm_agree"]
                           and extra["output_match"])
    vm = bool(check["parse"] and check["run"]
              and check["vm_agree"] and check["output_match"]
              and semantic_ok)
    preserved = bool(
        check["parse"]
        and _provided_parts_preserved(record, nodes, engine))
    rewritten = bool(check["parse"] and not preserved)
    isolation = bool(
        check["parse"] and preserved
        and _component_isolated(record, body, params, engine,
                                call_form))
    isolation_violation = bool(check["parse"]
                               and not isolation)
    component = {
        "assignment_only": assignment_form,
        "retour_only": retour_form,
        "call_only": call_form,
        "triplet_combined": bool(assignment_form
                                 and retour_form
                                 and call_form),
    }[record["category"]]
    # Une réécriture des parties fournies n'est pas un
    # succès du composant isolé, même valeurs justes.
    component = bool(component and preserved and isolation)
    full = bool(check["parse"] and check["run"] and vm
                and name_ok and signature_ok
                and assignment_form and retour_form
                and call_form and preserved and isolation
                and not forbidden)
    return {
        "id": record["id"], "category": record["category"],
        "group_id": record["group_id"],
        "parse": bool(check["parse"]),
        "run": bool(check["run"]),
        "vm_faithful_dev": vm,
        "assignment_form": assignment_form,
        "retour_form": retour_form,
        "call_form": call_form,
        "component_diagnostic": bool(component),
        "provided_parts_preserved": preserved,
        "provided_parts_rewritten": rewritten,
        "component_isolation": isolation,
        "component_isolated": isolation,
        "component_isolation_violation":
            isolation_violation,
        "imposed_name_compliance": name_ok,
        "signature_compliance": signature_ok,
        "semantic_check_passed": semantic_ok,
        "forbidden_constructs_present": forbidden,
        "full_compliance": full}
