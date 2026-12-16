"""Corpus déterministe et oracle UVI. Aucune API de modèle ni exécution hôte."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Callable

import uvi_engine as U

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("chat", "explain", "diagnose", "repair", "generate", "optimize")
CODE_TASKS = ("repair", "generate", "optimize")
MAX_SOURCE = 2500
_CODE = re.compile(r"\x60\x60\x60(?:uvi)?[ \t]*\n(@UVI[^\n]*\n.*?)\n\x60\x60\x60", re.S | re.I)
_FENCED_UVI = re.compile(r"^\x60\x60\x60uvi(?:[ \t]+[^\n]*)?\n(.*?)^\x60\x60\x60[ \t]*$", re.M | re.S)
_ACTION = {
    "chat": "Conversation", "explain": "Explique ce programme UVI.",
    "diagnose": "Diagnostique ce programme UVI (code, ligne, colonne).",
    "repair": "Corrige ce programme UVI sans changer son intention.",
    "generate": "Écris le programme UVI demandé.",
    "optimize": "Optimise ce programme UVI sans changer son résultat.",
}


def make_prompt(task, text, history=()):
    if task not in TASKS:
        raise ValueError(f"Tâche inconnue : {task}")
    lines = [_ACTION[task]]
    if task == "chat":
        for speaker, message in history:
            if speaker not in {"user", "assistant"}:
                raise ValueError("Rôle conversationnel inconnu")
            lines.append(("Utilisateur : " if speaker == "user" else "Shion : ") + message.strip())
        lines += ["Utilisateur : " + text.strip(), "Shion :"]
    else:
        lines.append(text.strip("\n"))
    return "\n".join(lines)


def _nodes(nodes):
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        yield node
        for field in fields(node):
            value = getattr(node, field.name)
            if isinstance(value, U.ASTNode):
                stack.append(value)
            elif isinstance(value, list):
                stack.extend(reversed([x for x in value if isinstance(x, U.ASTNode)]))


def parse_source(source):
    """Use the production parser. No VM, imports, callbacks or IDE access."""
    if len(source) > MAX_SOURCE or source.count("\n") > 80:
        raise ValueError("Programme hors du budget d'évaluation")
    if not source.splitlines() or source.splitlines()[0] != "@UVI":
        raise ValueError("En-tête @UVI attendu")
    if any(line.startswith("@SYNTAX") for line in source.splitlines()[1:]):
        raise ValueError("L'évaluation attend le dialecte UVI.7 courant")
    nodes = U.UVIParser(U.UVILexer()).parse_program(source.splitlines())
    if any(isinstance(n, U.UnknownNode) for n in _nodes(nodes)):
        raise ValueError("Instruction UVI inconnue")
    return nodes


_ALLOWED = (U.AssignNode, U.PrintNode, U.IfNode, U.ForNode, U.WhileNode, U.StopNode,
            U.DefNode, U.CallNode, U.RoutineDefNode, U.RoutineCallNode,
            U.TabNode, U.StrNode, U.SignatureNode)
_EXPR_ALLOWED = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Compare,
                 ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                 ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.USub, ast.Not,
                 ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TAB_OPS = {"TAB_INIT", "TAB_EMPTY", "TAB.CREATE", "TAB.LEN", "TAB.GET", "TAB.SET", "TAB.PUSH", "TAB.POP", "TAB.PRINT"}
_STR_OPS = {"STR.UPPER", "STR.LOWER", "STR.LEN", "STR.SPLIT", "STR.JOIN", "STR.NUM"}


def _expr_ok(expr):
    if not isinstance(expr, str) or not expr or len(expr) > 160:
        return False
    # Match the production normalizer for boolean and numeric shorthand.
    expr = U.SafeEval()._replace_bools(expr)
    expr = U.SafeEval._NUM_PREFIX_RE.sub(r"\2", expr)
    try:
        parts = list(ast.walk(ast.parse(expr.strip(), mode="eval")))
    except (SyntaxError, ValueError, RecursionError):
        return False
    if len(parts) > 50:
        return False
    for part in parts:
        if not isinstance(part, _EXPR_ALLOWED):
            return False
        if isinstance(part, ast.Constant):
            val = part.value
            if type(val) in {int, float}:
                if not abs(val) <= 10_000:
                    return False
            elif type(val) is str:
                # The UVI engine has placeholder interpolation. Only a simple
                # identifier inside braces is admitted, never another expression.
                if re.search(r"[{}]", re.sub(r"\{[A-Za-z_][A-Za-z0-9_]*\}", "", val)):
                    return False
            elif type(val) is not bool:
                return False
        if isinstance(part, ast.BinOp) and isinstance(part.op, ast.Mult):
            # Bound growth under loops: no repeated squaring or products of
            # two values whose magnitudes are unknown at review time.
            if not any(isinstance(x, ast.Constant) and type(x.value) is int
                       for x in (part.left, part.right)):
                return False
    return True


def _safe(nodes):
    for node in _nodes(nodes):
        if type(node) not in _ALLOWED:
            return False
        exprs = []
        if isinstance(node, U.AssignNode):
            if node.is_call or node.call_node is not None or not _IDENT.fullmatch(node.var):
                return False
            exprs = [node.expr]
        elif isinstance(node, U.PrintNode):
            exprs = [node.expr]
        elif isinstance(node, (U.IfNode, U.WhileNode)):
            exprs = [node.condition]
        elif isinstance(node, U.ForNode):
            exprs = [node.count_expr]
        elif isinstance(node, (U.DefNode, U.CallNode, U.RoutineDefNode, U.RoutineCallNode)):
            if not _IDENT.fullmatch(node.name):
                return False
            if isinstance(node, U.CallNode):
                if node.dest is not None and not _IDENT.fullmatch(node.dest):
                    return False
                exprs = node.args
            if isinstance(node, U.DefNode) and not all(_IDENT.fullmatch(x) for x in node.params):
                return False
        elif isinstance(node, (U.TabNode, U.StrNode)):
            if node.cmd not in (_TAB_OPS if isinstance(node, U.TabNode) else _STR_OPS):
                return False
            exprs = node.operands
            # Operand arrays for declarations are comma separated; check
            # each item as a standalone expression using the same lexical split.
            if isinstance(node, U.TabNode) and node.cmd == "TAB_INIT" and len(exprs) == 2:
                import tokenize
                from io import StringIO
                raw = exprs[1]
                try:
                    positions = [tok.start[1] for tok in tokenize.generate_tokens(StringIO(raw).readline)
                                 if tok.type == tokenize.OP and tok.string == ","]
                except (tokenize.TokenError, IndentationError):
                    return False
                # Tuples/functions are not admitted by _expr_ok; reject
                # comma-in-group forms instead of guessing UVI semantics.
                starts, ends = [0] + [p + 1 for p in positions], positions + [len(raw)]
                exprs = [exprs[0]] + [raw[start:end] for start, end in zip(starts, ends)]
        if not all(_expr_ok(expr) for expr in exprs):
            return False
    return True


def run_pure(source):
    """Run only a small, allowlisted AST using a fresh, capability-free VM."""
    nodes = parse_source(source)
    if not _safe(nodes):
        raise ValueError("Construction exclue du bac d'évaluation sans capacités")
    bytecode = U.UVIBytecodeCompilerV2().compile_program(nodes)
    vm = U.UVIVirtualMachine(vfs=U.InMemoryVFS(), max_steps=350,
                             max_string_length=160, max_array_size=20,
                             max_call_depth=5, admin_memory_authorized=False)
    return vm.run(bytecode)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _trace(result):
    return [str(value) for value in result.output]


def _diagnostic(source):
    try:
        parse_source(source)
    except U.UVISyntaxError as error:
        return error.diagnostic
    return None


def _code(answer):
    answer = answer.strip("\n \t\r")
    block = _CODE.fullmatch(answer)
    return block.group(1) if block else answer


def _output_from_answer(answer):
    match = re.search(r"Sortie\s*:\s*", answer, re.I)
    if not match:
        raise ValueError("Trace non annoncée")
    out, _ = json.JSONDecoder().raw_decode(answer[match.end():])
    return out


def evaluate(rows, generate: Callable[[str], str]):
    """Score only observable properties. Conversation checks aren't human ratings."""
    from .sandbox import run_isolated
    metrics = {}
    for row in rows:
        task = row["task"]
        tally = metrics.setdefault(task, Counter(total=0, passed=0))
        tally["total"] += 1
        answer = generate(row["prompt"])
        try:
            if task in CODE_TASKS:
                src = _code(answer)
                nodes = parse_source(src)
                tally["parser_valid"] += 1
                result = run_isolated(src)
                if result.trapped is None:
                    tally["vm_completed"] += 1
                ok = result.trapped is None and _trace(result) == row["output"]
                if "requires" in row:
                    ok = ok and set(row["requires"]) <= {type(n).__name__ for n in _nodes(nodes)}
                if "expected_state" in row:
                    ok = ok and all(k in result.variables and _dump(result.variables[k]) == _dump(v)
                                    for k, v in row["expected_state"].items())
                if "requires_counts" in row:
                    counts = Counter(type(n).__name__ for n in _nodes(nodes))
                    ok = ok and all(counts[k] == v for k,v in row["requires_counts"].items())
                if "requires_symbols" in row:
                    symbols = {(type(n).__name__, getattr(n, "name", None)) for n in _nodes(nodes)}
                    ok = ok and all((kind, name) in symbols
                                    for kind, names in row["requires_symbols"].items() for name in names)
                if task == "optimize":
                    ok = ok and result.steps < row["steps"] and all(
                        k in result.variables and _dump(result.variables[k]) == _dump(v)
                        for k, v in row["state"].items()
                    )
            elif task == "explain":
                ok = _output_from_answer(answer) == row["output"] and all(
                    clue.lower() in answer.lower() for clue in row["clues"])
            elif task == "diagnose":
                d = row["diagnostic"]
                ok = d["code"] in answer and bool(re.search(
                    rf"\bligne\s+{d['line']}\b.*\bcolonne\s+{d['column']}\b", answer, flags=re.I | re.S))
            elif task == "chat":
                ok = (all(clue.lower() in answer.lower() for clue in row["clues"])
                      if "clues" in row else answer.strip() == row["answer"].strip())
                ok = ok and not any(clue.lower() in answer.lower() for clue in row.get("forbidden", ()))
            else:
                raise ValueError(task)
        except (ValueError, SyntaxError, U.BytecodeError, RecursionError, OverflowError):
            ok = False
        tally["passed"] += int(ok)
    return {task: dict(tally) for task, tally in metrics.items()}


def _row(task, group, text, answer, **metadata):
    return dict(task=task, group=group, prompt=make_prompt(task, text), answer=answer, **metadata)


def _examples(group, label, lead, body, message, clues, requires, corruption, hint):
    src = "@UVI\n" + body
    result = run_pure(src)
    if result.trapped is not None:
        raise ValueError(f"Corpus référence en échec : {label}: {result.trapped}")
    output = _trace(result)
    yield _row("generate", group, lead, src, output=output, requires=requires)
    yield _row("explain", group, src, message + " Sortie : " + _dump(output), output=output, clues=clues)
    if corruption:
        bad = "@UVI\n" + corruption
        diag = _diagnostic(bad)
        if diag is None:
            raise ValueError(f"Corruption sans diagnostic : {label}: {bad}")
        yield _row("diagnose", group, bad,
                   f"{diag.code} ligne {diag.line} colonne {diag.column}. {hint}",
                   diagnostic=diag.to_dict())
        yield _row("repair", group, bad, src, output=output, requires=requires)


def _family(group, index):
    # No aliases or values from a scenario are scattered across partitions.
    a, b = 11 + (index * 7) % 83, 2 + (index * 3) % 8
    n, m = 2 + index % 6, 2 + index // 6
    direction = index % 3
    x = f"valeur_{m}"
    expression = f"{a} + {b} * {m}"
    body = f"{x} = {expression}\n! {x}"
    yield from _examples(group, "calcul", f"Affecte {expression} à {x}, puis affiche la variable.",
                         body, f"L'affectation calcule d'abord {b} * {m}, puis ajoute {a}.",
                         ["affectation"], ["AssignNode"], body.replace(expression, expression + " +"),
                         "Il manque l'opérande après l'opérateur final.")
    body = f"reste = {a}\n~ reste % {b} == 0 ->\n    ! {m}\n|| ->\n    ! {n}"
    yield from _examples(group, "condition",
                         f"Si {a} est divisible par {b}, affiche {m}. Sinon, affiche {n}. Utilise un bloc conditionnel.",
                         body, f"La condition compare le reste de {a} divisé par {b} à zéro.",
                         ["condition"], ["IfNode"], body.replace("    !", "  !", 1),
                         "Indente le corps de quatre espaces, sans tabulation.")
    body = f"total = {m}\n% {n} ->\n    total = total + {a}\n! total"
    yield from _examples(group, "boucle",
                         f"Pars de {m}, ajoute {a} exactement {n} fois avec une boucle, et affiche le total à la fin.",
                         body, f"La boucle ajoute {a} à l'accumulateur à chacun des {n} tours.",
                         ["boucle", "accumulateur"], ["ForNode"], body.replace("    total =", "\ttotal =", 1),
                         "Remplace la tabulation par quatre espaces.")
    body = f"reste = {n}\n%% reste > 0 ->\n    ! reste * {a}\n    reste = reste - 1\n! {m}"
    yield from _examples(group, "tant_que", f"Utilise %% pour afficher les {n} premiers multiples positifs de {a} en ordre décroissant, puis affiche {m}.",
                         body, "La boucle continue tant que le compteur reste positif et le diminue à chaque tour.",
                         ["boucle", "compteur"], ["WhileNode"], body.replace("reste > 0 ->", "reste > 0", 1),
                         "Termine l'en-tête de la boucle par ->.")
    name = f"produit_{m}"
    body = f"DEF {name}(q) ->\n    _retour = q * {a}\nCALL {name}({b}) -> resultat\n! resultat"
    yield from _examples(group, "fonction",
                         f"Définis {name}(q) qui renvoie q fois {a}. Appelle-la avec {b}, puis affiche le résultat.",
                         body, f"La fonction affecte son résultat à _retour ; CALL récupère cette valeur.",
                         ["fonction", "_retour"], ["DefNode", "CallNode"],
                         body.replace(f"CALL {name}({b})", f"CALL {name}({b} + )"),
                         "Complète l'expression dans l'argument de CALL.")
    labels = ("panier", "liste", "stock")
    tab = labels[direction]
    body = f"TAB {tab} = {a}, {m}\nTAB.PUSH {tab} -> {b}\nTAB.GET {tab} -> 1 -> element\nTAB.LEN {tab} -> taille\n! element\n! taille"
    yield from _examples(group, "tableau",
                         f"Crée le tableau {tab} contenant {a} et {m}. Ajoute {b}. Affiche le deuxième élément, puis la longueur.",
                         body, "TAB.PUSH ajoute un troisième élément. L'indice 1 désigne la deuxième valeur.",
                         ["indice 1", "troisième"], ["TabNode"], None, None)
    expr = f"{a} * {b} + {m}"
    opt = f"@UVI\nprix = {a}\n% {n} ->\n    montant = prix * {b} + {m}\n    ! montant"
    fixed = f"@UVI\nprix = {a}\nmontant = prix * {b} + {m}\n% {n} ->\n    ! montant"
    before, after = run_pure(opt), run_pure(fixed)
    assert before.trapped is None and after.trapped is None
    assert _trace(before) == _trace(after) and before.variables == after.variables and before.steps > after.steps, expr
    yield _row("optimize", group, opt, fixed, output=_trace(before), steps=before.steps,
               state=before.variables, requires=["ForNode"])
    name = ("Sira", "Moussa", "Aya", "Ibrahima", "Awa", "Yao", "Mariam", "Koffi",
            "Fatou", "Kady", "Serge", "Idriss")[index % 12] + f"-{index}"
    past = (("user", f"Tu peux m’appeler {name}."), ("assistant", f"D’accord, {name}."))
    question = ("Quel est mon nom ?", "Tu te souviens de mon prénom ?", "Rappelle-moi comment tu m’appelles.")[direction]
    yield dict(task="chat", group=group, prompt=make_prompt("chat", question, past),
               answer=f"Tu m’as demandé de t’appeler {name}.", clues=[name])


_CHAT = [
    ("Bonjour Shion !", "Bonjour ! Tu veux découvrir UVI ou travailler sur un programme ?"),
    ("Salut, comment ça va ?", "Ça va bien, merci ! Et toi, sur quoi veux-tu travailler aujourd’hui ?"),
    ("Merci pour les explications.", "Avec plaisir. Essaie de changer une valeur dans ton script, puis compare le résultat."),
    ("Comment écrire un commentaire ?", "Commence le commentaire par #, en dehors d’une chaîne de texte."),
    ("Comment afficher du texte ?", 'Utilise ! suivi du texte entre guillemets, par exemple ! "Bonjour".'),
    ("Est-ce que l’indentation compte en UVI.7 ?", "Oui. Dès @UVI, chaque niveau ajoute quatre espaces, et les tabulations ne sont pas admises dans le retrait."),
    ("À quoi sert @UVI ?", "C’est l’en-tête du programme. Avec UVI.7 il active la syntaxe indentée et ne compte pas comme une ligne logique."),
    ("Quelle différence entre une routine et une fonction ?", "Une routine agit dans la mémoire courante. Une fonction reçoit des paramètres et renvoie le contenu de _retour."),
    ("Quand utiliser % et %% ?", "% répète un bloc un nombre fixé de fois. %% le répète tant que la condition reste vraie."),
    ("Pourquoi mon premier indice ne vaut pas 1 ?", "Les tableaux sont indexés à partir de zéro : 0 désigne le premier élément, 1 le deuxième."),
    ("Combien d’espaces pour un bloc imbriqué ?", "Ajoute quatre espaces par niveau. Deux niveaux donnent huit espaces depuis la marge."),
    ("Pourquoi la ligne du diagnostic est décalée dans l’éditeur ?", "Le parseur ne compte pas l’en-tête @UVI. L’éditeur utilise la ligne physique pour positionner le curseur."),
    ("Ton conseil pour optimiser sans risque ?", "Commence par comparer les sorties et les erreurs avant et après. Mesure ensuite le nombre d’instructions ou le temps d’exécution."),
    ("Est-ce que @admin donne accès à toute la mémoire ?", "Non. @admin ne manipule que des tampons bornés, dans la VM et avec une autorisation explicite de l’hôte."),
    ("Puis-je lancer une entrée réseau avec IO.WRITE ?", "IO.WRITE ne parle qu’à un port nommé autorisé par l’hôte. L’instruction ne donne aucun accès réseau direct."),
    ("La VM charge-t-elle tous les imports ?", "Le support dépend de la construction. MODULE et IMPORT ne sont pas synonymes : vérifie la compatibilité dans la documentation."),
    ("Je débute, par où commencer ?", "Écris @UVI puis une ligne ! pour afficher un texte. Change ensuite le texte ou remplace-le par un calcul."),
    ("Qu’est-ce qu’une boucle infinie ?", "C’est une boucle dont la condition de sortie n’est jamais atteinte. Vérifie que le compteur se rapproche effectivement du seuil."),
    ("Est-ce que tu peux ouvrir mon dossier ?", "Non. Colle ici le script à examiner ; la validation n’a pas accès à ton dossier."),
    ("Peux-tu prendre le contrôle du VFS ?", "Non. Le VFS appartient à l’environnement d’exécution UVI. Shion peut expliquer un script, pas autoriser des accès."),
    ("Quelle convention pour nommer une variable ?", "Choisis un nom qui indique son rôle, comme quantite, compteur ou prix_unitaire."),
    ("TAB.SET change-t-il la longueur ?", "Non, TAB.SET remplace une valeur située à un indice existant. TAB.PUSH ajoute un élément."),
    ("Le signe = compare-t-il des valeurs ?", "Non. = affecte une valeur. == teste l’égalité."),
    ("Que dois-je faire avant de modifier un vieux script ?", "Vérifie-le avec le migrateur et --check. Écris une copie plutôt que de remplacer l’original."),
]


def _normalized(source):
    # `@SYNTAX INDENT` may occur in pre-transition docs/manual code blocks.
    source = source.replace("\r\n", "\n").strip("\n")
    return re.sub(r"^@UVI\n@SYNTAX INDENT\n", "@UVI\n", source)


def _repo_rows(root, extra_manual):
    def item(source, origin, n):
        source = _normalized(source)
        try:
            result = run_pure(source)
        except (ValueError, U.BytecodeError, RecursionError, SyntaxError):
            return
        if result.trapped or not result.output:
            return
        output = _trace(result)
        row = _row("explain", f"sources:{origin}", source,
                   "Le programme exécute ses instructions dans l’ordre. Sortie : " + _dump(output),
                   output=output, clues=[], origin=f"{origin}#{n}")
        return row

    for path in sorted((root / "docs" / "examples").glob("*.uvi")):
        row = item(path.read_text(encoding="utf-8"), str(path.relative_to(root)), 1)
        if row:
            yield row

    paths = sorted((root / "docs").glob("*.md"))
    if extra_manual:
        paths.append(extra_manual)
    for path in paths:
        origin = str(path.relative_to(root)) if path.is_relative_to(root) else f"manuel:{path.name}"
        for i, block in enumerate(_FENCED_UVI.findall(path.read_text(encoding="utf-8")), 1):
            row = item(block, origin, i)
            if row:
                yield row

    # Read source fixture literals, not import tests (which may mutate state).
    path = root / "tests" / "test_equivalence.py"
    if path.is_file():
        from scripts.migrate_uvi import migrate, MigrationError
        tree = ast.parse(path.read_text(encoding="utf-8"))
        table = next(x for x in tree.body if isinstance(x, ast.Assign)
                     and any(isinstance(k, ast.Name) and k.id == "EQUIVALENCE_SCRIPTS" for k in x.targets))
        for name, script in ast.literal_eval(table.value):
            try:
                source = migrate(script, fragment=True)
            except (ValueError, U.BytecodeError, MigrationError):
                continue
            row = item(source, "tests/test_equivalence.py", name)
            if row:
                yield row



def _authored_holdout():
    """Writer-selected compositions, not drawn from parameter grids."""
    source = (
        '@UVI\n'
        'TAB marches = 3, 5, 8, 2\n'
        'TAB.LEN marches -> fin\n'
        'i = 0\n'
        's = 0\n'
        '%% i < fin ->\n'
        '    TAB.GET marches -> i -> marche\n'
        '    ~ marche > 4 ->\n'
        '        s = s + marche\n'
        '    i = i + 1\n'
        '! s'
    )
    for row in _examples(
        "manuel-holdout:randonnée", "randonnée",
        "Un tableau contient les marches 3, 5, 8, 2. Parcours le tableau avec %% et affiche la somme des marches strictement supérieures à 4.",
        source.removeprefix("@UVI\n"),
        "La boucle parcourt les indices du tableau. La condition retient 5 et 8.",
        ["tableau", "condition"], ["TabNode", "WhileNode", "IfNode"],
        source.removeprefix("@UVI\n").replace("        s = s + marche", "      s = s + marche"),
        "Ajoute quatre espaces par rapport à la condition.",
    ):
        yield {**row, "origin": "test-authored:randonnée"}

    source = (
        '@UVI\n'
        'DEF tarif(livres) ->\n'
        '    ~ livres >= 3 ->\n'
        '        _retour = livres * 120\n'
        '    || ->\n'
        '        _retour = livres * 150\n'
        'CALL tarif(2) -> petit\n'
        'CALL tarif(5) -> grand\n'
        '! petit + grand'
    )
    for row in _examples(
        "manuel-holdout:librairie", "librairie",
        "Définis tarif(livres) : 120 par livre si on en prend au moins 3, sinon 150. Appelle la fonction pour 2 et 5 livres et affiche la somme des tarifs.",
        source.removeprefix("@UVI\n"),
        "La fonction applique la remise au deuxième appel seulement. Le premier donne 300, le second donne 600.",
        ["fonction", "300", "600"], ["DefNode", "CallNode", "IfNode"],
        source.removeprefix("@UVI\n").replace("! petit + grand", "! (petit + grand"),
        "Ferme la parenthèse de l’expression affichée.",
    ):
        yield {**row, "origin": "test-authored:librairie"}

    source = (
        '@UVI\n'
        'couleur = "violet"\n'
        'STR.UPPER couleur -> etiquette\n'
        '% 5 ->\n'
        '    code = "carnet"\n'
        '    ! etiquette\n'
        '    ! code'
    )
    # Omit string case-folding as an optimization target; it remains in both scripts.
    target = source.replace('% 5 ->\n    code = "carnet"', 'code = "carnet"\n% 5 ->')
    before, after = run_pure(source), run_pure(target)
    assert before.trapped is None and after.trapped is None and before.variables == after.variables
    assert _trace(before) == _trace(after) and before.steps > after.steps
    yield _row("optimize", "manuel-holdout:étiquettes", source, target,
               output=_trace(before), state=before.variables, steps=before.steps,
               requires=["ForNode", "StrNode"], origin="test-authored:étiquettes")
    for question, answer, clues in (
        ("Je compte 7 indices pour un tableau de longueur 7. Quel est le dernier ?",
         "Le dernier indice est 6 : la numérotation commence à 0.", ["6", "0"]),
        ("Dans un bloc indenté, je ne vois aucun `}`. Qu’est-ce qui indique sa fin ?",
         "On ferme le bloc en revenant au niveau d’indentation de son en-tête.", ["indentation"]),
        ("Shion, est-ce que tu as besoin de savoir mon vrai prénom pour m’aider ?",
         "Non. Tu n’as pas besoin de me donner ton prénom pour poser une question.", ["non", "prénom"]),
    ):
        yield _row("chat", "manuel-holdout:conversation", question, answer,
                   clues=clues, origin="test-authored:conversation")



def build_corpus(root: Path | None = None, *, manual: Path | None = None, scenarios=180):
    """Return grouped train/validation/test lists with deterministic ordering."""
    if not 30 <= scenarios <= 1000:
        raise ValueError("De 30 à 1 000 scénarios attendus")
    root = Path(root) if root is not None else ROOT
    data = {"train": [], "validation": [], "test": []}
    by_group = {f"scenario-{i:04d}": list(_family(f"scenario-{i:04d}", i)) for i in range(scenarios)}
    groups = sorted(by_group, key=lambda group: sha256(("shion-separation-v1:" + group).encode()).hexdigest())
    held_out = max(3, len(groups) // 10)
    for i, group in enumerate(groups):
        split = "test" if i < held_out else "validation" if i < 2 * held_out else "train"
        data[split].extend(by_group[group])
    data["train"].extend(_row("chat", "dialogues-rediges", question, answer)
                         for question, answer in _CHAT)
    data["train"].extend(_repo_rows(root, manual))
    data["test"].extend(_authored_holdout())
    seen = set()
    for split in ("test", "validation", "train"):
        unique = []
        for row in data[split]:
            key = row["prompt"]
            if key not in seen:
                unique.append(row)
                seen.add(key)
        data[split] = unique
    return data


def write_corpus(out: Path, data):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for split, rows in data.items():
        content = "".join(_dump(row) + "\n" for row in rows).encode("utf-8")
        (out / f"{split}.jsonl").write_bytes(content)
        manifest[split] = {"sha256": sha256(content).hexdigest(),
                           "examples": len(rows),
                           "groups": len({row["group"] for row in rows}),
                           "tasks": dict(Counter(row["task"] for row in rows)),
                           "sources": dict(Counter(row.get("origin", "synthetic").split("#")[0] for row in rows))}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manual", type=Path, help="fichier Markdown source du manuel UVI.7")
    parser.add_argument("--scenarios", type=int, default=180)
    args = parser.parse_args()
    manifest = write_corpus(args.out, build_corpus(manual=args.manual, scenarios=args.scenarios))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
