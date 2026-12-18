"""Exécution contrainte du code produit par un modèle (EVAL-ONLY).

Le code candidat est du code non fiable : il n'est jamais parsé ni
exécuté dans le processus du harnais. Chaque programme part dans un
sous-processus frais (`python -I -B eval_v7/constrained.py`) qui :

1. applique une allowlist AST stricte AVANT toute exécution — seuls
   les nœuds purs du langage sont admis (affectation, affichage,
   conditions, boucles, fonctions/routines, tableaux et chaînes en
   mémoire). Tout effet d'hôte est refusé : entrée clavier, disque,
   ports texte, dessin, clavier, import/module, paquets, blocs
   ``@admin``/mémoire, Shion, sommeil, apprentissage, snippets, pipes
   et nœuds inconnus ;
2. borne les expressions (types de nœuds Python admis, taille,
   constantes) — aucun appel, attribut, indice ou compréhension ;
3. s'impose des limites de processus (CPU, mémoire virtuelle, taille
   de fichier, aucun core dump) là où ``resource`` est disponible,
   plus des limites moteur (pas VM, profondeur d'appel, taille de
   tableau/chaîne) et un plafond sur la sortie capturée ;
4. exécute dans un VFS en mémoire avec un hôte sans capacités
   (aucune entrée, aucun canevas), tree-walker puis VM, et renvoie
   sorties, diagnostics et état final typé en JSON borné.

Le processus parent borne en outre le temps mural (timeout), la
taille du code soumis et celle de la réponse du worker. Si la
plateforme ne permet pas l'isolation (pas de ``resource``), le
worker refuse d'exécuter plutôt que de dégrader en silence.

La vérification des programmes de *référence* du générateur reste
séparée (``eval_v7.generator.verify_code``, en processus, code
confiant) : ce module-ci ne sert qu'aux sorties de modèle.
"""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

MAX_CODE_CHARS = 8000
MAX_CODE_LINES = 200
MAX_NODES = 400
MAX_EXPR_CHARS = 300
MAX_EXPR_NODES = 80
MAX_CONSTANT_ABS = 1_000_000
MAX_OUTPUT_LINES = 200
MAX_OUTPUT_CHARS = 10_000
MAX_VARIABLES = 100
WORKER_TIMEOUT_S = 5.0
WORKER_CPU_S = 3
WORKER_MEMORY_BYTES = 256 * 1024 * 1024
MAX_WORKER_STDOUT = 64_000

_ROOT = Path(__file__).resolve().parent.parent
# Identifiants UVI : Unicode (quantité, témoin, _retour…), pas ASCII seul.
_IDENT = re.compile(r"(?:[^\W\d]|_)\w*\Z", re.UNICODE)
_PLACEHOLDER = re.compile(r"\{(?:[^\W\d]|_)\w*\}", re.UNICODE)

_TAB_OPS = {"TAB_INIT", "TAB_EMPTY", "TAB.CREATE", "TAB.LEN", "TAB.GET",
            "TAB.SET", "TAB.PUSH", "TAB.POP", "TAB.DEL", "TAB.PRINT"}
_STR_OPS = {"STR.UPPER", "STR.LOWER", "STR.LEN", "STR.SPLIT", "STR.JOIN",
            "STR.NUM", "STR.CONTAINS", "STR.STARTS", "STR.ENDS",
            "STR.INDEX", "STR.REPLACE", "STR.SLICE", "STR.TRIM"}
_EXPR_NODES = (ast.Expression, ast.Constant, ast.Name, ast.Load,
               ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
               ast.GtE, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp,
               ast.USub, ast.UAdd, ast.Not, ast.BinOp, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


def _ensure_root() -> None:
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))


def _expr_ok(expr) -> bool:
    if not isinstance(expr, str) or not expr.strip() \
            or len(expr) > MAX_EXPR_CHARS:
        return False
    _ensure_root()
    import uvi_engine as engine
    normalized = engine.SafeEval()._replace_bools(expr)
    normalized = engine.SafeEval._NUM_PREFIX_RE.sub(r"\2", normalized)
    try:
        tree = ast.parse(normalized.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    parts = list(ast.walk(tree))
    if len(parts) > MAX_EXPR_NODES:
        return False
    for part in parts:
        if not isinstance(part, _EXPR_NODES):
            return False
        if isinstance(part, ast.Name) and not _IDENT.fullmatch(part.id):
            return False
        if isinstance(part, ast.Constant):
            value = part.value
            if type(value) is bool:
                continue
            if type(value) in (int, float):
                if not math.isfinite(value) \
                        or abs(value) > MAX_CONSTANT_ABS:
                    return False
            elif type(value) is str:
                if len(value) > 500:
                    return False
                # Interpolation {var} simple uniquement.
                if re.search(r"[{}]", _PLACEHOLDER.sub("", value)):
                    return False
            else:
                return False
    return True


def _tab_init_operands(operands) -> Optional[List[str]]:
    """`TAB t = 1, "a,b", x` : découper hors chaînes/parenthèses."""
    if len(operands) != 2:
        return None
    raw = operands[1]
    items, depth, quote, start = [], 0, "", 0
    for i, ch in enumerate(raw):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append(raw[start:i])
            start = i + 1
    if quote or depth != 0:
        return None
    items.append(raw[start:])
    return [operands[0]] + [item.strip() for item in items]


def allowlist_error(nodes) -> str:
    """'' si l'AST est dans l'allowlist, sinon la raison du refus."""
    _ensure_root()
    import uvi_engine as engine
    allowed = (engine.AssignNode, engine.PrintNode, engine.IfNode,
               engine.WhileNode, engine.ForNode, engine.StopNode,
               engine.DefNode, engine.CallNode, engine.RoutineDefNode,
               engine.RoutineCallNode, engine.TabNode, engine.StrNode,
               engine.SignatureNode)
    stack, seen = list(nodes or []), 0
    while stack:
        node = stack.pop()
        seen += 1
        if seen > MAX_NODES:
            return "AST trop grand (allowlist)"
        if type(node) not in allowed:
            return "nœud hors allowlist : %s" % type(node).__name__
        for field in ("then_block", "else_block", "body"):
            children = getattr(node, field, None)
            if isinstance(children, list):
                stack.extend(children)
        exprs: List[str] = []
        if isinstance(node, engine.AssignNode):
            if node.is_call or node.call_node is not None \
                    or not _IDENT.fullmatch(node.var or ""):
                return "affectation hors allowlist"
            exprs = [node.expr]
        elif isinstance(node, engine.PrintNode):
            exprs = [node.expr]
        elif isinstance(node, (engine.IfNode, engine.WhileNode)):
            exprs = [node.condition]
        elif isinstance(node, engine.ForNode):
            exprs = [node.count_expr]
        elif isinstance(node, (engine.DefNode, engine.CallNode,
                               engine.RoutineDefNode,
                               engine.RoutineCallNode)):
            if not _IDENT.fullmatch(node.name or ""):
                return "nom hors allowlist"
            if isinstance(node, engine.DefNode) and not all(
                    _IDENT.fullmatch(p or "") for p in node.params):
                return "paramètre hors allowlist"
            if isinstance(node, engine.CallNode):
                if node.dest is not None \
                        and not _IDENT.fullmatch(node.dest):
                    return "destination hors allowlist"
                exprs = list(node.args)
        elif isinstance(node, (engine.TabNode, engine.StrNode)):
            ops = _TAB_OPS if isinstance(node, engine.TabNode) \
                else _STR_OPS
            if node.cmd not in ops:
                return "opération hors allowlist : %s" % node.cmd
            operands = list(node.operands or [])
            if isinstance(node, engine.TabNode) \
                    and node.cmd == "TAB_INIT":
                split = _tab_init_operands(operands)
                if split is None:
                    return "initialisation de tableau hors allowlist"
                operands = split
            if not operands or not _IDENT.fullmatch(operands[0] or ""):
                return "opérande hors allowlist"
            # Le dernier opérande des formes `-> dest` est un nom de
            # variable, pas une expression : ne le valider comme
            # expression que s'il n'est pas un identifiant nu en
            # position de destination connue.
            exprs = operands[1:]
            if exprs and _IDENT.fullmatch(exprs[-1] or "") \
                    and node.cmd not in ("TAB_INIT", "TAB.PUSH",
                                         "TAB.SET", "TAB.DEL"):
                exprs = exprs[:-1]
        if not all(_expr_ok(expr) for expr in exprs):
            return "expression hors allowlist"
    return ""


def encode_value(value, _depth=0):
    """Valeur finale typée, JSON-sûre et bornée (int ≠ float ≠ bool)."""
    if _depth > 4:
        return {"type": "truncated", "value": None}
    if type(value) is bool:
        return {"type": "bool", "value": value}
    if type(value) is int:
        if abs(value) > 10 ** 18:
            return {"type": "int", "value": str(value)[:64]}
        return {"type": "int", "value": value}
    if type(value) is float:
        return {"type": "float",
                "value": value if math.isfinite(value) else repr(value)}
    if type(value) is str:
        return {"type": "str", "value": value[:1000]}
    if isinstance(value, (list, tuple)):
        return {"type": "list",
                "value": [encode_value(v, _depth + 1)
                          for v in list(value)[:200]]}
    if isinstance(value, dict):
        return {"type": "dict",
                "value": {str(k)[:100]: encode_value(v, _depth + 1)
                          for k, v in list(value.items())[:50]}}
    return {"type": type(value).__name__, "value": str(value)[:200]}


def _run_in_worker(code: str) -> dict:
    """Parse + allowlist + tree-walker + VM. Worker uniquement."""
    _ensure_root()
    import uvi_engine as engine
    result = {"parse": False, "allowlisted": False, "run": False,
              "output": [], "diagnostics": [], "variables": {},
              "vm_output": [], "vm_trapped": None, "vm_completed": False,
              "vm_variables": {},
              "constructs": {}, "error": ""}
    try:
        nodes = engine.UVIParser(engine.UVILexer()).parse_program(
            code.splitlines())
    except Exception as exc:
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
        return result
    unknown = [n for n in _walk(nodes)
               if type(n).__name__ == "UnknownNode"]
    if unknown:
        result["error"] = "UnknownNode: %r" % getattr(unknown[0], "raw", "")
        return result
    result["parse"] = True
    result["constructs"] = _constructs(engine, nodes)
    refusal = allowlist_error(nodes)
    if refusal:
        result["error"] = refusal
        return result
    result["allowlisted"] = True

    limits = engine.UVIResourceLimits(max_array_size=200,
                                      max_string_length=1000,
                                      max_call_depth=20)
    host = _CappedHost(engine)
    moteur = engine.UVIEngine(host, engine.InMemoryVFS(), limits=limits)
    try:
        moteur.run_sequence(code.splitlines())
    except Exception as exc:
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
        result["output"] = list(host.sortie)
        return result
    result["output"] = list(host.sortie)
    result["diagnostics"] = [
        {"kind": e.kind, "line": e.line, "message": str(e.message)[:200]}
        for e in moteur.last_errors]
    result["run"] = not result["diagnostics"] and not host.overflow
    if host.overflow:
        result["error"] = "sortie trop grande (plafond du harnais)"
    elif result["diagnostics"]:
        result["error"] = result["diagnostics"][0]["message"]
    result["variables"] = {
        str(k): encode_value(v)
        for k, v in list(moteur.memoire.items())[:MAX_VARIABLES]}

    try:
        bytecode = engine.UVIBytecodeCompilerV2().compile_program(nodes)
        vm = engine.UVIVirtualMachine(
            vfs=engine.InMemoryVFS(), limits=limits, max_steps=50_000,
            admin_memory_authorized=False)
        vm_result = vm.run(bytecode)
        result["vm_output"] = [str(x)[:1000]
                               for x in vm_result.output[:MAX_OUTPUT_LINES]]
        result["vm_trapped"] = (None if vm_result.trapped is None
                                else str(vm_result.trapped)[:200])
        # Preuve explicite de fin d'exécution VM (revue Ylan PR #11,
        # faux positif 0148) : vm_trapped=None est aussi la valeur
        # par défaut quand rien n'a tourné (parse refusé, allowlist,
        # interpréteur en échec) ; seul un vm.run() revenu sans trap
        # pose vm_completed, avec le nombre de pas exécutés.
        result["vm_completed"] = vm_result.trapped is None
        result["vm_steps"] = int(vm_result.steps)
        result["vm_variables"] = {
            str(k): encode_value(v)
            for k, v in list((vm_result.variables or {}).items())
            [:MAX_VARIABLES]}
    except Exception as exc:
        result["vm_trapped"] = "%s: %s" % (type(exc).__name__, exc)
    return result


def _constructs(engine, nodes) -> dict:
    """Constructions présentes dans l'AST (indicateur structurel
    séparé, revue Ylan PR #3) : boucles (dont imbrication réelle),
    définitions et appels de fonction par nom. Purement descriptif :
    ne conditionne ni l'exécution ni aucun verdict de fidélité."""
    found = {"loop": False, "for_loop": False, "while_loop": False,
             "nested_loops": False, "function_defs": [],
             "function_calls": []}

    def visit(children, loop_depth):
        for node in children or []:
            depth = loop_depth
            if isinstance(node, (engine.ForNode, engine.WhileNode)):
                found["loop"] = True
                found["for_loop" if isinstance(node, engine.ForNode)
                      else "while_loop"] = True
                if loop_depth:
                    found["nested_loops"] = True
                depth = loop_depth + 1
            elif isinstance(node, engine.DefNode):
                if node.name not in found["function_defs"]:
                    found["function_defs"].append(node.name)
            elif isinstance(node, engine.CallNode):
                if node.name not in found["function_calls"]:
                    found["function_calls"].append(node.name)
            for field in ("then_block", "else_block", "body"):
                sub = getattr(node, field, None)
                if isinstance(sub, list):
                    visit(sub, depth)

    visit(nodes, 0)
    return found


def _walk(nodes):
    stack = list(nodes or [])
    while stack:
        node = stack.pop()
        yield node
        for field in ("then_block", "else_block", "body"):
            children = getattr(node, field, None)
            if isinstance(children, list):
                stack.extend(children)


def _CappedHost(engine):
    class CappedHost(engine.HeadlessHost):
        def __init__(self):
            super().__init__()
            self.overflow = False
            self._chars = 0

        def log(self, text, level="info"):
            if level == "info":
                self._chars += len(str(text))
                if len(self.sortie) >= MAX_OUTPUT_LINES \
                        or self._chars > MAX_OUTPUT_CHARS:
                    self.overflow = True
                    return
            super().log(text, level)

    return CappedHost()


def run_constrained(code: str,
                    timeout_s: float = WORKER_TIMEOUT_S) -> dict:
    """Exécute un programme candidat dans un sous-processus contraint.

    Ne lève jamais pour du code candidat fautif : tout refus, timeout
    ou crash du worker est rapporté dans le dict retourné."""
    failure = {"parse": False, "allowlisted": False, "run": False,
               "output": [], "diagnostics": [], "variables": {},
               "vm_output": [], "vm_trapped": None, "vm_completed": False,
              "vm_variables": {},
               "constructs": {}, "error": "", "constrained": True}
    if not isinstance(code, str) or len(code) > MAX_CODE_CHARS \
            or code.count("\n") > MAX_CODE_LINES:
        failure["error"] = "code trop grand pour le harnais contraint"
        return failure
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
            input=json.dumps({"code": code}), encoding="utf-8",
            capture_output=True, cwd=str(_ROOT),
            env={"LC_ALL": "C.UTF-8"},
            timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        failure["error"] = "timeout du processus contraint"
        return failure
    except (OSError, UnicodeError) as exc:
        failure["error"] = "processus contraint indisponible : %s" % exc
        return failure
    if proc.returncode != 0 or len(proc.stdout) > MAX_WORKER_STDOUT:
        failure["error"] = ("processus contraint interrompu "
                            "(code %s)" % proc.returncode)
        return failure
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        failure["error"] = "réponse illisible du processus contraint"
        return failure
    if not isinstance(payload, dict):
        failure["error"] = "réponse illisible du processus contraint"
        return failure
    failure.update(payload)
    failure["constrained"] = True
    return failure


def _apply_rlimits() -> bool:
    try:
        import resource
    except ImportError:
        return False
    try:
        resource.setrlimit(resource.RLIMIT_CPU,
                           (WORKER_CPU_S, WORKER_CPU_S + 1))
        resource.setrlimit(resource.RLIMIT_AS,
                           (WORKER_MEMORY_BYTES, WORKER_MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if hasattr(resource, "RLIMIT_NOFILE"):
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except (ValueError, OSError):
        return False
    return True


def _worker() -> int:
    if not _apply_rlimits():
        # Pas d'isolation processus possible : refuser, ne pas dégrader.
        print(json.dumps({"parse": False, "allowlisted": False,
                          "run": False, "output": [], "diagnostics": [],
                          "variables": {}, "vm_output": [],
                          "vm_trapped": None, "vm_completed": False,
                          "vm_variables": {},
                          "error": "limites de processus indisponibles "
                                   "sur cette plateforme"}))
        return 0
    try:
        request = json.loads(sys.stdin.read(MAX_CODE_CHARS * 4))
        code = request["code"]
        if not isinstance(code, str) or len(code) > MAX_CODE_CHARS:
            raise ValueError("code hors budget")
    except Exception:
        return 1
    try:
        payload = _run_in_worker(code)
    except Exception as exc:  # fail closed à la frontière non fiable
        payload = {"parse": False, "allowlisted": False, "run": False,
                   "output": [], "diagnostics": [], "variables": {},
                   "vm_output": [], "vm_trapped": None,
                   "vm_completed": False, "vm_variables": {},
                   "error": "%s: %s" % (type(exc).__name__, exc)}
    text = json.dumps(payload, ensure_ascii=False)
    if len(text.encode("utf-8")) > MAX_WORKER_STDOUT:
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker())
