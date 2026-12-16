"""Small bounded plan format compiled into UVI; never grants capabilities."""
from __future__ import annotations

import re
import uvi_engine as U

from .data import _safe, parse_source
from .literals import GENERATION_HEADER

PLAN_MODE = "uvi-plan-v1"
PLAN_HEADER = "Rédige un plan UVI exécutable.\n"
_IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
_SIMPLE = {"REP": "%", "WHILE": "%%", "IF": "~"}
_ERRORS = (ValueError, SyntaxError, U.BytecodeError, U.UVISyntaxError, RecursionError)


def plan_prompt(prompt):
    if not prompt.startswith(GENERATION_HEADER):
        raise ValueError("Tâche de génération UVI attendue.")
    return PLAN_HEADER + prompt[len(GENERATION_HEADER):]


def lower_plan(plan):
    """Compile structurally, then use the real UVI parser and pure AST policy."""
    if len(plan) > 2500 or len(plan.splitlines()) > 64 or "\r" in plan or "\t" in plan:
        raise ValueError("Plan hors budget.")
    lines = ["@UVI"]
    blocks = []
    def emit(source):
        lines.append("    " * len(blocks) + source)

    for line in plan.strip().splitlines():
        if line != line.strip() or not line:
            raise ValueError("Une instruction non indentée par ligne.")
        op, _, arg = line.partition(" ")
        if op in _SIMPLE or op == "DEF":
            if not arg or len(blocks) == 6:
                raise ValueError("Bloc incomplet ou trop profond.")
            emit(f"{_SIMPLE.get(op, op)} {arg} ->")
            blocks.append(op)
        elif op == "ELSE" and not arg:
            if not blocks or blocks.pop() != "IF":
                raise ValueError("ELSE sans IF correspondant.")
            emit("|| ->")
            blocks.append("ELSE")
        elif op == "END" and not arg:
            if not blocks:
                raise ValueError("END sans bloc.")
            blocks.pop()
        elif op in {"OUT","CALL"} and arg:
            if op == "CALL":
                call, sep, dest = arg.partition(" => ")
                if sep and not re.fullmatch(_IDENT,dest):
                    raise ValueError("Destination d'appel invalide.")
                emit("CALL " + call + (" -> " + dest if sep else ""))
            else:
                emit("! " + arg)
        elif op == "STOP" and not arg:
            emit("STOP")
        elif op in {"SET", "TAB", "GET", "PUSH", "LEN", "PUT", "POP"} and arg:
            name, _, rest = arg.partition(" ")
            if not re.fullmatch(_IDENT, name):
                raise ValueError("Identifiant invalide.")
            if op == "TAB":
                emit("TAB " + name + " = " + rest if rest else "TAB.CREATE " + name)
            elif not rest:
                raise ValueError("Argument manquant.")
            elif op == "SET":
                emit(name + " = " + rest)
            elif op in {"PUSH","LEN","POP"}:
                if op != "PUSH" and not re.fullmatch(_IDENT,rest):
                    raise ValueError("Destination invalide.")
                emit(f"TAB.{op} {name} -> {rest}")
            else:
                index, sep, value = rest.partition(" => ")
                if not sep or not index or not value or op == "GET" and not re.fullmatch(_IDENT,value):
                    raise ValueError("Accès tableau mal formé.")
                emit(f"TAB.{'SET' if op == 'PUT' else 'GET'} {name} -> {index} -> {value}")
        else:
            raise ValueError(f"Opération non admise : {op}")
    if blocks or len(lines) == 1:
        raise ValueError("Plan incomplet.")
    source = "\n".join(lines)
    try:
        if not _safe(parse_source(source)):
            raise ValueError("Le plan sort du sous-ensemble sans capacités.")
    except _ERRORS as e:
        raise ValueError("Source refusée par le parseur ou le contrôle AST.") from e
    return source


def from_source(source):
    """Encode an existing capability-free training reference, not user intent."""
    nodes = parse_source(source)
    if not _safe(nodes):
        raise ValueError("Source hors du sous-ensemble planifiable.")
    lines = []
    def walk(seq):
        for n in seq:
            if isinstance(n, U.SignatureNode):
                continue
            if isinstance(n, U.AssignNode):
                lines.append(f"SET {n.var} {n.expr}")
            elif isinstance(n, U.PrintNode):
                lines.append(f"OUT {n.expr}")
            elif isinstance(n, U.StopNode):
                lines.append("STOP")
            elif isinstance(n, U.CallNode):
                lines.append(f"CALL {n.name}({', '.join(n.args)})" + (f" => {n.dest}" if n.dest else ""))
            elif isinstance(n, U.IfNode):
                lines.append(f"IF {n.condition}")
                walk(n.then_block)
                if n.else_block:
                    lines.append("ELSE")
                    walk(n.else_block)
                lines.append("END")
            elif isinstance(n, (U.ForNode, U.WhileNode, U.DefNode)):
                if isinstance(n, U.ForNode):
                    lines.append(f"REP {n.count_expr}")
                elif isinstance(n, U.WhileNode):
                    lines.append(f"WHILE {n.condition}")
                else:
                    lines.append(f"DEF {n.name}({', '.join(n.params)})")
                walk(n.body)
                lines.append("END")
            elif isinstance(n, U.TabNode):
                args = n.operands
                if n.cmd in {"TAB_INIT", "TAB_EMPTY", "TAB.CREATE"}:
                    lines.append("TAB " + " ".join(args))
                elif n.cmd in {"TAB.LEN","TAB.PUSH","TAB.POP"}:
                    lines.append(n.cmd[4:] + " " + " ".join(args))
                elif n.cmd in {"TAB.GET","TAB.SET"}:
                    lines.append(("GET" if n.cmd.endswith("GET") else "PUT") + f" {args[0]} {args[1]} => {args[2]}")
                else:
                    raise ValueError("Tableau hors schéma.")
            else:
                raise ValueError("Instruction hors schéma.")
    walk(nodes)
    plan = "\n".join(lines)
    lower_plan(plan)
    return plan
