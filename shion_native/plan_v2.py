"""Experimental plan dialect extending v1; all final code passes UVI's AST gate."""
import re

import uvi_engine as U

from .constrained import PlanConstraint
from .data import _safe, parse_source
from .plan import _ERRORS, _IDENT, _SIMPLE, lower_plan

_STR_ARITY = {"STR.LEN": 2, "STR.UPPER": 2, "STR.LOWER": 2, "STR.NUM": 2,
              "STR.SPLIT": 3, "STR.JOIN": 3}
_OPEN = {*_SIMPLE, "DEF", "ROUTINE"}
_PLAIN = {"SET", "OUT", "TAB", "GET", "PUSH", "LEN", "PUT", "POP",
          "CALL", "STOP", "RUN", *_STR_ARITY}


def lower_plan_v2(plan):
    """Reuse the v1 structural emitter without feeding it new operations."""
    if not isinstance(plan, str) or len(plan) > 2500 or len(plan.splitlines()) > 64:
        raise ValueError("Plan hors budget.")
    lines = plan.removesuffix("\n").split("\n")
    if (lines != plan.splitlines() or any(not line or line.strip() != line for line in lines)
            or any(ord(ch) < 32 and ch != "\n" for ch in plan)):
        raise ValueError("Séparateurs ou indentation de plan invalides.")
    skeleton, substitutions = [], {}
    for line in lines:
        op, _, arg = line.partition(" ")
        replacement = None
        placeholder = "OUT 0"
        if op == "STOP" and not arg:
            replacement = "@STOP"
        elif op in {"ROUTINE", "RUN"}:
            if not re.fullmatch(_IDENT, arg):
                raise ValueError("Nom de routine invalide.")
            replacement = "*" + arg + (" ->" if op == "ROUTINE" else "")
            if op == "ROUTINE":
                placeholder = f"DEF {arg}()"
        elif op in _STR_ARITY:
            operands = arg.split(" => ")
            if len(operands) != _STR_ARITY[op] or not re.fullmatch(_IDENT, operands[-1]):
                raise ValueError("Arguments de chaîne invalides.")
            replacement = op + " " + " -> ".join(operands)
        if replacement is not None:
            substitutions[len(skeleton)] = replacement
            skeleton.append(placeholder)
        else:
            skeleton.append(line)
    base = lower_plan("\n".join(skeleton)).splitlines()
    source_lines = iter(base[1:])
    yield_lines = ["@UVI"]
    for index,line in enumerate(skeleton):
        if line.strip() and line != "END":
            lowered = next(source_lines)
            yield_line = substitutions.get(index)
            if yield_line is not None:
                lowered = " " * (len(lowered) - len(lowered.lstrip(" "))) + yield_line
            yield_lines.append(lowered)
    source = "\n".join(yield_lines)
    try:
        if not _safe(parse_source(source)):
            raise ValueError("Plan v2 hors sous-ensemble sans capacités.")
    except _ERRORS as exc:
        raise ValueError("Source v2 refusée par le parseur UVI.") from exc
    return source


class PlanConstraintV2(PlanConstraint):
    def _validate_lines(self, complete):
        stack = []
        for line in complete:
            if not line or line.strip() != line:
                raise ValueError("Ligne de plan v2 mal formée.")
            op, _, arg = line.partition(" ")
            if op in _OPEN:
                if not arg or len(stack) >= 6:
                    raise ValueError("Bloc incomplet.")
                stack.append(op)
            elif op == "ELSE" and not arg:
                if not stack or stack[-1] != "IF":
                    raise ValueError("ELSE sans IF.")
                stack[-1] = op
            elif op == "END" and not arg:
                if not stack:
                    raise ValueError("END sans bloc.")
                stack.pop()
        if complete:
            scratch = ["OUT 0"] if complete[-1].partition(" ")[0] in _OPEN | {"ELSE"} else []
            probe = (*complete, *scratch, *(["END"] * len(stack)))
            lower_plan_v2(self._restore("\n".join(probe)))
        return tuple(stack)

    def accepts(self, raw):
        try:
            *lines, tail = self._decode(raw).split("\n")
            if len(lines) >= 64 or len(tail) > 160:
                return False
            stack = self._closed(tuple(lines))
            options = set(_PLAIN) | (_OPEN if len(stack) < 6 else set())
            if stack:
                options.add("END")
                if stack[-1] == "IF":
                    options.add("ELSE")
            op, space, _ = tail.partition(" ")
            if space:
                return op in options - {"ELSE", "END", "STOP"}
            if op in options & {"ELSE", "END", "STOP"}:
                self._closed((*lines, op))
            return (any(candidate.startswith(op) for candidate in options)
                    and len(tail.encode()) == len(raw.rsplit(b"\n", 1)[-1]))
        except ValueError:
            return False

    def finish(self, raw):
        try:
            decoded = self._decode(raw, final=True).removesuffix("\n")
            if any(not l or l != l.strip() for l in decoded.split("\n")):
                return ""
            plan = self._restore(decoded)
            lower_plan_v2(plan)
            return plan
        except ValueError:
            return ""


def from_source_v2(source):
    """Encode an existing reference, including v2 routine/string operations."""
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
            elif isinstance(n, U.RoutineCallNode):
                lines.append(f"RUN {n.name}")
            elif isinstance(n, U.RoutineDefNode):
                lines.append(f"ROUTINE {n.name}")
                walk(n.body)
                lines.append("END")
            elif isinstance(n, U.StrNode) and n.cmd in _STR_ARITY:
                lines.append(n.cmd + " " + " => ".join(n.operands))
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
    lower_plan_v2(plan)
    return plan
