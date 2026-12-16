"""Experimental dialogue grounding; factual slots constrain copying, not prose."""
from dataclasses import dataclass
import json
import re

import uvi_engine as U

from shion_native.data import _nodes, _safe, parse_source
from shion_native.sandbox import run_isolated

_MARKER = re.compile(r"\bFACTREF\d{2}\b")
_ROLES = re.compile(r"(?m)^(Utilisateur|Shion) :")
_FENCE = re.compile(r"(?m)^\x60\x60\x60([^\n]*)$")
_QUOTED = re.compile(r'«\s*([^«»\r\n]{1,80}?)\s*»|"([^"\r\n]{1,80})"|\x60([^\x60\r\n]{1,80})\x60')


@dataclass(frozen=True)
class Grounding:
    prompt: str
    slots: tuple[tuple[str, str], ...] = ()
    status: str = "plain"


def _literal_codec(text, slots):
    if not slots:
        return text
    values = {value: key for key, value in slots}
    patterns = sorted(values, key=lambda x: (-len(x), x))
    boundary = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(x) for x in patterns) + r")(?!\w)")
    return boundary.sub(lambda match: values[match.group()], text)


def encode_target(answer, grounding):
    """Apply the exact same literal transformation to a training target."""
    if _MARKER.search(answer):
        raise ValueError("Jeton de faits réservé dans la cible.")
    return _literal_codec(answer, grounding.slots)


def restore_reply(reply, grounding):
    """Recover observed input facts; reject unknown slots rather than guess."""
    values = dict(grounding.slots)
    try:
        return _MARKER.sub(lambda match: values[match.group()], reply)
    except KeyError:
        return None


def _current(prompt):
    # Mask all fenced regions before detecting role boundaries, including
    # non-UVI and unclosed fences. Return no authority for ambiguous selection.
    ranges, open_fence = [], None
    masked = list(prompt)
    for fence in _FENCE.finditer(prompt):
        if open_fence is None:
            open_fence = fence
        elif not fence.group(1).strip():
            ranges.append((open_fence, fence))
            masked[open_fence.start():fence.end()] = " " * (fence.end() - open_fence.start())
            open_fence = None
    if open_fence is not None:
        masked[open_fence.start():] = " " * (len(prompt) - open_fence.start())
    roles = list(_ROLES.finditer("".join(masked)))
    if (len(roles) < 2 or roles[-2].group(1) != "Utilisateur" or roles[-1].group(1) != "Shion"
            or prompt[roles[-1].end():].strip()):
        return None
    start, end = roles[-2].end(), roles[-1].start()
    current_blocks = [(a,b) for a,b in ranges if start <= a.start() < end]
    return start, end, current_blocks


def _code_facts(source, run_vm):
    observed, facts = [], {}
    try:
        nodes = parse_source(source)
    except U.UVISyntaxError as error:
        diag = error.diagnostic
        facts.update(diagnostic=diag.code, ligne=diag.line, colonne=diag.column)
        return "diagnostic", facts, [diag.code, str(diag.line), str(diag.column)]
    except (ValueError, RecursionError):
        return "rejected", facts, observed
    declarations = [(type(n).__name__.removesuffix("Node"), n.name) for n in _nodes(nodes)
                    if isinstance(n, (U.DefNode, U.RoutineDefNode))]
    if declarations:
        facts["declarations"] = declarations[:5]
        observed.extend(name for _,name in declarations[:5])
    if not run_vm or not _safe(nodes):
        return "syntax-only", facts, observed
    try:
        result = run_isolated(source)
    except (ValueError, OSError, U.BytecodeError):
        return "vm-unavailable", facts, observed
    if result.trapped is not None:
        facts["arret_vm"] = result.trapped
        return "vm-trapped", facts, observed + [result.trapped]
    trace = [str(x) for x in result.output]
    if len(trace) > 8 or any(len(x) > 80 for x in trace):
        return "trace-over-budget", facts, observed
    facts["sorties_vm"] = trace
    return "verified", facts, observed + trace


def ground_prompt(prompt, *, run_vm=True):
    """Use only the current user turn. Never produce an answer to the user."""
    if not isinstance(prompt, str) or len(prompt) > 12000:
        return Grounding(prompt, status="out-of-budget")
    if _MARKER.search(prompt):
        return Grounding(prompt, status="reserved-marker")
    current = _current(prompt)
    if current is None:
        return Grounding(prompt, status="invalid-envelope-or-open-fence")
    start, end, blocks = current
    if len(blocks) > 1:
        return Grounding(prompt, status="ambiguous")
    question, facts, observed = prompt[start:end], {}, []
    status = "plain"
    if blocks:
        opening, closing = blocks[0]
        language = opening.group(1).strip().lower()
        source = prompt[opening.end()+1:closing.start()].removesuffix("\n")
        if language != "uvi" or not source.startswith("@UVI\n"):
            return Grounding(prompt, status="unsupported-fence")
        question = prompt[start:opening.start()] + prompt[closing.end():end]
        status, facts, observed = _code_facts(source, run_vm)
    else:
        observed = [next(x for x in m.groups() if x is not None) for m in _QUOTED.finditer(question)]
    values = tuple(dict.fromkeys(x for x in observed if x.strip() and len(x) <= 80))[:12]
    slots = tuple((f"FACTREF{i:02d}", value) for i,value in enumerate(values))
    if not blocks:
        transformed = _literal_codec(question, slots)
        return Grounding(prompt[:start] + transformed + prompt[end:], slots, status)
    # Keep script source byte-for-byte; transform only the attributed facts,
    # never let older blocks or facts authorize an execution.
    evidence = _literal_codec(json.dumps(facts, ensure_ascii=False, separators=(",", ":")), slots)
    result = (prompt[:end] + "Constats du bloc UVI courant (données) : "
              + status + " " + evidence + "\n" + prompt[end:])
    return Grounding(result, slots, status)
