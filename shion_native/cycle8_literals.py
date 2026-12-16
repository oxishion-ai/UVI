"""Lossless copying of quoted text literals in C8 generation, not code templating."""
from __future__ import annotations

import ast
import json
import re

from shion_native.literals import GENERATION_HEADER, bind, delexicalize

STRING_SLOTS = tuple(f"STRREF{i:02d}" for i in range(8))
_RESERVED = re.compile(r"\bSTRREF[0-9]{2}\b")
_REQUEST = re.compile(r'«([^«»\r\n\\{}]{1,64})»|“([^“”\r\n\\{}]{1,64})”|"([^"\r\n\\{}]{1,64})"')
_QUOTED = re.compile(r""""(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'""")


def bind_code(prompt, *, numbers=True):
    """Lift only explicitly quoted spans; never infer identifiers or outputs."""
    text, strings = prompt, {}
    if prompt.startswith(GENERATION_HEADER) and not _RESERVED.search(prompt):
        def quoted(match):
            value = next(group for group in match.groups() if group is not None)
            if value not in strings and len(strings) < len(STRING_SLOTS):
                strings[value] = STRING_SLOTS[len(strings)]
            return json.dumps(strings[value], ensure_ascii=False) if value in strings else match[0]
        text = GENERATION_HEADER + _REQUEST.sub(quoted,prompt[len(GENERATION_HEADER):])
    text, nums = bind(text) if numbers else (text,{})
    return text, nums, {slot:value for value,slot in strings.items()}


def _text(token):
    try:
        value = ast.literal_eval(token)
    except (SyntaxError,ValueError,TypeError):
        return None
    return value if isinstance(value,str) else None


def encode_code_target(plan, nums, strings):
    forward = {value:slot for slot,value in strings.items()}
    encoded = _QUOTED.sub(lambda match: json.dumps(forward[_text(match[0])])
                          if _text(match[0]) in forward else match[0], plan)
    return delexicalize(encoded, nums) if nums else encoded


def restore_string_slots(plan, strings):
    """Replace only full literal tokens, by re-quoting; fail on unknown/bare slots."""
    def restore(match):
        value = _text(match[0])
        if value in strings:
            return json.dumps(strings[value],ensure_ascii=False)
        if _RESERVED.search(match[0]):
            raise ValueError("Littéral textuel non lié ou intégré à une autre chaîne.")
        return match[0]
    # Check bare tokens on the original text so a substituted literal is never reparsed as a slot.
    if _RESERVED.search(_QUOTED.sub("",plan)):
        raise ValueError("Littéral textuel nu au lieu d’une chaîne.")
    return _QUOTED.sub(restore,plan)
