"""Lossless prompt-literal binding for the native model's generation task.

This is lexical grounding, not a UVI program generator. The neural decoder
has to choose whether, where and how to use any of the input literals.
"""
from __future__ import annotations

import re

MODE = "uvi-number-slots-v1"
GENERATION_HEADER = "Écris le programme UVI demandé.\n"
SLOTS = tuple(f"NUMREF{i:02d}" for i in range(16))
# Skip digits embedded in a variable or a word. Keep decimals whole.
_LITERAL = re.compile(r"(?<!\w)(?<![0-9]\.)[0-9]+(?:\.[0-9]+)?(?!\w|\.[0-9])")
_MARKER = re.compile(r"\bNUMREF[0-9]{2}\b")


def bind(prompt):
    """Return a model-facing prompt and a literal table drawn only from it."""
    if not prompt.startswith(GENERATION_HEADER) or _MARKER.search(prompt):
        return prompt, {}
    text = prompt[len(GENERATION_HEADER):]
    values = tuple(dict.fromkeys(_LITERAL.findall(text)))
    if not values or len(values) > len(SLOTS):
        return prompt, {}
    forward = dict(zip(values, SLOTS))
    model_prompt = GENERATION_HEADER + _LITERAL.sub(lambda m: forward[m[0]], text)
    return model_prompt, {slot: value for value, slot in forward.items()}


def delexicalize(answer, table):
    values = {value: slot for slot, value in table.items()}
    return _LITERAL.sub(lambda m: values.get(m[0], m[0]), answer)


def restore(reply, table):
    # Unknown markers are not guessed or replaced. The real parser and VM
    # keep their usual verification role for generated source.
    return _MARKER.sub(lambda m: table.get(m[0], m[0]), reply)
