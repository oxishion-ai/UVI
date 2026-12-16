"""Experimental output layout for neural code generation, not a UVI parser."""
from __future__ import annotations

import re

LAYOUT_MODE = "uvi-indent-tokens-v1"
HEADER = "@UVI\n"
LEVELS = 9
MARGINS = tuple(f"UVIMARGIN{i}" for i in range(LEVELS))
_MARK = re.compile(r"^UVIMARGIN([0-8])")
_BLOCK = re.compile(r"^(?:%%?\s|~\s|\|\|\s|DEF\s|\*[\w]+\s|@admin\s)")


def pack_layout(source):
    """Emit one depth token per nonempty line of an authored @UVI program."""
    if not source.startswith(HEADER):
        raise ValueError("En-tête @UVI requis pour l'encodage du retrait.")
    body = []
    for line in source[len(HEADER):].splitlines():
        if not line.strip():
            continue
        lead = len(line) - len(line.lstrip(" "))
        if lead % 4 or lead // 4 >= LEVELS or line[lead:].startswith("\t"):
            raise ValueError("Retrait du programme hors du schéma expérimental.")
        body.append(MARGINS[lead // 4] + line[lead:])
    return HEADER + "\n".join(body)


def unpack_layout(output):
    """Translate depth tokens only. Never change instructions or expressions."""
    lines = []
    for line in output.split("\n"):
        match = _MARK.match(line)
        lines.append(" " * (4 * int(match[1])) + line[match.end():] if match else line)
    return "\n".join(lines)


def opens_block(body):
    return body.rstrip().endswith("->") and bool(_BLOCK.match(body))


class Layout:
    """Track only line boundaries and indentation of the decoder's output."""

    def __init__(self):
        self.depth = 0
        self.expect_margin = True
        self.must_enter = False
        self.has_body = False
        self.line = []

    def margins(self):
        if self.must_enter:
            return (self.depth + 1,) if self.depth + 1 < LEVELS else ()
        return range(self.depth + 1)

    def put_margin(self, depth):
        self.depth = depth
        self.expect_margin = False
        self.line = []

    def content(self, token):
        self.line.append(token)

    def newline(self, decode):
        self.has_body = True
        self.must_enter = opens_block(decode(self.line))
        self.expect_margin = True
