"""Public, hand-written synthetic syntax witnesses; not an evaluation lot."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Witness:
    label: str
    script: str
    output: tuple[str, ...]


VALID = (
    Witness("constant_stride", """@UVI
DEF FormeAlpha(a) ->
    x = 1
    %% a > 0 ->
        x = x + 7
        a = a - 1
    _retour = x
CALL FormeAlpha(2) -> p
! p
""", ("15",)),
    Witness("no_initialization", """@UVI
DEF FormeBeta(b) ->
    %% b < 0 ->
        b = b + 3
    _retour = b
CALL FormeBeta(2) -> q
! q
""", ("2",)),
    Witness("parenthesis", """@UVI
DEF FormeGamma(a, b) ->
    x = 2
    %% a > b ->
        a = a - 1
        x = (x + 1) * 2
    _retour = x
CALL FormeGamma(4, 2) -> p
! p
""", ("14",)),
    Witness("negative_arithmetic", """@UVI
DEF FormeDelta(a) ->
    x = -2
    %% a != 0 ->
        x = x - 3
        a = a - 1
    x = x + 1
    _retour = x
CALL FormeDelta(3) -> r
! r
""", ("-10",)),
    Witness("two_calls", """@UVI
DEF FormeEpsilon(a, b, c) ->
    %% a > b ->
        a = a - c
    _retour = a
CALL FormeEpsilon(9, 4, 2) -> r
! r
CALL FormeEpsilon(1, 3, 2) -> s
! s
""", ("3", "1")),
    Witness("modulo_test", """@UVI
DEF FormeZeta(a) ->
    %% a >= 4 ->
        a = a - 4
    _retour = a % 3
CALL FormeZeta(10) -> r
! r
""", ("2",)),
)

_s = VALID[0].script
INVALID = {
    "missing_header": _s.removeprefix("@UVI\n"),
    "fenced": "```uvi\n" + _s + "```\n",
    "leading_prose": "Voici le code :\n" + _s,
    "trailing_prose": _s + "Explication\n",
    "missing_def_arrow": _s.replace("DEF FormeAlpha(a) ->", "DEF FormeAlpha(a)"),
    "inline_def_body": _s.replace("DEF FormeAlpha(a) ->\n    x = 1", "DEF FormeAlpha(a) -> x = 1"),
    "python_colon": _s.replace("DEF FormeAlpha(a) ->", "DEF FormeAlpha(a):"),
    "missing_while_arrow": _s.replace("%% a > 0 ->", "%% a > 0"),
    "inline_while_body": _s.replace("%% a > 0 ->\n        x", "%% a > 0 -> x"),
    "unindented_loop_body": _s.replace("        x = x + 7", "    x = x + 7"),
    "empty_loop_body": _s.replace("        x = x + 7\n        a = a - 1\n", ""),
    "tab_indent": _s.replace("    %%", "\t%%"),
    "missing_return": _s.replace("    _retour = x\n", ""),
    "missing_print": _s.replace("! p\n", ""),
    "truncated": _s[:_s.index("    %%") + 5],
    "legacy_pipe": _s.replace("x = x + 7\n        a", "x = x + 7 | a"),
    "admin": _s.replace("    x = 1", "    @admin ->"),
    "markdown_fence_after": _s + "```\n",
}

# These intentionally demonstrate what structural decoding cannot establish.
# Duplicate parameters pass the character grammar but not the UVI parser.
# A changed constant can pass both and produce the wrong result.
LIMITS = {
    "duplicate_parameter": VALID[0].script.replace("FormeAlpha(a)", "FormeAlpha(a, a)", 1),
    "wrong_arithmetic": VALID[0].script.replace("x = x + 7", "x = x + 8"),
}
