"""Private, bounded format/parser observation; no raw source in its result.

This is a view of the existing gate and parser, not a repair or new parser.
Positions use physical 1-based lines/columns, including the UVI header.
A missing position is null, never guessed. No message, token, source name,
AST, traceback, or output is persisted by this module.
"""
MAX_BYTES = 8192
MAX_POSITION = MAX_BYTES + 2
FORMAT_CODES = frozenset({
    "FORMAT_OK", "FORMAT_EMPTY", "FORMAT_ENCODING", "FORMAT_SIZE",
    "FORMAT_FENCED", "FORMAT_HEADER_LINE", "FORMAT_HEADER_MISSING",
})
# Exhaustive for the pinned C0 parser's emitted structured codes, not the
# bootstrap-only EXPR_DEPTH/EXPR_CHAIN_UNSUPPORTED.
NATIVE_CODES = frozenset({
    "SOURCE_HEADER", "INDENT_SYNTAX", "INDENT_TAB", "INDENT_WIDTH",
    "INDENT_DEPTH", "INDENT_DEDENT", "INDENT_UNEXPECTED",
    "BLOCK_BODY_EXPECTED", "BLOCK_HEADER_ARROW", "BLOCK_ELSE_ORPHAN",
    "BLOCK_ELSE_HEADER", "BLOCK_INLINE_SEPARATOR", "BLOCK_HEADER_UNKNOWN",
    "EXPR_EXPECTED", "EXPR_WHILE_CALL_UNSUPPORTED", "EXPR_UNEXPECTED_TOKEN",
    "EXPR_INVALID", "EXPR_UNCLOSED_PAREN", "EXPR_UNMATCHED_PAREN",
    "EXPR_UNCLOSED_STRING",
})
PARSE_CODES = NATIVE_CODES | {
    "PARSE_OK", "PARSE_NOT_EVALUATED", "PARSE_UNKNOWN_NODE",
    "PARSE_OTHER_DIAGNOSTIC", "PARSE_EXCEPTION",
}
# Only literal engine messages map to extra stable detail. Variable data
# from the offending source never becomes a code or a message in output.
DETAILS = {
    "Écris DEF nom(paramètres) ->.": "DEF_HEADER",
    "Sépare les noms de paramètres par des virgules.": "DEF_PARAM_SYNTAX",
    "Un paramètre ne peut apparaître qu’une fois.": "DEF_PARAM_DUPLICATE",
    "Écris CALL nom(arguments), puis éventuellement -> destination.": "CALL_HEADER",
    "Nom de fonction invalide après CALL.": "CALL_NAME",
    "Après les arguments, écris -> suivi d’un nom de variable.": "CALL_DESTINATION",
    "Écris seulement @admin -> pour ouvrir une région.": "ADMIN_HEADER",
    "Les directives @UVI et @SYNTAX INDENT appartiennent à l’en-tête du fichier.": "MISPLACED_HEADER",
    "@STOP ne prend aucun argument.": "STOP_ARGUMENT",
    "Écris *nom -> sans paramètre pour définir une routine.": "ROUTINE_HEADER",
}
DETAIL_CODES = frozenset(DETAILS.values()) | {
    "UNKNOWN_STATEMENT", "UNEXPECTED_CHARACTER", "OTHER_SYNTAX",
}


def format_code(text):
    """Same gate as v1 for UTF-8 strings; deterministic first format cause."""
    if not isinstance(text, str) or not text:
        return "FORMAT_EMPTY" if text == "" else "FORMAT_ENCODING"
    try:
        if len(text.encode("utf-8")) > MAX_BYTES:
            return "FORMAT_SIZE"
    except UnicodeError:
        return "FORMAT_ENCODING"
    if "```" in text:
        return "FORMAT_FENCED"
    if not text.startswith("@UVI\n"):
        return "FORMAT_HEADER_LINE" if text.startswith("@UVI") else "FORMAT_HEADER_MISSING"
    return "FORMAT_OK"


def _position(value):
    return value if type(value) is int and 1 <= value <= MAX_POSITION else None


def _parse(code, line=None, column=None, detail=None):
    return {"code": code, "line": _position(line), "column": _position(column),
            "detail_code": detail}


def _generic_detail(message):
    # The parser controls these prefixes; the trailing characters may be
    # attacker-controlled, so never export the message or slice of it.
    if not isinstance(message, str):
        return "OTHER_SYNTAX"
    if message in DETAILS:
        return DETAILS[message]
    if message.startswith("Instruction UVI inconnue ou mal formée : "):
        return "UNKNOWN_STATEMENT"
    if message.startswith("Caractère inattendu : "):
        return "UNEXPECTED_CHARACTER"
    return "OTHER_SYNTAX"


def observe(text):
    """One bounded parse at the original gate; no execution or repair."""
    fmt = format_code(text)
    result = {"schema": 1, "format_code": fmt,
              "parse": _parse("PARSE_NOT_EVALUATED")}
    if fmt != "FORMAT_OK":
        return result

    import uvi_engine as e
    import uvi_syntax as syntax

    lines = text.splitlines()
    try:
        nodes = e.UVIParser(e.UVILexer()).parse_program(lines)
    except e.UVISyntaxError as exc:
        # Only known stable native codes. No generic exception repr/string.
        diagnostic = exc.diagnostic
        code = diagnostic.code if type(diagnostic.code) is str and diagnostic.code in NATIVE_CODES else "PARSE_OTHER_DIAGNOSTIC"
        line = _position(diagnostic.line)
        if line is not None and code != "PARSE_OTHER_DIAGNOSTIC":
            line = syntax.editor_diagnostic_line(lines, diagnostic)
        else:
            line = None
        result["parse"] = _parse(code, line,
            diagnostic.column if code != "PARSE_OTHER_DIAGNOSTIC" else None,
            _generic_detail(diagnostic.message) if code == "INDENT_SYNTAX" else None)
        return result
    except Exception:
        result["parse"] = _parse("PARSE_EXCEPTION")
        return result

    # Preserve the exact old parse_ok criterion (top-level UnknownNode).
    # In indent mode nested invalid statements raise structured diagnostics;
    # legacy nested structures remain for the existing structural gate.
    for node in nodes or []:
        if type(node).__name__ == "UnknownNode":
            line = _position(node.line)
            result["parse"] = _parse("PARSE_UNKNOWN_NODE",
                line + syntax.source_header_lines(lines) if line is not None else None)
            return result
    result["parse"] = _parse("PARSE_OK")
    return result
