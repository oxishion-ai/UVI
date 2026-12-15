"""Disposition du dialecte indenté UVI, indépendante de l'AST et des hôtes."""
from dataclasses import dataclass
import re
from typing import Optional


INDENT_WIDTH = 4
MAX_BLOCK_DEPTH = 64
DIRECTIVE = "@SYNTAX INDENT"
_DIRECTIVE_PREFIX = re.compile(r"@SYNTAX\b")
_BLOCK_HEADS = {"DEF", "IF", "FOR", "WHILE"}


@dataclass(frozen=True)
class Lexeme:
    type: str
    value: str
    line: int
    column: int  # base zéro, comme Token dans le lexer historique


@dataclass(frozen=True)
class LayoutEvent:
    kind: str
    line: int
    column: int  # base un
    tokens: tuple = ()


@dataclass
class Statement:
    tokens: tuple
    body: Optional[list] = None
    otherwise: Optional[list] = None


class LayoutError(Exception):
    def __init__(self, message, line, column):
        super().__init__(message)
        self.line = line
        self.column = column


def has_syntax_directive(lines):
    return (
        len(lines) >= 2
        and lines[0].strip() == "@UVI"
        and _DIRECTIVE_PREFIX.match(lines[1].lstrip()) is not None
    )


def editor_script_lines(lines):
    """Les scripts historiques gardent le décalage d'origine des éditeurs."""
    return lines if has_syntax_directive(lines) else lines[1:]


def _strict_regex(lexer):
    spec = []
    for name, pattern in lexer.TOKEN_SPEC:
        if name == "EXPR":
            # Une flèche ou un commentaire collé à un identifiant ne doit
            # pas être absorbé dans l'identifiant. Conserver le reste des
            # conventions du lexer UVI, dont les nombres E/R.
            spec.append(("RAW_STRING", r"'[^'\\]*(?:\\.[^'\\]*)*'"))
            pattern = r"""(?:(?!->)[^()|,\s"'=#])+"""
        spec.append((name, pattern))
    return re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in spec))


def layout_events(lines, lexer, *, first_line=3):
    """Émet INDENT, DEDENT et NEWLINE (avec ses lexèmes) par ligne logique."""
    regex = _strict_regex(lexer)
    levels = [0]
    pending = []
    parens = []
    for number, line in enumerate(lines, first_line):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        if not parens:
            prefix = line[:indent]
            if "\t" in prefix:
                raise LayoutError("Utilise des espaces pour l’indentation, pas de tabulation.",
                                  number, prefix.index("\t") + 1)
            if indent > levels[-1]:
                if indent != levels[-1] + INDENT_WIDTH:
                    raise LayoutError("Un nouveau bloc doit ajouter exactement quatre espaces.",
                                      number, indent + 1)
                if len(levels) > MAX_BLOCK_DEPTH:
                    raise LayoutError("Trop de blocs imbriqués (maximum : 64).",
                                      number, indent + 1)
                levels.append(indent)
                yield LayoutEvent("INDENT", number, indent + 1)
            elif indent < levels[-1]:
                if indent not in levels:
                    raise LayoutError("Ce retrait ne correspond à aucun niveau d’indentation ouvert.",
                                      number, indent + 1)
                while indent < levels[-1]:
                    levels.pop()
                    yield LayoutEvent("DEDENT", number, indent + 1)

        pos = indent
        while pos < len(line):
            match = regex.match(line, pos)
            if not match:
                message = ("Chaîne non fermée sur cette ligne."
                           if line[pos] in "\"'" else f"Caractère inattendu : {line[pos]!r}.")
                raise LayoutError(message, number, pos + 1)
            kind = match.lastgroup
            raw = match.group()
            start = pos
            pos = match.end()
            if kind == "COMMENT":
                break
            if kind in {"SKIP", "NEWLINE"}:
                continue
            if kind == "LPAREN":
                parens.append((number, start + 1))
            elif kind == "RPAREN":
                if not parens:
                    raise LayoutError("Parenthèse fermante sans parenthèse ouvrante.",
                                      number, start + 1)
                parens.pop()
            value = raw[1:-1] if kind == "STRING" else raw
            pending.append(Lexeme(kind, value, number, start))
        if pending and not parens:
            first = pending[0]
            yield LayoutEvent("NEWLINE", first.line, first.column + 1, tuple(pending))
            pending.clear()

    if parens:
        line, column = parens[-1]
        raise LayoutError("Parenthèse ouvrante non refermée.", line, column)
    end_line = first_line + len(lines)
    while len(levels) > 1:
        levels.pop()
        yield LayoutEvent("DEDENT", end_line, 1)
    yield LayoutEvent("EOF", end_line, 1)


def parse_layout(lines, lexer):
    """Associe uniquement les blocs ; le moteur conserve la grammaire des commandes."""
    events = iter(layout_events(lines, lexer))
    current = next(events)

    def advance():
        nonlocal current
        previous = current
        current = next(events)
        return previous

    def suite(header):
        if current.kind != "INDENT":
            arrow = header.tokens[-1]
            raise LayoutError("Corps attendu après -> : ajoute quatre espaces avant l’instruction.",
                              arrow.line, arrow.column + 1)
        advance()
        statements = sequence()
        advance()  # DEDENT, y compris ceux émis à la fin du fichier
        return statements

    def sequence():
        statements = []
        while current.kind not in {"DEDENT", "EOF"}:
            if current.kind == "INDENT":
                raise LayoutError("Indentation inattendue : aucun en-tête n’ouvre ce bloc.",
                                  current.line, current.column)
            event = advance()
            tokens = event.tokens
            first, last = tokens[0], tokens[-1]
            if first.type == "ELSE_SEP":
                raise LayoutError("Place || -> au même niveau que le ~ correspondant.",
                                  first.line, first.column + 1)
            for token in tokens:
                if token.type in {"PIPE", "ELSE_SEP"}:
                    raise LayoutError("Mets chaque instruction sur sa propre ligne ; utilise || -> pour la branche alternative.",
                                      token.line, token.column + 1)
            is_block = first.type in _BLOCK_HEADS or first.value == "@admin" or (
                first.type == "ROUTINE" and len(tokens) > 1
            )
            statement = Statement(tokens)
            if not is_block and last.type == "ARROW":
                # Seuls les en-têtes reconnus peuvent introduire une suite,
                # jamais une instruction à laquelle il manque sa destination.
                raise LayoutError("En-tête de bloc inconnu ou opérande manquant après ->.",
                                  first.line, first.column + 1)
            if is_block:
                if last.type != "ARROW":
                    arrow_index = next((i for i, t in enumerate(tokens) if t.type == "ARROW"), None)
                    at = tokens[arrow_index + 1] if arrow_index is not None else last
                    raise LayoutError("Termine l’en-tête par -> puis écris le corps sur les lignes indentées.",
                                      at.line, at.column + 1)
                statement.body = suite(event)
                if (first.type == "IF" and current.kind == "NEWLINE"
                        and current.tokens[0].type == "ELSE_SEP"):
                    alternate = advance()
                    if tuple(t.type for t in alternate.tokens) != ("ELSE_SEP", "ARROW"):
                        raise LayoutError("Écris seulement || -> sur l’en-tête de la branche alternative.",
                                          alternate.line, alternate.column)
                    statement.otherwise = suite(alternate)
            statements.append(statement)
        return statements

    return sequence()
