"""Disposition du dialecte indenté UVI, indépendante de l'AST et des hôtes."""
from dataclasses import asdict, dataclass
import re
from typing import Optional


INDENT_WIDTH = 4
MAX_BLOCK_DEPTH = 64
DIRECTIVE = "@SYNTAX INDENT"
LEGACY_DIRECTIVE = "@SYNTAX LEGACY"
_DIRECTIVE_PREFIX = re.compile(r"@SYNTAX\b")
_BLOCK_HEADS = {"DEF", "IF", "FOR", "WHILE"}


# Les codes et les positions sont le contrat. Le texte peut être traduit.
LAYOUT_MESSAGES = {
    "INDENT_TAB": "Utilise des espaces pour l’indentation, pas de tabulation.",
    "INDENT_WIDTH": "Un nouveau bloc doit ajouter exactement quatre espaces.",
    "INDENT_DEPTH": "Trop de blocs imbriqués (maximum : 64).",
    "INDENT_DEDENT": "Ce retrait ne correspond à aucun niveau d’indentation ouvert.",
    "INDENT_UNEXPECTED": "Indentation inattendue : aucun en-tête n’ouvre ce bloc.",
    "BLOCK_BODY_EXPECTED": "Corps attendu après -> : ajoute quatre espaces avant l’instruction.",
    "BLOCK_HEADER_ARROW": "Termine l’en-tête par -> puis écris le corps sur les lignes indentées.",
    "BLOCK_ELSE_ORPHAN": "Place || -> au même niveau que le ~ correspondant.",
    "BLOCK_ELSE_HEADER": "Écris seulement || -> sur l’en-tête de la branche alternative.",
    "BLOCK_INLINE_SEPARATOR": "Mets chaque instruction sur sa propre ligne ; utilise || -> pour la branche alternative.",
    "BLOCK_HEADER_UNKNOWN": "En-tête de bloc inconnu ou opérande manquant après ->.",
}


EXPRESSION_MESSAGES = {
    "EXPR_EXPECTED": "Une expression est attendue à cet endroit.",
    "EXPR_WHILE_CALL_UNSUPPORTED": "Une condition %% ne peut pas appeler de fonction ; évalue CALL séparément et teste sa valeur de retour.",
    "EXPR_UNEXPECTED_TOKEN": "Opérateur attendu ou fin d’expression inattendue.",
    "EXPR_INVALID": "Cette expression est mal formée.",
    "EXPR_UNCLOSED_PAREN": "Parenthèse ouvrante non refermée.",
    "EXPR_UNMATCHED_PAREN": "Parenthèse fermante sans parenthèse ouvrante.",
    "EXPR_UNCLOSED_STRING": "Chaîne non fermée sur cette ligne.",
    "EXPR_DEPTH": "Expression trop imbriquée (limite du bootstrap : 24).",
    "EXPR_CHAIN_UNSUPPORTED": "Comparaisons chaînées non prises en charge par le bootstrap ; utilise AND ou des parenthèses.",
}
SOURCE_MESSAGES = {**LAYOUT_MESSAGES, **EXPRESSION_MESSAGES}


@dataclass(frozen=True, slots=True)
class SourceDiagnostic:
    code: str
    message: str
    source_name: str
    line: int
    column: int
    end_line: Optional[int] = None
    end_column: Optional[int] = None

    def to_dict(self):
        return asdict(self)

    def __str__(self):
        return f"{self.source_name}:{self.line}:{self.column} [{self.code}] : {self.message}"


def source_diagnostic(code, line, column, end_column=None, *, source_name="<script>"):
    return SourceDiagnostic(code, SOURCE_MESSAGES[code], source_name, line, column,
                            line if end_column is not None else None, end_column)


layout_diagnostic = source_diagnostic


@dataclass(frozen=True)
class Lexeme:
    type: str
    value: str
    line: int
    column: int  # base zéro, comme Token dans le lexer historique
    end_column: int  # base un, exclusive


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
    def __init__(self, message, line, column, *, code="INDENT_SYNTAX", end_column=None):
        super().__init__(message)
        self.line = line
        self.column = column
        self.code = code
        self.end_column = end_column

    def diagnostic(self, source_name):
        return SourceDiagnostic(self.code, self.args[0], source_name, self.line, self.column,
                                self.line if self.end_column is not None else None, self.end_column)


def source_error(code, line, column, end_column=None):
    return LayoutError(SOURCE_MESSAGES[code], line, column, code=code, end_column=end_column)


def has_syntax_directive(lines):
    return (
        len(lines) >= 2
        and lines[0].strip() == "@UVI"
        and _DIRECTIVE_PREFIX.match(lines[1].lstrip()) is not None
    )


def source_header_lines(lines):
    """Nombre de lignes physiques réservées à l’en-tête."""
    if not lines or lines[0].strip() != "@UVI":
        return 0
    return 2 if has_syntax_directive(lines) else 1


def editor_diagnostic_line(lines, diagnostic):
    """Traduit une ligne du programme vers la ligne physique de l’éditeur."""
    return diagnostic.line + (0 if diagnostic.code == "SOURCE_HEADER" else source_header_lines(lines))


def editor_script_lines(lines):
    """Conserve l’en-tête pour que le moteur choisisse le dialecte."""
    return lines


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
                column = prefix.index("\t") + 1
                raise source_error("INDENT_TAB", number, column, column + 1)
            if indent > levels[-1]:
                if indent != levels[-1] + INDENT_WIDTH:
                    raise source_error("INDENT_WIDTH", number, indent + 1)
                if len(levels) > MAX_BLOCK_DEPTH:
                    raise source_error("INDENT_DEPTH", number, indent + 1)
                levels.append(indent)
                yield LayoutEvent("INDENT", number, indent + 1)
            elif indent < levels[-1]:
                if indent not in levels:
                    raise source_error("INDENT_DEDENT", number, indent + 1)
                while indent < levels[-1]:
                    levels.pop()
                    yield LayoutEvent("DEDENT", number, indent + 1)

        pos = indent
        while pos < len(line):
            match = regex.match(line, pos)
            if not match:
                if line[pos] in "\"'":
                    raise source_error("EXPR_UNCLOSED_STRING", number, pos + 1, pos + 2)
                raise LayoutError(f"Caractère inattendu : {line[pos]!r}.", number, pos + 1)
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
                    raise source_error("EXPR_UNMATCHED_PAREN", number, start + 1, start + 2)
                parens.pop()
            value = raw[1:-1] if kind == "STRING" else raw
            pending.append(Lexeme(kind, value, number, start, pos + 1))
        if pending and not parens:
            first = pending[0]
            yield LayoutEvent("NEWLINE", first.line, first.column + 1, tuple(pending))
            pending.clear()

    if parens:
        line, column = parens[-1]
        raise source_error("EXPR_UNCLOSED_PAREN", line, column, column + 1)
    end_line = first_line + len(lines)
    while len(levels) > 1:
        levels.pop()
        yield LayoutEvent("DEDENT", end_line, 1)
    yield LayoutEvent("EOF", end_line, 1)


def parse_layout(lines, lexer, *, first_line=3):
    """Associe uniquement les blocs ; le moteur conserve la grammaire des commandes."""
    events = iter(layout_events(lines, lexer, first_line=first_line))
    current = next(events)

    def advance():
        nonlocal current
        previous = current
        current = next(events)
        return previous

    def suite(header):
        if current.kind != "INDENT":
            arrow = header.tokens[-1]
            raise source_error("BLOCK_BODY_EXPECTED", arrow.line, arrow.column + 1, arrow.end_column)
        advance()
        statements = sequence()
        advance()  # DEDENT, y compris ceux émis à la fin du fichier
        return statements

    def sequence():
        statements = []
        while current.kind not in {"DEDENT", "EOF"}:
            if current.kind == "INDENT":
                raise source_error("INDENT_UNEXPECTED", current.line, current.column)
            event = advance()
            tokens = event.tokens
            first, last = tokens[0], tokens[-1]
            if first.type == "ELSE_SEP":
                raise source_error("BLOCK_ELSE_ORPHAN", first.line, first.column + 1, first.end_column)
            for token in tokens:
                if token.type in {"PIPE", "ELSE_SEP"}:
                    raise source_error("BLOCK_INLINE_SEPARATOR", token.line, token.column + 1, token.end_column)
            is_block = first.type in _BLOCK_HEADS or first.value == "@admin" or (
                first.type == "ROUTINE" and len(tokens) > 1
            )
            statement = Statement(tokens)
            if not is_block and last.type == "ARROW":
                # Seuls les en-têtes reconnus peuvent introduire une suite,
                # jamais une instruction à laquelle il manque sa destination.
                raise source_error("BLOCK_HEADER_UNKNOWN", first.line, first.column + 1, first.end_column)
            if is_block:
                if last.type != "ARROW":
                    arrow_index = next((i for i, t in enumerate(tokens) if t.type == "ARROW"), None)
                    at = tokens[arrow_index + 1] if arrow_index is not None else last
                    raise source_error("BLOCK_HEADER_ARROW", at.line, at.column + 1, at.end_column)
                statement.body = suite(event)
                if (first.type == "IF" and current.kind == "NEWLINE"
                        and current.tokens[0].type == "ELSE_SEP"):
                    alternate = advance()
                    if tuple(t.type for t in alternate.tokens) != ("ELSE_SEP", "ARROW"):
                        raise source_error("BLOCK_ELSE_HEADER", alternate.line, alternate.column,
                                            alternate.tokens[0].end_column)
                    statement.otherwise = suite(alternate)
            statements.append(statement)
        return statements

    return sequence()
