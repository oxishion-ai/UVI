"""Conservative, non-destructive migration from legacy UVI to @SYNTAX INDENT."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from itertools import zip_longest
from pathlib import Path
import sys

from uvi_engine import ASTNode, SignatureNode, UnknownNode, UVILexer, UVIParser, UVISyntaxError
from uvi_syntax import DIRECTIVE, LEGACY_DIRECTIVE, INDENT_WIDTH, MAX_BLOCK_DEPTH, SourceDiagnostic


class MigrationError(Exception):
    def __init__(self, code, message, source_name, line, column=1):
        self.diagnostic = SourceDiagnostic(code, message, source_name, line, column)
        super().__init__(str(self.diagnostic))


@dataclass(frozen=True, slots=True)
class _Span:
    kind: str
    start: int
    end: int


_BLOCKS = {"IF", "FOR", "WHILE", "DEF"}
_INLINE = {"PIPE", "ELSE_SEP"}


def _shape(value):
    """Compare every semantic field (including order); ignore source lines."""
    if isinstance(value, ASTNode):
        return (type(value).__name__, tuple(
            (field.name, _shape(getattr(value, field.name)))
            for field in fields(value) if field.name != "line"
        ))
    if isinstance(value, (tuple, list)):
        return tuple(_shape(child) for child in value)
    return value


def _has_unknown(value):
    if isinstance(value, UnknownNode):
        return True
    if isinstance(value, ASTNode):
        return any(_has_unknown(getattr(value, field.name)) for field in fields(value))
    return isinstance(value, (tuple, list)) and any(_has_unknown(child) for child in value)


class _LegacyLine:
    def __init__(self, source, line, source_name, regex):
        self.source = source
        self.line = line
        self.source_name = source_name
        self.comment = ""
        self.tokens = []
        cursor = 0
        # The legacy lexer's finditer can jump over unrecognised characters.
        # Migration instead requires every source character to be accounted for.
        while cursor < len(source):
            match = regex.match(source, cursor)
            if match is None:
                self.fail("MIGRATE_LEXEME", "Caractère non reconnu par le lexer historique.", cursor)
            kind = match.lastgroup
            if kind == "COMMENT":
                self.comment = match.group()
                break
            if kind != "SKIP":
                self.tokens.append(_Span(kind, cursor, match.end()))
            cursor = match.end()

    def fail(self, code, message, column=0):
        raise MigrationError(code, message, self.source_name, self.line, column + 1)

    def text(self, tokens):
        return self.source[tokens[0].start:tokens[-1].end]

    def _split(self, tokens, kind):
        start = 0
        chunks = []
        for index, token in enumerate(tokens):
            if token.kind == kind:
                if index == start:
                    self.fail("MIGRATE_EMPTY_STATEMENT", "Instruction vide près d’un séparateur.", token.start)
                chunks.append(tokens[start:index])
                start = index + 1
        if start == len(tokens):
            self.fail("MIGRATE_EMPTY_STATEMENT", "Instruction attendue après le séparateur.", tokens[-1].end)
        chunks.append(tokens[start:])
        return chunks

    def _emit(self, tokens, depth, lines):
        if depth > MAX_BLOCK_DEPTH:
            self.fail("MIGRATE_DEPTH", "Le nombre de blocs dépasse la limite du dialecte indenté.",
                      tokens[0].start)
        head = tokens[0]
        prefix = " " * (INDENT_WIDTH * depth)
        arrow = next((i for i, t in enumerate(tokens) if t.kind == "ARROW"), None)
        is_block = head.kind in _BLOCKS or (head.kind == "ROUTINE" and arrow is not None)
        if not is_block:
            for token in tokens:
                if token.kind in _INLINE:
                    self.fail("MIGRATE_AMBIGUOUS", "Séparateur hors d’un corps de bloc convertible.", token.start)
            lines.append(prefix + self.text(tokens))
            return
        if arrow is None or arrow == len(tokens) - 1:
            self.fail("MIGRATE_EMPTY_BLOCK", "Un en-tête historique doit posséder un corps sur la même ligne.",
                      head.start)
        header, body = tokens[:arrow + 1], tokens[arrow + 1:]
        if any(t.kind in _INLINE for t in header):
            self.fail("MIGRATE_AMBIGUOUS", "Séparateur inattendu dans l’en-tête du bloc.", head.start)

        branches = self._split(body, "ELSE_SEP") if head.kind == "IF" else [body]
        if len(branches) > 2:
            self.fail("MIGRATE_AMBIGUOUS", "Plusieurs branches alternatives sur la même ligne.", head.start)
        if len(branches) == 2 and any(t.kind == "IF" for t in body):
            self.fail("MIGRATE_AMBIGUOUS", "Rattache à la main la branche alternative des conditions imbriquées.",
                      head.start)

        lines.append(prefix + self.text(header))
        for index, branch in enumerate(branches):
            if index:
                lines.append(prefix + "|| ->")
            for child in self._split(branch, "PIPE"):
                self._emit(child, depth + 1, lines)

    def render(self):
        if not self.tokens:
            # Respect independent comments and blank lines verbatim.
            return [self.source]
        lines = []
        self._emit(self.tokens, 0, lines)
        if self.comment:
            lines[0] += " " + self.comment
        return lines


def migrate(source: str, *, source_name="<script>", fragment=False) -> str:
    """Return checked indent syntax; never run code or write a file."""
    lexer = UVILexer()
    parser = UVIParser(lexer)
    physical = source.splitlines()
    has_signature = bool(physical and physical[0] == "@UVI")
    if len(physical) >= 2 and physical[1].lstrip().startswith("@SYNTAX"):
        if not has_signature or physical[1] not in (DIRECTIVE, LEGACY_DIRECTIVE):
            raise MigrationError("MIGRATE_DIRECTIVE", f"Attendu : {DIRECTIVE} seul en deuxième ligne.",
                                 source_name, 2)
        if physical[1] == DIRECTIVE:
            parser.parse_program(physical, source_name=source_name)
            return source
    if not has_signature and not fragment:
        raise MigrationError("MIGRATE_SIGNATURE", "Attendu : @UVI seul en première ligne.",
                             source_name, 1)
    if not has_signature and physical and physical[0].lstrip().startswith("@UVI"):
        raise MigrationError("MIGRATE_SIGNATURE", "Attendu : @UVI seul en première ligne.",
                             source_name, 1)

    if has_signature and not (len(physical) >= 2 and physical[1] == LEGACY_DIRECTIVE):
        if any(line.startswith("    ") and line.strip() for line in physical[1:]):
            try:
                parser.parse_program(physical, source_name=source_name)
            except UVISyntaxError:
                pass  # The legacy format may contain cosmetic indentation.
            else:
                return source

    newline = "\r\n" if "\r\n" in source and "\n" not in source.replace("\r\n", "") else "\n"
    rendered = ["@UVI"]
    origins = []
    expected = []
    first = (2 if len(physical) >= 2 and physical[1] == LEGACY_DIRECTIVE else 1) if has_signature else 0
    for number, line in enumerate(physical[first:], first + 1):
        item = _LegacyLine(line, number, source_name, lexer.regex)
        node = parser.parse_line(line, number)
        if isinstance(node, SignatureNode) or (item.tokens and line.lstrip().startswith("@SYNTAX")):
            item.fail("MIGRATE_DIRECTIVE", "Une directive n’est pas admise dans le corps du script.")
        new_lines = item.render()
        if _has_unknown(node):
            item.fail("MIGRATE_UNKNOWN", "Instruction historique inconnue ou mal formée.")
        if node is not None:
            expected.append((number, _shape(node)))
        rendered.extend(new_lines)
        origins.extend([number] * len(new_lines))

    try:
        checked = parser.parse_program(rendered, source_name=source_name)
    except UVISyntaxError as exc:
        original_line = origins[exc.line - 1] if 1 <= exc.line <= len(origins) else len(physical) + 1
        raise MigrationError("MIGRATE_TARGET",
                             f"Le dialecte indenté refuse cette conversion : {exc.diagnostic.code}, "
                             f"ligne générée {exc.line}, colonne {exc.column} : {exc.message}",
                             source_name, original_line) from exc
    received = [(origins[node.line - 1], _shape(node)) for node in checked]
    for old, new in zip_longest(expected, received):
        if old != new:
            line = (old if old is not None else new)[0]
            raise MigrationError("MIGRATE_AST_CHANGED",
                                 "Le sens analysé changerait ; convertis cette instruction à la main.",
                                 source_name, line)
    return newline.join(rendered) + newline


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("-o", "--output", type=Path, help="Nouveau fichier à créer, jamais remplacé.")
    output.add_argument("--check", action="store_true", help="Vérifier sans émettre ni écrire la conversion.")
    cli.add_argument("--fragment", action="store_true", help="Autoriser un module historique sans signature.")
    args = cli.parse_args(argv)
    try:
        with args.source.open(encoding="utf-8", newline="") as stream:
            source = stream.read()
        result = migrate(source, source_name=str(args.source), fragment=args.fragment)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                stream.write(result)
        elif not args.check:
            sys.stdout.buffer.write(result.encode("utf-8"))
    except (OSError, UnicodeError, MigrationError, UVISyntaxError) as exc:
        cli.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
