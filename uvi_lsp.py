#!/usr/bin/env python3
"""Serveur LSP (Language Server Protocol) pour UVI, sur stdio.

Permet à tout éditeur compatible LSP (VS Code, Neovim, Emacs...) d'obtenir
les diagnostics du vrai parseur UVI, plus complétion et survol (hover) des
mots-clés et builtins UVI, sans passer par l'IDE Tkinter.

Lancement : ``python uvi_lsp.py --stdio`` (ou ``python -m uvi_lsp``).

Attribution / provenance
------------------------
Le cadrage JSON-RPC (en-têtes ``Content-Length``), la boucle de lecture
stdio et la structure de dispatch requête/notification suivent les motifs
du projet **pygls** (https://github.com/openlawlibrary/pygls), Copyright
(c) Open Law Library, sous licence Apache License 2.0. Aucun code de pygls
n'est vendu tel quel : le framework (asyncio, attrs, lsprotocol) n'est pas
repris, seuls les motifs de protocole sont adaptés en Python standard.
Texte complet de la licence : ``licenses/pygls-Apache-2.0.txt`` et entrée
détaillée dans ``THIRD_PARTY_NOTICES.md``.

Tout le reste (diagnostics via ``uvi_engine.UVIParser``, table des
mots-clés UVI, complétion, hover) est du code original du projet UVI,
sous GPLv3 comme le reste du dépôt. Le serveur ne fait qu'analyser :
il n'exécute jamais le code UVI reçu.
"""

from __future__ import annotations

import json
import re
import sys
from typing import BinaryIO, Dict, List, Optional

# ---------------------------------------------------------------------------
# Table des mots-clés / builtins UVI (code original, d'après le manuel UVI.7
# et la liste d'auto-suggestion de l'IDE). label -> (detail, documentation)
# ---------------------------------------------------------------------------

KEYWORDS: Dict[str, tuple] = {
    "@UVI": ("directive", "Première ligne obligatoire d'un script indenté."),
    "@SYNTAX INDENT": ("directive", "Active la syntaxe indentée v7 (blocs par indentation de 4 espaces)."),
    "@SYNTAX LEGACY": ("directive", "Active l'ancienne syntaxe en ligne (blocs avec |)."),
    "@STOP": ("directive", "Arrête immédiatement l'exécution du script."),
    "DEF": ("mot-clé", "Définit une fonction : DEF nom(param) -> puis corps indenté ; résultat dans _retour."),
    "CALL": ("mot-clé", "Appelle une fonction : CALL nom(args) -> variable."),
    "MODULE": ("mot-clé", "Charge un module : MODULE \"fichier.uvi\" -> alias."),
    "EXPORT": ("mot-clé", "Exporte un nom depuis un module chargé via MODULE."),
    "IMPORT": ("mot-clé", "Importe une bibliothèque ou un module."),
    "TAB.CREATE": ("builtin", "Crée un tableau vide."),
    "TAB.SET": ("builtin", "TAB.SET tableau -> indice -> valeur : écrit un élément."),
    "TAB.GET": ("builtin", "TAB.GET tableau -> indice [-> variable] : lit un élément."),
    "TAB.PUSH": ("builtin", "Ajoute un élément à la fin d'un tableau."),
    "TAB.POP": ("builtin", "Retire et récupère le dernier élément d'un tableau."),
    "TAB.LEN": ("builtin", "Longueur d'un tableau."),
    "TAB.DEL": ("builtin", "Supprime un élément d'un tableau."),
    "TAB.PRINT": ("builtin", "Affiche le contenu d'un tableau."),
    "STR.LEN": ("builtin", "Longueur d'une chaîne."),
    "STR.UPPER": ("builtin", "Chaîne en majuscules."),
    "STR.LOWER": ("builtin", "Chaîne en minuscules."),
    "STR.TRIM": ("builtin", "Retire les espaces aux extrémités d'une chaîne."),
    "STR.SPLIT": ("builtin", "Découpe une chaîne en tableau selon un séparateur."),
    "STR.JOIN": ("builtin", "Joint un tableau de chaînes avec un séparateur."),
    "STR.REPLACE": ("builtin", "Remplace une sous-chaîne par une autre."),
    "STR.CONTAINS": ("builtin", "Vrai si la chaîne contient la sous-chaîne."),
    "STR.STARTS": ("builtin", "Vrai si la chaîne commence par le préfixe."),
    "STR.ENDS": ("builtin", "Vrai si la chaîne se termine par le suffixe."),
    "STR.SLICE": ("builtin", "Extrait une tranche de chaîne."),
    "STR.INDEX": ("builtin", "Indice d'une sous-chaîne, ou -1 si absente."),
    "True": ("constante", "Valeur vraie."),
    "False": ("constante", "Valeur fausse."),
    "_retour": ("variable", "Variable de retour d'une fonction DEF."),
}

MAX_SOURCE = 240_000
_WORD_RE = re.compile(r"[@A-Za-z_][@A-Za-z0-9_.]*")
_DEF_RE = re.compile(r"^\s*DEF\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Cadrage JSON-RPC sur stdio (motif adapté de pygls, Apache-2.0 : en-têtes
# Content-Length séparés du corps JSON par une ligne vide).
# ---------------------------------------------------------------------------

def read_message(stream: BinaryIO) -> Optional[dict]:
    """Lit un message JSON-RPC cadré LSP ; None en fin de flux."""
    content_length = None
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            content_length = int(value.strip())
    if content_length is None:
        raise ValueError("Message LSP sans en-tête Content-Length")
    body = b""
    while len(body) < content_length:
        chunk = stream.read(content_length - len(body))
        if not chunk:
            return None
        body += chunk
    return json.loads(body.decode("utf-8"))


def write_message(stream: BinaryIO, message: dict) -> None:
    body = json.dumps(message, ensure_ascii=False).encode("utf-8")
    stream.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    stream.flush()


# ---------------------------------------------------------------------------
# Diagnostics UVI (code original : vrai parseur, aucune exécution)
# ---------------------------------------------------------------------------

def _header_offset(lines: List[str]) -> int:
    """Nombre de lignes d'en-tête @UVI/@SYNTAX retirées par le parseur.

    Le parseur numérote le corps à partir de 1 ; l'éditeur compte les
    lignes physiques, en-tête compris. Les erreurs d'en-tête elles-mêmes
    sont déjà en coordonnées physiques.
    """
    try:
        import uvi_syntax

        return uvi_syntax.source_header_lines(lines)
    except Exception:
        return 0


def _walk_nodes(nodes):
    stack = list(nodes)
    seen = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        for value in vars(node).values() if hasattr(node, "__dict__") else ():
            if isinstance(value, list):
                stack.extend(v for v in value if hasattr(v, "__dict__"))
            elif hasattr(value, "__dict__") and type(value).__module__.startswith("uvi"):
                stack.append(value)


def diagnostics_for(source: str) -> List[dict]:
    """Diagnostics LSP (0-based) pour une source UVI, via le vrai parseur."""
    if len(source) > MAX_SOURCE:
        return [_diagnostic(0, 0, "Script trop long pour l'analyse LSP.", "UVI_TOO_LONG")]
    from uvi_engine import UVILexer, UVIParser, UVISyntaxError

    lines = source.splitlines()
    offset = _header_offset(lines)
    try:
        nodes = UVIParser(UVILexer()).parse_program(lines)
    except UVISyntaxError as exc:
        code = getattr(getattr(exc, "diagnostic", None), "code", "INDENT_SYNTAX")
        # Erreurs d'en-tête : déjà physiques. Corps : relatif, ré-offsetter.
        line = exc.line if code == "SOURCE_HEADER" else exc.line + offset
        return [_diagnostic(line - 1, max(exc.column - 1, 0), exc.message, code)]
    except (SyntaxError, RecursionError, ValueError) as exc:
        return [_diagnostic(0, 0, str(exc)[:500] or "Source trop imbriquée.", "UVI_SYNTAX")]
    found = []
    for node in _walk_nodes(nodes):
        if type(node).__name__ == "UnknownNode":
            line = getattr(node, "line", 1) + offset
            raw = str(getattr(node, "raw", ""))[:80]
            found.append(
                _diagnostic(line - 1, 0, f"Instruction non reconnue : {raw}", "UVI_UNKNOWN")
            )
    found.sort(key=lambda d: (d["range"]["start"]["line"], d["range"]["start"]["character"]))
    return found[:50]


def _diagnostic(line: int, character: int, message: str, code: str) -> dict:
    return {
        "range": {
            "start": {"line": max(line, 0), "character": max(character, 0)},
            "end": {"line": max(line, 0), "character": max(character, 0) + 1},
        },
        "severity": 1,  # Error
        "code": code,
        "source": "uvi",
        "message": message,
    }


def document_symbols(source: str) -> Dict[str, str]:
    symbols = {name: "fonction définie dans ce document" for name in _DEF_RE.findall(source)}
    for name in _ASSIGN_RE.findall(source):
        symbols.setdefault(name, "variable de ce document")
    return symbols


def word_at(source: str, line: int, character: int) -> str:
    lines = source.splitlines()
    if line < 0 or line >= len(lines):
        return ""
    text = lines[line]
    for match in _WORD_RE.finditer(text):
        if match.start() <= character <= match.end():
            return match.group(0)
    return ""


# ---------------------------------------------------------------------------
# Serveur (dispatch requête/notification : motif adapté de pygls)
# ---------------------------------------------------------------------------

class UviLanguageServer:
    def __init__(self) -> None:
        self.documents: Dict[str, str] = {}
        self.initialized = False
        self.shutdown_requested = False

    # -- point d'entrée : un message entrant -> messages sortants ---------
    def handle(self, message: dict) -> List[dict]:
        method = message.get("method", "")
        msg_id = message.get("id")
        params = message.get("params") or {}
        if method == "exit":
            return []
        if not self.initialized and method != "initialize":
            if msg_id is not None:
                return [_error(msg_id, -32002, "Serveur non initialisé")]
            return []
        handler = getattr(self, "_on_" + method.replace("/", "_").replace("$", ""), None)
        if handler is None:
            if msg_id is not None:
                return [_error(msg_id, -32601, f"Méthode inconnue : {method}")]
            return []
        try:
            result, notifications = handler(params)
        except Exception as exc:  # ne jamais tuer la boucle sur une requête
            if msg_id is not None:
                return [_error(msg_id, -32603, f"Erreur interne : {exc}")]
            return []
        outgoing = list(notifications)
        if msg_id is not None:
            outgoing.append({"jsonrpc": "2.0", "id": msg_id, "result": result})
        return outgoing

    # -- cycle de vie ------------------------------------------------------
    def _on_initialize(self, params):
        self.initialized = True
        return {
            "capabilities": {
                "textDocumentSync": 1,  # Full
                "hoverProvider": True,
                "completionProvider": {"triggerCharacters": [".", "@"]},
            },
            "serverInfo": {"name": "uvi-lsp", "version": "0.1.0"},
        }, []

    def _on_initialized(self, params):
        return None, []

    def _on_shutdown(self, params):
        self.shutdown_requested = True
        return None, []

    # -- documents ---------------------------------------------------------
    def _publish(self, uri: str):
        return {
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "diagnostics": diagnostics_for(self.documents.get(uri, ""))},
        }

    def _on_textDocument_didOpen(self, params):
        doc = params["textDocument"]
        self.documents[doc["uri"]] = doc.get("text", "")
        return None, [self._publish(doc["uri"])]

    def _on_textDocument_didChange(self, params):
        uri = params["textDocument"]["uri"]
        changes = params.get("contentChanges") or []
        if changes:
            self.documents[uri] = changes[-1].get("text", "")
        return None, [self._publish(uri)]

    def _on_textDocument_didClose(self, params):
        uri = params["textDocument"]["uri"]
        self.documents.pop(uri, None)
        return None, [{
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "diagnostics": []},
        }]

    # -- complétion / hover -------------------------------------------------
    def _on_textDocument_completion(self, params):
        uri = params["textDocument"]["uri"]
        pos = params.get("position") or {}
        source = self.documents.get(uri, "")
        prefix = word_at(source, pos.get("line", 0), pos.get("character", 0))
        items = []
        for label, (detail, doc) in KEYWORDS.items():
            if label.lower().startswith(prefix.lower()):
                items.append({
                    "label": label,
                    "kind": 14 if detail in ("mot-clé", "directive") else 3,
                    "detail": detail,
                    "documentation": {"kind": "markdown", "value": doc},
                })
        for name, detail in document_symbols(source).items():
            if name.lower().startswith(prefix.lower()) and name not in KEYWORDS:
                items.append({"label": name, "kind": 6, "detail": detail})
        return {"isIncomplete": False, "items": items}, []

    def _on_textDocument_hover(self, params):
        uri = params["textDocument"]["uri"]
        pos = params.get("position") or {}
        source = self.documents.get(uri, "")
        word = word_at(source, pos.get("line", 0), pos.get("character", 0))
        if word in KEYWORDS:
            detail, doc = KEYWORDS[word]
            value = f"**{word}** ({detail})\n\n{doc}"
        elif word in document_symbols(source):
            value = f"**{word}** — {document_symbols(source)[word]}"
        else:
            return None, []
        return {"contents": {"kind": "markdown", "value": value}}, []


def _error(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def serve(stdin: BinaryIO, stdout: BinaryIO) -> int:
    """Boucle stdio ; code de sortie LSP : 0 après shutdown, 1 sinon."""
    server = UviLanguageServer()
    while True:
        message = read_message(stdin)
        if message is None:
            return 0 if server.shutdown_requested else 1
        for outgoing in server.handle(message):
            write_message(stdout, outgoing)
        if message.get("method") == "exit":
            return 0 if server.shutdown_requested else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv != ["--stdio"]:
        print("Usage : python uvi_lsp.py [--stdio]", file=sys.stderr)
        return 2
    return serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
