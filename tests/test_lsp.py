"""Tests protocolaires du serveur LSP UVI (uvi_lsp.py), sans éditeur réel."""
import io
import json

import uvi_lsp

HEADER = "@UVI\n@SYNTAX INDENT\n"
URI = "file:///tmp/cas.uvi"


def _server():
    server = uvi_lsp.UviLanguageServer()
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    return server


def _open(server, text):
    out = server.handle({
        "jsonrpc": "2.0", "method": "textDocument/didOpen",
        "params": {"textDocument": {"uri": URI, "languageId": "uvi", "version": 1, "text": text}},
    })
    assert len(out) == 1 and out[0]["method"] == "textDocument/publishDiagnostics"
    return out[0]["params"]["diagnostics"]


def test_framing_round_trip():
    buffer = io.BytesIO()
    uvi_lsp.write_message(buffer, {"jsonrpc": "2.0", "id": 7, "method": "initialize"})
    uvi_lsp.write_message(buffer, {"jsonrpc": "2.0", "method": "exit"})
    buffer.seek(0)
    assert uvi_lsp.read_message(buffer)["id"] == 7
    assert uvi_lsp.read_message(buffer)["method"] == "exit"
    assert uvi_lsp.read_message(buffer) is None


def test_initialize_capabilities():
    server = uvi_lsp.UviLanguageServer()
    out = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    caps = out[0]["result"]["capabilities"]
    assert caps["textDocumentSync"] == 1
    assert caps["hoverProvider"] is True
    assert caps["completionProvider"]["triggerCharacters"] == [".", "@"]


def test_request_before_initialize_is_rejected():
    server = uvi_lsp.UviLanguageServer()
    out = server.handle({"jsonrpc": "2.0", "id": 2, "method": "textDocument/hover", "params": {}})
    assert out[0]["error"]["code"] == -32002


def test_unknown_method_error():
    out = _server().handle({"jsonrpc": "2.0", "id": 3, "method": "workspace/symbol", "params": {}})
    assert out[0]["error"]["code"] == -32601


def test_valid_indented_code_has_no_diagnostics():
    assert _open(_server(), HEADER + "x = 0\n% 2 ->\n    x = x + 1\n! x\n") == []


def test_layout_error_reports_physical_line():
    # Corps ligne 1 (tabulation) = ligne physique 3 avec l'en-tête.
    diagnostics = _open(_server(), HEADER + "\t! 1\n")
    assert len(diagnostics) == 1
    assert diagnostics[0]["range"]["start"] == {"line": 2, "character": 0}
    assert diagnostics[0]["severity"] == 1
    assert diagnostics[0]["source"] == "uvi"


def test_unknown_instruction_is_a_diagnostic():
    # En mode indenté ce cas lève déjà une erreur positionnée ; le
    # UnknownNode se produit en mode legacy / sans en-tête.
    diagnostics = _open(_server(), "@UVI\n@SYNTAX LEGACY\nBLORP ZORG 42\n")
    assert diagnostics and diagnostics[0]["code"] == "UVI_UNKNOWN"
    assert diagnostics[0]["range"]["start"]["line"] == 2


def test_did_change_republishes_and_did_close_clears():
    server = _server()
    assert _open(server, HEADER + "\t! 1\n")
    out = server.handle({
        "jsonrpc": "2.0", "method": "textDocument/didChange",
        "params": {"textDocument": {"uri": URI, "version": 2},
                   "contentChanges": [{"text": HEADER + "! 1\n"}]},
    })
    assert out[0]["params"]["diagnostics"] == []
    out = server.handle({
        "jsonrpc": "2.0", "method": "textDocument/didClose",
        "params": {"textDocument": {"uri": URI}},
    })
    assert out[0]["params"]["diagnostics"] == []


def test_completion_filters_keywords_and_symbols():
    server = _server()
    _open(server, HEADER + "DEF doubler(n) ->\n    _retour = n * 2\nTAB.\n")
    out = server.handle({
        "jsonrpc": "2.0", "id": 4, "method": "textDocument/completion",
        "params": {"textDocument": {"uri": URI}, "position": {"line": 4, "character": 4}},
    })
    labels = [item["label"] for item in out[0]["result"]["items"]]
    assert "TAB.GET" in labels and "DEF" not in labels
    out = server.handle({
        "jsonrpc": "2.0", "id": 5, "method": "textDocument/completion",
        "params": {"textDocument": {"uri": URI}, "position": {"line": 2, "character": 6}},
    })
    assert "doubler" in [item["label"] for item in out[0]["result"]["items"]]


def test_hover_keyword_and_unknown_word():
    server = _server()
    _open(server, HEADER + "DEF doubler(n) ->\n    _retour = n * 2\n")
    out = server.handle({
        "jsonrpc": "2.0", "id": 6, "method": "textDocument/hover",
        "params": {"textDocument": {"uri": URI}, "position": {"line": 2, "character": 1}},
    })
    assert "DEF" in out[0]["result"]["contents"]["value"]
    out = server.handle({
        "jsonrpc": "2.0", "id": 7, "method": "textDocument/hover",
        "params": {"textDocument": {"uri": URI}, "position": {"line": 3, "character": 15}},
    })
    assert out[0]["result"] is None


def test_serve_stdio_end_to_end_and_exit_code():
    def frame(message):
        body = json.dumps(message).encode()
        return b"Content-Length: %d\r\n\r\n" % len(body) + body

    stdin = io.BytesIO(b"".join([
        frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        frame({"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {
            "textDocument": {"uri": URI, "languageId": "uvi", "version": 1,
                             "text": HEADER + "! 1\n"}}}),
        frame({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None}),
        frame({"jsonrpc": "2.0", "method": "exit"}),
    ]))
    stdout = io.BytesIO()
    assert uvi_lsp.serve(stdin, stdout) == 0
    stdout.seek(0)
    messages = []
    while (message := uvi_lsp.read_message(stdout)) is not None:
        messages.append(message)
    assert [m.get("id") for m in messages if "id" in m] == [1, 2]
    assert any(m.get("method") == "textDocument/publishDiagnostics" for m in messages)
