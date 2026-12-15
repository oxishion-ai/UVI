import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from shion.assistant import AssistantError, ShionAssistant, inspect_uvi


def test_analysis_reports_structure_without_running_files_or_io(monkeypatch):
    import uvi_engine

    def forbidden(*args, **kwargs):
        pytest.fail("L'analyse ne doit pas exécuter le programme")
    monkeypatch.setattr(uvi_engine.UVIEngine, "run_sequence", forbidden)
    source = '@UVI\nMODULE "externe.uvi" -> x\n&save "absent.txt" -> "données"\n! 42'
    report = inspect_uvi(source)
    assert not report.issues
    assert "chargement de module" in report.explain()
    assert "affichage" in report.explain()


def test_compile_diagnostic_does_not_query_model(monkeypatch):
    c = ShionAssistant()
    def forbidden(*args, **kwargs):
        pytest.fail("Une erreur métier ne doit pas déclencher le serveur")
    monkeypatch.setattr(c, "_request", forbidden)
    out = c.complete("Cette instruction est-elle correcte ?",
                     source="@UVI\n@SYNTAX INDENT\n~ 1 ->", review_mode="deboguer")
    assert "parseur UVI a signalé" in out


def test_offline_review_is_explicit(monkeypatch):
    c = ShionAssistant()
    def offline(*args):
        raise AssistantError("Hors ligne")
    monkeypatch.setattr(c, "_request", offline)
    out = c.complete("Explique le résultat.", source="@UVI\n! 2 + 3")
    assert "affichage" in out and "analyse statique uniquement" in out
    with pytest.raises(AssistantError, match="Hors ligne"):
        c.complete("Bonjour")
    assert c._history == []


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8000", "http://example.test", "http://127.0.0.1@evil.test",
    "http://user@127.0.0.1", "http://127.0.0.1/path", "http://127.0.0.1:90000",
])
def test_local_only(url):
    with pytest.raises(AssistantError):
        ShionAssistant(url)


def test_pasted_code_and_rejected_suggestion(monkeypatch):
    c = ShionAssistant()
    def respond(method, path, body):
        sent = json.loads(body)["messages"][-1]["content"]
        assert "Analyse vérifiée" in sent and "affichage" in sent
        return {"choices": [{"message": {"content": "```uvi\n@UVI\n@SYNTAX INDENT\n~ 1 ->\n```"}}]}
    monkeypatch.setattr(c, "_request", respond)
    result = c.complete("Explique\n```uvi\n@UVI\n! 2\n```")
    assert "Syntaxe proposée refusée" in result
    assert not c._history


def test_conversation_real_http_history_reset_and_no_redirect():
    history = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "https://example.test")
            self.end_headers()
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            history.append(body["messages"])
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "Bonjour Axi !"}}]}).encode())
        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            client = ShionAssistant(f"http://127.0.0.1:{server.server_port}")
            with pytest.raises(AssistantError, match="HTTP 302"):
                client.models()
            assert client.complete("Je m'appelle Axi") == "Bonjour Axi !"
            client.complete("Comment je m'appelle ?")
            assert [(line["role"], line["content"]) for line in history[1][1:]] == [
                ("user", "Je m'appelle Axi"), ("assistant", "Bonjour Axi !"),
                ("user", "Comment je m'appelle ?"),
            ]
            client.reset_history()
            client.complete("Nouveau sujet")
            assert len(history[-1]) == 2
        finally:
            server.shutdown()
            t.join()
