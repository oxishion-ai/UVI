"""Loopback transport tests need neither PyTorch nor model weights."""
import http.client
import json
import threading

import pytest

from server import serve_shion
from shion.assistant import AssistantError, ShionAssistant


class Stub:
    def __init__(self):
        self.seen = []
        self.output = "Bonjour."

    def generate(self, prompt, *, max_tokens, temperature):
        self.seen.append((prompt, max_tokens, temperature))
        return self.output


@pytest.fixture
def local_service():
    model = Stub()
    with serve_shion.build_server(
        model, "shion-local", "test-key-not-a-production-secret", 0,
        lambda task, text, history: (task, text, history),
    ) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield model, server.server_port
        finally:
            server.shutdown()
            thread.join()


def test_no_fallback_with_no_checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("SHION_CHECKPOINT", raising=False)
    monkeypatch.setattr(serve_shion, "DEFAULT", tmp_path / "absent.pt")
    with pytest.raises(ValueError, match="Checkpoint natif"):
        serve_shion.command()
    (tmp_path / "weights.gguf").touch()
    with pytest.raises(ValueError, match="Checkpoint natif"):
        serve_shion.command(tmp_path / "weights.gguf")


def test_authenticated_local_generation_and_history(local_service):
    model, port = local_service
    url = f"http://127.0.0.1:{port}"
    with pytest.raises(AssistantError, match="HTTP 401"):
        ShionAssistant(url, api_key="wrong").models()
    client = ShionAssistant(url, api_key="test-key-not-a-production-secret")
    assert client.models() == ["shion-local"]
    assert client.complete("Salut !") == "Bonjour."
    assert client.complete("Tu es là ?") == "Bonjour."
    prompt, budget, temperature = model.seen[-1]
    assert prompt == ("chat", "Tu es là ?", [["user", "Salut !"], ["assistant", "Bonjour."]])
    assert (budget, temperature) == (300, 0.25)


def test_browser_origin_and_bad_request_do_not_reach_model(local_service):
    model, port = local_service
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/models", headers={
            "Origin": "https://example.test", "Authorization": "Bearer test-key-not-a-production-secret",
        })
        response = conn.getresponse()
        assert response.status == 401
        response.read()
        conn.request("POST", "/v1/chat/completions", body=json.dumps({"model": "other"}), headers={
            "Authorization": "Bearer test-key-not-a-production-secret",
        })
        response = conn.getresponse()
        assert response.status == 400
        response.read()
    finally:
        conn.close()
    assert model.seen == []


def test_repair_and_generation_are_parser_checked_not_executed(local_service, monkeypatch):
    import uvi_engine

    def forbidden(*_args):
        pytest.fail("Shion ne doit jamais exécuter une proposition.")

    monkeypatch.setattr(uvi_engine.UVIEngine, "run_sequence", forbidden)
    model, port = local_service
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    model.output = "@UVI\n~ 1 ->"
    assert "refusée" in client.complete("Écris un test.", review_mode="generer")
    model.output = "@UVI\n~ 1 ->\n    ! 2"
    assert "Syntaxe vérifiée" in client.complete(
        "Corrige le bloc.", source="@UVI\n~ 1 ->", review_mode="reparer",
    )
    assert model.seen[-1][0] == ("repair", "@UVI\n~ 1 ->", [])


def test_foreign_loopback_protocol_is_not_accepted(monkeypatch, local_service):
    model, port = local_service
    # The client won't trust an arbitrary loopback JSON API even if it is
    # configured at the expected port and accepts the same authentication.
    monkeypatch.setattr(serve_shion, "NATIVE_PROTOCOL", "foreign-protocol")
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    with pytest.raises(AssistantError, match="protocole Shion natif"):
        client.models()
    assert model.seen == []


def test_safe_candidate_has_a_vm_observation(local_service):
    model, port = local_service
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    model.output = "@UVI\n! 2 + 3"
    result = client.complete("Affiche une somme", review_mode="generer")
    assert 'sortie observée ["5"]' in result
    assert "L'intention n'a pas été vérifiée" in result
    model.output = "@UVI\n! 4 / 0"
    assert "DIVISION_BY_ZERO" in client.complete("Affiche une division", review_mode="generer")


def test_no_vm_execution_for_privileged_candidate(local_service, monkeypatch):
    import uvi_engine

    def forbidden(*_args):
        pytest.fail("Aucune VM ne doit tourner avec des accès non admis par le bac.")

    monkeypatch.setattr(uvi_engine.UVIVirtualMachine, "run", forbidden)
    model, port = local_service
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    model.output = '@UVI\nMODULE "hors-perimetre.uvi" -> x\n! 2'
    assert "Pas d'essai VM" in client.complete("Écris un script.", review_mode="generer")
    assert "Aucune optimisation sûre vérifiable" in client.complete(
        "Optimise.", source=model.output, review_mode="optimiser",
    )


def test_neural_optimization_requires_pre_post_parity_and_fewer_steps(local_service):
    model, port = local_service
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    source = "@UVI\nx = 0\nx = x + 1\n! x"
    model.output = "@UVI\nx = 1\n! x"
    answer = client.complete("Optimise.", source=source, review_mode="optimiser")
    assert "mêmes sorties et mêmes variables finales" in answer
    assert "pas une preuve" in answer
    model.output = "@UVI\nx = 2\n! 1"
    assert "Optimisation refusée" in client.complete("Optimise.", source=source, review_mode="optimiser")
    model.output = source
    assert "Optimisation refusée" in client.complete("Optimise.", source=source, review_mode="optimiser")


def test_explanation_withholds_contradictory_trace(local_service):
    model, port = local_service
    client = ShionAssistant(f"http://127.0.0.1:{port}", api_key="test-key-not-a-production-secret")
    source = "@UVI\n! 2 + 3"
    model.output = 'Addition. Sortie : ["192"]'
    result = client.complete("Explique.", source=source, review_mode="expliquer")
    assert 'Sortie observée en VM isolée : ["5"]' in result
    assert "192" not in result
    model.output = 'Addition. Sortie : ["5"]'
    result = client.complete("Explique.", source=source, review_mode="expliquer")
    assert 'Addition. Sortie : ["5"]' in result
    assert 'texte non vérifié' in result
