import pytest

from mobile.uvi_mobile.shion_backend import AssistantError, MobileShion


def test_android_shion_uses_real_parser_without_model_or_execution(monkeypatch, tmp_path):
    def never(*args, **kwargs):
        raise AssertionError("Mobile analysis must not access the network")
    monkeypatch.setattr("socket.create_connection", never)
    service = MobileShion(tmp_path)
    source = "@UVI\ntotal = 0\n% 4 ->\n    total = total + 3\n! total"
    reply = service.complete("Explique le script", source=source)
    assert "boucle à nombre fixe" in reply and "affichage" in reply
    assert "aucun code exécuté ni modifié" in reply
    assert not service.model_available


def test_android_shion_reports_real_parser_errors_and_absent_weights(tmp_path):
    service = MobileShion(tmp_path)
    assert "BLOCK_BODY_EXPECTED" in service.complete("Regarde", source="@UVI\n% 2 ->\n! 8")
    with pytest.raises(AssistantError, match="modèle de conversation"):
        service.complete("Bonjour")
    with pytest.raises(AssistantError, match="@UVI"):
        service.complete("Regarde", source="! 10")
    with pytest.raises(AssistantError, match="24 000"):
        service.complete("Regarde", source="@UVI\n" + " " * 24_001)


def test_packaged_model_is_opt_in_and_receives_actual_training_prompt(tmp_path):
    class Runner:
        def __init__(self):
            self.calls = []
            self.closed = False

        def generate(self, prompt, max_tokens):
            self.calls.append((prompt, max_tokens))
            return "Texte produit."

        def close(self):
            self.closed = True

    (tmp_path / "weights.bin").touch()
    (tmp_path / "metadata.json").touch()
    runner = Runner()
    svc = MobileShion(tmp_path, runner_factory=lambda _: runner)
    assert svc.model_available and not svc.enabled
    with pytest.raises(AssistantError, match="Active"):
        svc.complete("Bonjour")
    assert not runner.calls

    svc.set_enabled(True)
    assert "non vérifiée" in svc.complete("Bonjour")
    assert runner.calls[0] == ("Conversation\nUtilisateur : Bonjour\nShion :", 96)
    svc.complete("Et ensuite ?")
    assert "Shion : Texte produit." in runner.calls[1][0]

    assert "BLOCK_BODY_EXPECTED" in svc.complete("Explique", source="@UVI\n% 2 ->\n! 8")
    assert len(runner.calls) == 2  # Do not hallucinate about a syntax error.
    result = svc.complete("Explique", source="@UVI\n! 12")
    assert "aucun code exécuté" in result and "Texte produit." in result
    assert runner.calls[2] == ("Explique ce programme UVI.\n@UVI\n! 12", 96)
    svc.reset_history()
    svc.complete("Nouvelle discussion")
    assert "Bonjour" not in runner.calls[3][0]
    svc.close()
    assert not svc.enabled and runner.closed


def test_mobile_shion_rejects_bad_generated_code_before_display(tmp_path):
    class Runner:
        def generate(self, *_a, **_kw):
            return "```uvi\n@UVI\n% 2 ->\n! 8\n```"

    (tmp_path / "weights.bin").touch()
    (tmp_path / "metadata.json").touch()
    svc = MobileShion(tmp_path, runner_factory=lambda _: Runner())
    svc.set_enabled(True)
    assert "parseur UVI a refusé" in svc.complete("Génère un script")
