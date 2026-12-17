import pytest

from mobile.uvi_mobile.shion_backend import AssistantError, MobileShion


def test_android_shion_uses_real_parser_without_model_or_execution(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("Mobile analysis must not access the network")
    monkeypatch.setattr("socket.create_connection", never)
    service = MobileShion()
    source = "@UVI\ntotal = 0\n% 4 ->\n    total = total + 3\n! total"
    reply = service.complete("Explique le script", source=source)
    assert "boucle à nombre fixe" in reply and "affichage" in reply
    assert "aucun code exécuté ni modifié" in reply
    assert not service.model_available


def test_android_shion_reports_real_parser_errors_and_absent_weights():
    service = MobileShion()
    assert "BLOCK_BODY_EXPECTED" in service.complete("Regarde", source="@UVI\n% 2 ->\n! 8")
    with pytest.raises(AssistantError, match="modèle de conversation"):
        service.complete("Bonjour")
    with pytest.raises(AssistantError, match="@UVI"):
        service.complete("Regarde", source="! 10")
    with pytest.raises(AssistantError, match="24 000"):
        service.complete("Regarde", source="@UVI\n" + " " * 24_001)
