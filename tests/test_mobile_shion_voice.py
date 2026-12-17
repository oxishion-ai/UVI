"""Test offline voice selection and fail-closed Android fallbacks without JNI."""
from types import SimpleNamespace
import sys

from mobile.uvi_mobile.shion_voice import ShionVoice, _local_french_voice


class Voices:
    def __init__(self, *items):
        self.items = list(items)

    def iterator(self):
        return SimpleNamespace(hasNext=lambda: bool(self.items), next=lambda: self.items.pop(0))


def _voice(language="fr", country="FR", network=False, installed=True):
    return SimpleNamespace(
        getLocale=lambda: SimpleNamespace(getLanguage=lambda: language, getCountry=lambda: country),
        getFeatures=lambda: SimpleNamespace(contains=lambda name: name == "notInstalled" and not installed),
        isNetworkConnectionRequired=lambda: network,
    )


def test_local_french_voice_rejects_network_and_uninstalled_voices():
    unusable = [_voice(network=True), _voice(installed=False), _voice("en", "US")]
    assert _local_french_voice(Voices(*unusable)) is None
    local_ca = _voice("fr", "CA")
    local_fr = _voice()
    assert _local_french_voice(Voices(*unusable, local_ca, local_fr)) is local_fr
    assert _local_french_voice(Voices(*unusable, local_ca)) is local_ca


def test_dictation_refuses_older_android_without_launching_a_recognizer(monkeypatch):
    voice = ShionVoice()
    monkeypatch.setattr(voice, "_on_android", lambda: True)
    monkeypatch.setattr(voice, "_dispatch", lambda work: work())
    monkeypatch.setattr(voice, "_post", lambda callback, message: callback(message))
    monkeypatch.setitem(sys.modules, "android.permissions", SimpleNamespace(
        Permission=object(), check_permission=None, request_permissions=None))
    requested = []

    def autoclass(name):
        requested.append(name)
        return SimpleNamespace(SDK_INT=30)

    monkeypatch.setitem(sys.modules, "jnius", SimpleNamespace(autoclass=autoclass))
    results, errors = [], []
    voice.dictate(results.append, errors.append)
    assert requested == ["android.os.Build$VERSION"]
    assert results == []
    assert errors == ["La dictée hors ligne exige Android 12 ou plus."]
    assert voice._dictation is None


def test_refuses_voice_controls_outside_android_without_loading_jni(monkeypatch):
    voice = ShionVoice()
    monkeypatch.setattr(voice, "_on_android", lambda: False)
    monkeypatch.setattr(voice, "_post", lambda callback, message: callback(message))
    errors = []
    voice.dictate(lambda _text: None, errors.append)
    voice.speak("Bonjour", errors.append)
    assert len(errors) == 2 and all("réservée à Android" in error for error in errors)
