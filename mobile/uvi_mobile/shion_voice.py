"""Android-only French dictation and reading, with no network fallback.

Speech recognition uses the platform's explicit on-device API (Android 12+),
not the ordinary recognizer with an advisory offline preference. Text-to-speech
selects a French voice that reports itself installed and network-independent.
Neither feature talks to a model or modifies a script.
"""
from __future__ import annotations


def _local_french_voice(voices, cast_voice=lambda value: value):
    """Return an installed offline French voice, preferring France French."""
    best = None
    iterator = voices.iterator() if voices is not None else None
    while iterator is not None and iterator.hasNext():
        voice = cast_voice(iterator.next())
        locale = voice.getLocale()
        if locale is None or locale.getLanguage() != "fr" or voice.isNetworkConnectionRequired():
            continue
        features = voice.getFeatures()
        if features is not None and features.contains("notInstalled"):
            continue
        if locale.getCountry() == "FR":
            return voice
        if best is None:
            best = voice
    return best


class ShionVoice:
    """Optional voice controls. All caller callbacks run on the Kivy thread."""

    def __init__(self):
        self._closed = False
        self._dictation = None
        self._recognizer = None
        self._listener = None
        self._speech = None
        self._tts = None
        self._tts_listener = None
        self._ready = False

    def _post(self, callback, text):
        from kivy.clock import Clock
        Clock.schedule_once(lambda _dt: None if self._closed else callback(text), 0)

    @staticmethod
    def _on_android():
        from kivy.utils import platform
        return platform == "android"

    @staticmethod
    def _dispatch(work):
        # Use a one-shot runnable rather than the decorator cache: each
        # request carries a new callback and should release it after running.
        from android.runnable import Runnable
        Runnable(work)()

    def dictate(self, on_text, on_error):
        """Start a one-shot dictation. The result populates a draft only."""
        if self._closed:
            return
        if not self._on_android():
            self._post(on_error, "La dictée de Shion est réservée à Android.")
            return
        try:
            self._dispatch(lambda: self._prepare_dictation(on_text, on_error))
        except Exception:
            self._post(on_error, "La dictée Android est indisponible.")

    def _prepare_dictation(self, on_text, on_error):
        if self._closed:
            return
        if self._dictation is not None:
            self._post(on_error, "Une dictée est déjà en cours.")
            return
        self._dictation = (on_text, on_error)
        try:
            from android.permissions import Permission, check_permission, request_permissions
            from jnius import autoclass
            sdk = autoclass("android.os.Build$VERSION").SDK_INT
            if sdk < 31:
                self._end_dictation(error="La dictée hors ligne exige Android 12 ou plus.")
                return
            activity = autoclass("org.kivy.android.PythonActivity").mActivity
            recognizer_class = autoclass("android.speech.SpeechRecognizer")
            if not recognizer_class.isOnDeviceRecognitionAvailable(activity):
                self._end_dictation(error="Aucun service de dictée hors ligne sur cet appareil.")
                return
            if not check_permission(Permission.RECORD_AUDIO):
                request = self._dictation

                def permission_result(_permissions, grants):
                    def resume():
                        if self._closed or self._dictation is not request:
                            return
                        if grants and all(grants):
                            self._start_dictation()
                        else:
                            self._end_dictation(error="Le microphone n’a pas été autorisé.")
                    self._dispatch(resume)
                request_permissions([Permission.RECORD_AUDIO], permission_result)
                return
            self._start_dictation()
        except Exception:
            self._end_dictation(error="Impossible de préparer la dictée hors ligne.")

    def _start_dictation(self):
        if self._closed or self._dictation is None:
            return
        try:
            from jnius import autoclass, PythonJavaClass, java_method
            owner = self
            request = self._dictation
            activity = autoclass("org.kivy.android.PythonActivity").mActivity
            recognizer_class = autoclass("android.speech.SpeechRecognizer")
            recognizer_intent = autoclass("android.speech.RecognizerIntent")
            Intent = autoclass("android.content.Intent")

            class Listener(PythonJavaClass):
                __javainterfaces__ = ["android/speech/RecognitionListener"]
                __javacontext__ = "app"

                @java_method("(Landroid/os/Bundle;)V")
                def onReadyForSpeech(self, _params): pass

                @java_method("()V")
                def onBeginningOfSpeech(self): pass

                @java_method("(F)V")
                def onRmsChanged(self, _db): pass

                @java_method("([B)V")
                def onBufferReceived(self, _buffer): pass

                @java_method("()V")
                def onEndOfSpeech(self): pass

                @java_method("(I)V")
                def onError(self, code):
                    if owner._dictation is not request:
                        return
                    if code in (12, 13):
                        message = "La langue française n’est pas disponible pour la dictée hors ligne."
                    elif code in (6, 7):
                        message = "Je n’ai rien compris. Réessaie ou écris ton message."
                    elif code == 9:
                        message = "Le microphone n’a pas été autorisé."
                    else:
                        message = "La dictée hors ligne n’a pas abouti."
                    owner._end_dictation(error=message)

                @java_method("(Landroid/os/Bundle;)V")
                def onResults(self, result):
                    if owner._dictation is not request:
                        return
                    try:
                        alternatives = result.getStringArrayList(recognizer_class.RESULTS_RECOGNITION)
                        text = str(alternatives.get(0)).strip() if alternatives and alternatives.size() else ""
                    except Exception:
                        text = ""
                    if text:
                        owner._end_dictation(text=text[:4000])
                    else:
                        owner._end_dictation(error="Aucun texte reconnu.")

                @java_method("(Landroid/os/Bundle;)V")
                def onPartialResults(self, _result): pass

                @java_method("(ILandroid/os/Bundle;)V")
                def onEvent(self, _event, _params): pass

            if self._tts is not None and self._ready:
                self._tts.stop()
            self._recognizer = recognizer_class.createOnDeviceSpeechRecognizer(activity)
            self._listener = Listener()
            self._recognizer.setRecognitionListener(self._listener)
            intent = Intent(recognizer_intent.ACTION_RECOGNIZE_SPEECH)
            intent.putExtra(recognizer_intent.EXTRA_LANGUAGE_MODEL, recognizer_intent.LANGUAGE_MODEL_FREE_FORM)
            intent.putExtra(recognizer_intent.EXTRA_LANGUAGE, "fr-FR")
            intent.putExtra(recognizer_intent.EXTRA_PREFER_OFFLINE, True)
            self._recognizer.startListening(intent)
        except Exception:
            self._end_dictation(error="Impossible de démarrer la dictée hors ligne.")

    def _end_dictation(self, text=None, error=None):
        callbacks, self._dictation = self._dictation, None
        recognizer, self._recognizer = self._recognizer, None
        if recognizer is not None:
            try:
                recognizer.destroy()
            except Exception:
                pass
        self._listener = None
        if callbacks is not None:
            if error is not None:
                self._post(callbacks[1], error)
            elif text is not None:
                self._post(callbacks[0], text)

    def speak(self, text, on_error):
        """Read a reply on demand, using an installed local French voice."""
        if self._closed:
            return
        if not self._on_android():
            self._post(on_error, "La lecture vocale de Shion est réservée à Android.")
            return
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            self._post(on_error, "Cette réponse ne peut pas être lue en une fois.")
            return
        try:
            self._dispatch(lambda: self._prepare_speech(text, on_error))
        except Exception:
            self._post(on_error, "La lecture vocale Android est indisponible.")

    def _prepare_speech(self, text, on_error):
        if self._closed:
            return
        if self._dictation is not None:
            self._post(on_error, "Termine la dictée avant d’écouter la réponse.")
            return
        self._speech = (text, on_error)
        if self._ready:
            self._play()
            return
        if self._tts is not None:
            return
        try:
            from jnius import autoclass, PythonJavaClass, java_method
            owner = self

            class InitListener(PythonJavaClass):
                __javainterfaces__ = ["android/speech/tts/TextToSpeech$OnInitListener"]
                __javacontext__ = "app"

                @java_method("(I)V")
                def onInit(self, status):
                    # Some Android engines call back inside the constructor;
                    # bounce through Kivy so _tts has been assigned first.
                    from kivy.clock import Clock
                    Clock.schedule_once(lambda _dt: owner._dispatch(
                        lambda: owner._speech_initialized(status)), 0)

            self._tts_listener = InitListener()
            activity = autoclass("org.kivy.android.PythonActivity").mActivity
            self._tts = autoclass("android.speech.tts.TextToSpeech")(activity, self._tts_listener)
        except Exception:
            self._speech_error("Impossible d’initialiser la lecture vocale locale.")

    def _speech_initialized(self, status):
        if self._closed or self._tts is None:
            return
        try:
            from jnius import cast
            voice = _local_french_voice(
                self._tts.getVoices(), lambda raw: cast("android.speech.tts.Voice", raw)
            ) if status == 0 else None
            if voice is not None and self._tts.setVoice(voice) == 0:
                self._ready = True
                self._play()
                return
        except Exception:
            pass
        self._speech_error("Installe une voix française hors ligne dans les réglages Android.")

    def _speech_error(self, message):
        request, self._speech = self._speech, None
        self._shutdown_tts()
        if request is not None:
            self._post(request[1], message)

    def _play(self):
        request, self._speech = self._speech, None
        if request is not None:
            try:
                if self._tts.speak(request[0], 0, None, "uvi-shion-reply") == 0:
                    return
            except Exception:
                pass
            self._post(request[1], "La lecture vocale locale a échoué.")

    def _shutdown_tts(self):
        tts, self._tts = self._tts, None
        self._ready = False
        self._tts_listener = None
        if tts is not None:
            try:
                tts.stop()
            except Exception:
                pass
            try:
                tts.shutdown()
            except Exception:
                pass

    def stop(self):
        """Stop capture and playback on leaving the chat or backgrounding."""
        if self._closed or not self._on_android():
            return

        def cleanup():
            self._end_dictation()
            self._speech = None
            if self._tts is not None:
                try:
                    self._tts.stop()
                except Exception:
                    pass

        try:
            self._dispatch(cleanup)
        except Exception:
            pass

    def close(self):
        """Release Android services; suppress callbacks after app shutdown."""
        self._closed = True
        if self._on_android():
            def cleanup():
                self._end_dictation()
                self._speech = None
                self._shutdown_tts()
            try:
                self._dispatch(cleanup)
            except Exception:
                pass
