"""Android analysis and opt-in native Shion inference. No network or execution."""
from pathlib import Path
import re
from threading import Lock

from shion.assistant import AssistantError, MAX_PROMPT, MAX_SOURCE, inspect_uvi

FENCED = re.compile(r"```[^\n]*\n(.*?)\n```", re.S)
BUNDLE = Path(__file__).with_name("model_bundle")


def _make_runner(bundle):
    from .shion_inference import PortableShion
    try:
        # Works with Android's linker namespace (including unextracted libraries).
        return PortableShion(bundle)
    except OSError as original:
        # Some Android distributions don't expose the app lib directory through
        # dlopen's ordinary search path. Resolve this APK's own directory only.
        try:
            from jnius import autoclass
            activity = autoclass("org.kivy.android.PythonActivity").mActivity
            library = Path(str(activity.getApplicationInfo().nativeLibraryDir)) / "libshion_mobile.so"
        except (ImportError, AttributeError, RuntimeError):
            raise original from None
        if not library.is_file():
            raise original
        return PortableShion(bundle, library=library)


def _chat_prompt(text, history):
    # Same task header and role separators as shion_native.data.make_prompt.
    lines = ["Conversation"]
    for question, answer in history:
        lines.extend(("Utilisateur : " + question.strip(), "Shion : " + answer.strip()))
    return "\n".join((*lines, "Utilisateur : " + text.strip(), "Shion :"))


class MobileShion:
    """The pilot model stays off until explicitly enabled in the chat."""

    def __init__(self, bundle=BUNDLE, *, runner_factory=_make_runner):
        self._bundle = Path(bundle)
        self._factory = runner_factory
        self._runner = None
        self._gate = Lock()
        self._decode = Lock()
        self._enabled = False
        self._generation = 0
        self._history = []

    @property
    def model_available(self):
        return all((self._bundle / name).is_file() for name in ("weights.bin", "metadata.json"))

    @property
    def enabled(self):
        with self._gate:
            return self._enabled

    @property
    def status_text(self):
        if not self.model_available:
            return "Analyse locale · aucun modèle embarqué"
        if self.enabled:
            return "Pilote Shion actif · hors ligne · réponses non vérifiées"
        return "Pilote Shion en pause · analyse UVI disponible"

    def set_enabled(self, active):
        if active and not self.model_available:
            raise AssistantError("Ce build ne contient pas les poids Shion.")
        with self._gate:
            self._enabled = bool(active)
            self._generation += 1
            self._history.clear()

    def reset_history(self):
        with self._gate:
            self._generation += 1
            self._history.clear()

    def close(self):
        self.set_enabled(False)
        with self._decode:
            if self._runner is not None:
                self._runner.close()
                self._runner = None

    def complete(self, prompt, *, source=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise AssistantError("La demande doit contenir 1 à 10 000 caractères.")
        if source is None and prompt.lstrip().startswith(("@UVI\n", "@UVI\r\n")):
            source = prompt.lstrip()
        with self._gate:
            enabled, epoch, history = self._enabled, self._generation, tuple(self._history)
        static = ""
        if source is not None:
            if not isinstance(source, str) or not source.strip() or len(source) > MAX_SOURCE:
                raise AssistantError("Joins un script contenant de 1 à 24 000 caractères.")
            if not source.startswith(("@UVI\n", "@UVI\r\n", "@UVI\r")) and source.strip() != "@UVI":
                raise AssistantError("Le script doit commencer par @UVI.")
            review = inspect_uvi(source)
            static = review.explain()
            if review.optimizations:
                static += "\n\nOptimisation statique :\n" + "\n".join(review.optimizations)
            static += "\n\nAnalyse locale : aucun code exécuté ni modifié."
            if not enabled or review.issues:
                return static
            if len(source) > 1600 or source.count("\n") > 48:
                return static + "\n\nScript trop long pour le modèle pilote."
            neural_prompt = "Explique ce programme UVI.\n" + source.strip("\n")
        else:
            if not enabled:
                if not self.model_available:
                    raise AssistantError("Le modèle de conversation n’est pas inclus dans cet APK. "
                                         "Joins un script UVI pour l’analyser sur ton téléphone.")
                raise AssistantError("Active le modèle expérimental dans cet onglet pour discuter.")
            neural_prompt = _chat_prompt(prompt, history)

        with self._decode:
            try:
                if self._runner is None:
                    self._runner = self._factory(self._bundle)
                reply = self._runner.generate(neural_prompt, max_tokens=96).strip()
            except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                raise AssistantError("Impossible de charger ou d’exécuter le modèle Shion sur cet appareil.") from exc
        if not reply:
            return static + "\n\nLe modèle pilote n’a pas proposé de réponse." if static else (
                "Le modèle pilote n’a pas proposé de réponse."
            )
        # Never execute model output. At most check syntax for explicit code.
        for snippet in FENCED.findall(reply):
            if snippet.startswith("@UVI") and inspect_uvi(snippet).issues:
                note = "Le modèle a proposé du code que le parseur UVI a refusé."
                return static + "\n\n" + note if static else note
        if source is None:
            with self._gate:
                if self._enabled and self._generation == epoch:
                    self._history = (self._history + [(prompt[:800], reply[:800])])[-2:]
        heading = "Shion expérimental (réponse non vérifiée) :\n"
        return (static + "\n\n" if static else "") + heading + reply
