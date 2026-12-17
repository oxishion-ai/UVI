"""Android Shion: static UVI analysis, with no network or code execution."""
from shion.assistant import AssistantError, MAX_PROMPT, MAX_SOURCE, inspect_uvi


class MobileShion:
    """The APK contains the parser assistant, not a generative model."""

    model_available = False
    status_text = "Analyse UVI sur cet appareil · modèle conversationnel non inclus"

    def complete(self, prompt, *, source=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise AssistantError("La demande doit contenir 1 à 10 000 caractères.")
        if source is None and prompt.lstrip().startswith(("@UVI\n", "@UVI\r\n")):
            source = prompt.lstrip()
        if source is None:
            raise AssistantError("Le modèle de conversation n’est pas inclus dans cet APK. "
                                 "Joins un script UVI pour l’analyser sur ton téléphone.")
        if not isinstance(source, str) or not source.strip() or len(source) > MAX_SOURCE:
            raise AssistantError("Joins un script contenant de 1 à 24 000 caractères.")
        if not source.startswith(("@UVI\n", "@UVI\r\n", "@UVI\r")) and source.strip() != "@UVI":
            raise AssistantError("Le script doit commencer par @UVI.")
        review = inspect_uvi(source)
        answer = review.explain()
        if review.optimizations:
            answer += "\n\nOptimisation statique :\n" + "\n".join(review.optimizations)
        return answer + "\n\nAnalyse locale : aucun code exécuté ni modifié."
