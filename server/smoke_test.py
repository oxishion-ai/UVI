"""Manual, opt-in smoke test against the actual local conversation model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shion.assistant import ShionAssistant

if __name__ == "__main__":
    client = ShionAssistant(max_tokens=180)
    assert client.model_name in client.models()
    for question in (
        "Bonjour, je m'appelle Axi. Réponds en une phrase en français.",
        "Comment est-ce que je m'appelle ?",
    ):
        print(question, "\n", client.complete(question), "\n")
    print(client.complete("Explique le résultat. Réponds en français.",
                          source="@UVI\n! 2 + 3\n", review_mode="expliquer"))
