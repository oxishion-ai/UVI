from shion_gpu.context_experiment import (contextual_messages, EXAMPLE_ARRAY, EXAMPLE_CALL,
                                          EXAMPLE_FLOW)
from shion_gpu.evaluate import messages
from shion_native.data import make_prompt, run_pure


def test_language_examples_run_in_capability_free_vm():
    for source, expected in ((EXAMPLE_FLOW, ["14"]), (EXAMPLE_CALL, ["18"]),
                             (EXAMPLE_ARRAY, ["gris"])):
        assert [str(x) for x in run_pure(source).output] == expected


def test_grounding_is_system_context_only_and_keeps_user_text_unchanged():
    for prompt in (make_prompt("generate", "Trace un losange"),
                   make_prompt("chat", "Quelles constructions sont portables ?")):
        before, after = messages(prompt), contextual_messages(prompt)
        assert before[1:] == after[1:]
        assert after[0]["role"] == "system"
        assert after[0]["content"].startswith(before[0]["content"])
        assert "Référence UVI.7" in after[0]["content"]
        assert (EXAMPLE_FLOW in after[0]["content"]) == (not prompt.startswith("Conversation"))
