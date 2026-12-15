"""Model-independent checks for Cycle 2 literal grounding."""
from shion_native.data import make_prompt, parse_source, run_pure
from shion_native.literals import bind, delexicalize, restore


def test_bind_restores_values_without_changing_identifiers_or_implicit_numbers():
    prompt = make_prompt("generate", "Calcule 12.5 puis ajoute 4 à total_2. Réaffiche 4.")
    normalized, table = bind(prompt)
    assert "total_2" in normalized
    assert normalized.count("NUMREF01") == 2
    assert table == {"NUMREF00": "12.5", "NUMREF01": "4"}
    answer = "@UVI\ntotal_2 = 12.5 + 4\n! total_2\n! 7"
    encoded = delexicalize(answer, table)
    assert "NUMREF00 + NUMREF01" in encoded and "! 7" in encoded
    restored = restore(encoded, table)
    assert restored == answer
    assert parse_source(restored)
    assert run_pure(restored).output == [16.5, 7]


def test_binding_is_not_used_for_chat_user_markers_or_excessive_literals():
    values = " + ".join(str(i) for i in range(17))
    for prompt in (
        make_prompt("chat", "J'ai choisi 42."),
        make_prompt("generate", "NUMREF00 désigne une variable de mon script."),
        make_prompt("generate", values),
    ):
        assert bind(prompt) == (prompt, {})
    assert restore("NUMREF00 NUMREF99", {"NUMREF00": "11"}) == "11 NUMREF99"


def test_binding_decimal_punctuation_and_repetition_have_exact_roundtrip():
    prompt = make_prompt("generate", "Affiche -12.75, puis 8. Ensuite réaffiche 12.75.")
    encoded, table = bind(prompt)
    assert restore(encoded, table) == prompt
    assert table == {"NUMREF00": "12.75", "NUMREF01": "8"}
