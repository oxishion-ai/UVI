from shion_data.instruction_scaffold import (apply_scaffold,
                                            extract_scaffold,
                                            scaffold_help)

PROMPT = (
    "État fourni : `reserve_initiale` vaut 28 et ne doit pas "
    "changer. Définis exactement `DEF NoterReserve(n)` qui renvoie "
    "n*2 si n atteint 29, avec une condition (`~`). Boucle WHILE "
    "(`%%`) sur `somme` de 2 à 10.")


def test_extracts_def_state_protected_constructs():
    s = extract_scaffold(PROMPT)
    assert s["defs"] == [{"name": "NoterReserve", "params": ["n"]}]
    assert {"name": "reserve_initiale", "value": "28",
            "type": "entier"} in s["state"]
    assert s["protected"] == ["reserve_initiale"]
    assert "boucle WHILE (%%)" in s["constructs"]
    assert "condition (~ / ||)" in s["constructs"]


def test_help_repeats_only_instruction_content():
    help_text = scaffold_help(PROMPT)
    assert "DEF NoterReserve(n)" in help_text
    assert "reserve_initiale" in help_text
    assert "28" in help_text  # entrée explicite seulement
    # Aucune valeur absente de la consigne (pas de corrigé).
    assert "56" not in help_text and "58" not in help_text


def test_apply_appends_and_empty_prompt_no_help():
    assert apply_scaffold(PROMPT).startswith(PROMPT)
    assert scaffold_help("Bonjour.") == ""


def test_deterministic():
    assert extract_scaffold(PROMPT) == extract_scaffold(PROMPT)


def test_minimal_contract_no_extra_values():
    help_text = scaffold_help(PROMPT)
    assert "Contrat extrait" in help_text
    assert "Constructions demandées" not in help_text
    assert "Valeurs de la consigne" not in help_text


def test_name_only_variation_changes_only_name():
    a = scaffold_help(PROMPT.replace("NoterReserve", "AlphaNom"))
    b = scaffold_help(PROMPT.replace("NoterReserve", "BetaNom"))
    assert a.replace("AlphaNom", "X") == b.replace("BetaNom", "X")


def test_string_state_type():
    s = extract_scaffold("État fourni : `etat` vaut \"ouvert\" "
                         "et ne doit pas changer.")
    assert s["state"][0]["type"] == "chaîne"
    assert s["protected"] == ["etat"]


def test_quoted_numeric_is_string_not_int():
    s = extract_scaffold('`code` vaut "42" et ne doit pas changer.')
    assert s["state"] == [{"name": "code", "value": '"42"',
                           "type": "chaîne"}]


def test_draft_code_is_not_a_requirement_source():
    s = extract_scaffold(
        "Corrige :\n```uvi\nDEF Brouillon(n) ->\n"
        "    _retour = n\n```\nAffiche 3.")
    assert s["defs"] == [] and s["state"] == []


def test_explicit_preservation_after_multiword_string():
    contract = extract_scaffold('`mode` vaut "en pause" et doit rester inchangé.')
    assert contract["protected"] == ["mode"]


def test_multiword_string_without_preservation_is_not_protected():
    contract = extract_scaffold('`mode` vaut "en pause". Affiche `mode`.')
    assert contract["protected"] == []


def test_preservation_fallback_does_not_spill_into_next_state():
    prompt = (
        "État fourni : `palier` vaut 9 ; la valeur doit rester inchangée. "
        "État fourni : `tempo` vaut 2. Affiche `tempo`."
    )
    assert extract_scaffold(prompt)["protected"] == ["palier"]


def test_preservation_fallback_is_read_for_later_state_at_end_of_prompt():
    prompt = (
        "État fourni : `tempo` vaut 2. "
        "État fourni : `palier` vaut 9 ; la valeur doit rester inchangée"
    )
    assert extract_scaffold(prompt)["protected"] == ["palier"]


def test_preservation_fallback_ignores_words_in_state_value():
    prompt = 'État fourni : `note` vaut "inchangé". Affiche `note`.'
    assert extract_scaffold(prompt)["protected"] == []


def test_scalar_decimal_literal_is_not_truncated():
    for clause in ('`niveau` vaut -1.25.', '`niveau` = -1.25.',
                   '`niveau` commence à -1.25.'):
        assert extract_scaffold(clause)["state"] == [
            {"name": "niveau", "value": "-1.25", "type": "réel"}
        ]


def test_sentence_period_does_not_change_integer_type():
    assert extract_scaffold('`niveau` vaut -1. Affiche-le.')["state"] == [
        {"name": "niveau", "value": "-1", "type": "entier"}
    ]


def test_scoped_while_explicit_named_target_only():
    explicit = "Définis `DEF Cumuler(n)`. Utilise une boucle `%%` dans la fonction `Cumuler`."
    assert extract_scaffold(explicit)["scoped_whiles"] == ["Cumuler"]
    assert extract_scaffold("Utilise une boucle WHILE.")["scoped_whiles"] == []


def test_protected_decimal_sentence_is_not_split_at_decimal_point():
    for value in ("1.25", "-5.125", "0.001"):
        prompt = (
            f"État fourni : `niveau` vaut {value} ; la valeur doit rester inchangée. "
            "État fourni : `tempo` vaut 2. Affiche `tempo`."
        )
        assert extract_scaffold(prompt)["protected"] == ["niveau"]


def test_period_after_decimal_still_separates_state_sentences():
    prompt = (
        "État fourni : `niveau` vaut 1.25. "
        "État fourni : `tempo` vaut -2.5 ; la valeur doit rester inchangée."
    )
    assert extract_scaffold(prompt)["protected"] == ["tempo"]
