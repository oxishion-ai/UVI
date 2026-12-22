"""Cas synthétiques publics du contrat hors prompt (Ylan
7873585742) : vérification AST/VM, aucune réécriture."""
from shion_data.contract_verifier import (replay_saved_outputs,
                                          verify_contract)

HEADER = "@UVI\n@SYNTAX INDENT\n"
PROMPT_DEF = ("Définis exactement `DEF CalibrerJauge(n)` qui "
              "renvoie n + 1. Appelle ensuite `CalibrerJauge` "
              "avec 2 et affiche le résultat.")


def test_coherent_function_wrong_imposed_name():
    code = (HEADER + "DEF AjusterJauge(n) ->\n"
            "    _retour = n + 1\n"
            "CALL AjusterJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "imposed_name_mismatch"
    assert not verdict["ok"] and not verdict["rewritten"]


def test_incoherent_def_call():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "CALL AutreFonction(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "def_call_incoherent"


def test_defined_never_called():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n! 3\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "def_call_incoherent"


def test_numeric_text_is_not_int():
    prompt = "État fourni : `mesure` vaut 42. Affiche `mesure`."
    code = HEADER + 'mesure = "42"\n! mesure\n'
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["first_gap"] == "typed_state_mismatch"


def test_int_is_not_numeric_text():
    prompt = 'État fourni : `code_txt` vaut "42". Affiche-le.'
    code = HEADER + "code_txt = 42\n! code_txt\n"
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["first_gap"] == "typed_state_mismatch"


def test_state_modified_then_restored():
    prompt = ("État fourni : `temoin_fixe` vaut 7 et ne doit "
              "pas changer. Affiche `temoin_fixe`.")
    code = (HEADER + "temoin_fixe = 7\ntemoin_fixe = 9\n"
            "temoin_fixe = 7\n! temoin_fixe\n")
    verdict = verify_contract(prompt, code, ["7"])
    # Trace finale correcte, violation quand même.
    assert verdict["first_gap"] == "protected_state_modified"


def test_ok_case():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "CALL CalibrerJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["ok"] and verdict["first_gap"] == "ok"


def test_parse_and_trace_categories():
    bad = verify_contract(PROMPT_DEF, HEADER + "DEF (\n", ["3"])
    assert bad["first_gap"] == "parse_error"
    silent = verify_contract(
        "Affiche 3.", HEADER + "x = 3\n", ["3"])
    assert silent["first_gap"] == "trace_silent"
    value = verify_contract(
        "Affiche 3.", HEADER + "! 4\n", ["3"])
    assert value["first_gap"] == "trace_value"
    order = verify_contract(
        "Affiche 1 puis 2.", HEADER + "! 2\n! 1\n", ["1", "2"])
    assert order["first_gap"] == "trace_order"


def test_replay_aggregates_only():
    rows = [
        {"prompt": PROMPT_DEF,
         "code": HEADER + "DEF AjusterJauge(n) ->\n"
                 "    _retour = n + 1\n"
                 "CALL AjusterJauge(2) -> r\n! r\n",
         "expected_output": ["3"]},
        {"prompt": PROMPT_DEF,
         "code": HEADER + "DEF CalibrerJauge(n) ->\n"
                 "    _retour = n + 1\n"
                 "CALL CalibrerJauge(2) -> r\n! r\n",
         "expected_output": ["3"]},
    ]
    out = replay_saved_outputs(rows)
    assert out["n"] == 2
    assert out["by_first_gap"]["imposed_name_mismatch"] == 1
    assert out["by_first_gap"]["ok"] == 1
    assert "AjusterJauge" not in str(out)


# --- Régressions Ylan 6426016364 : verdict global trompeur ---

PROMPT_STOCK = "État fourni : `stock` vaut 42. Affiche `stock`."


def test_stock_absent_is_gap_not_ok():
    verdict = verify_contract(PROMPT_STOCK, HEADER + "! 42\n",
                              ["42"])
    assert verdict["first_gap"] == "state_init_mismatch"
    assert verdict["status"] == "gap" and not verdict["ok"]


def test_stock_wrong_initial_value_is_gap():
    verdict = verify_contract(
        PROMPT_STOCK, HEADER + "stock = 13\n! stock\n", ["13"])
    assert verdict["first_gap"] == "state_init_mismatch"
    assert not verdict["ok"]


def test_stock_init_only_inside_function_is_gap():
    code = (HEADER + "DEF Lire() ->\n    stock = 42\n"
            "    _retour = stock\nCALL Lire() -> r\n! r\n")
    verdict = verify_contract(PROMPT_STOCK, code, ["42"])
    assert verdict["first_gap"] == "state_init_mismatch"


def test_signature_param_mismatch():
    prompt = ("Définis exactement `DEF Utiliser(n)` qui renvoie "
              "n. Appelle `Utiliser` avec 2 et affiche.")
    code = (HEADER + "DEF Utiliser(m) ->\n    _retour = m\n"
            "CALL Utiliser(2) -> r\n! r\n")
    verdict = verify_contract(prompt, code, ["2"])
    assert verdict["first_gap"] == "signature_mismatch"
    assert not verdict["ok"]


def test_protected_write_in_loop_rejected():
    prompt = ("État fourni : `temoin_fixe` vaut 7 et ne doit "
              "pas changer. Affiche `temoin_fixe`.")
    code = (HEADER + "% 2 ->\n    temoin_fixe = 7\n"
            "! temoin_fixe\n")
    verdict = verify_contract(prompt, code, ["7"])
    assert verdict["first_gap"] == "protected_state_modified"
    assert not verdict["ok"]


def test_no_expected_trace_is_unverifiable_not_ok():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "CALL CalibrerJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code)
    assert verdict["status"] == "unverifiable"
    assert verdict["first_gap"] == "unverifiable"
    assert not verdict["ok"]
    assert "respecté" not in verdict["explanation"]


def test_non_literal_init_is_unverifiable():
    verdict = verify_contract(
        PROMPT_STOCK,
        HEADER + "base = 40\nstock = base + 2\n! stock\n",
        ["42"])
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]


def test_execution_engine_not_called_on_static_gap(monkeypatch):
    import shion_data.contract_runtime as contract_runtime

    def boom(*args, **kwargs):
        raise AssertionError("moteur d'exécution appelé")

    monkeypatch.setattr(contract_runtime, "verify_code", boom)
    verdict = verify_contract(PROMPT_STOCK, HEADER + "! 42\n",
                              ["42"])
    assert verdict["first_gap"] == "state_init_mismatch"
    bad = verify_contract(PROMPT_DEF, HEADER + "DEF (\n", ["3"])
    assert bad["first_gap"] == "parse_error"


def test_verified_status_only_when_trace_checked():
    code = (HEADER + "stock = 42\n! stock\n")
    verdict = verify_contract(PROMPT_STOCK, code, ["42"])
    assert verdict["status"] == "verified" and verdict["ok"]


# --- Régressions Ylan 6426043899 : deux faux positifs ---

PROMPT_PROTECTED_STOCK = (
    "État fourni : `stock` vaut 42 et ne doit pas changer. "
    "Affiche `stock`.")


def test_call_return_writing_protected_state_is_gap():
    code = (HEADER + "stock = 42\nDEF F(n) ->\n"
            "    _retour = n + 1\nCALL F(1) -> stock\n"
            "! stock\n")
    verdict = verify_contract(PROMPT_PROTECTED_STOCK, code,
                              ["2"])
    assert verdict["first_gap"] == "protected_state_modified"
    assert verdict["status"] == "gap" and not verdict["ok"]


def test_untracked_effect_makes_protected_unverifiable():
    code = (HEADER + 'stock = 42\nSTR.LEN "a" -> stock\n'
            "! 42\n")
    verdict = verify_contract(PROMPT_PROTECTED_STOCK, code,
                              ["42"])
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]
    assert "effects_tracked" not in verdict["covered"]


def test_imposed_while_absent_despite_good_output():
    prompt = "Affiche 42 avec une boucle WHILE (`%%`)."
    verdict = verify_contract(prompt, HEADER + "! 42\n",
                              ["42"])
    assert verdict["first_gap"] == "construct_missing"
    assert verdict["status"] == "gap" and not verdict["ok"]


def test_imposed_while_present_is_presence_only():
    # Présence AST != emploi effectif (Ylan 6426072555) :
    # étiquetée présence, emploi effectif non vérifiable.
    prompt = "Affiche 42 avec une boucle WHILE (`%%`)."
    code = (HEADER + "i = 0\n%% i < 1 ->\n"
            "    i = i + 1\n! 42\n")
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]
    assert any(k.startswith("construct_presence:")
               for k in verdict["covered"])
    assert not any(k.startswith("construct_effective_use:")
                   for k in verdict["covered"])


def test_imposed_condition_absent_is_gap():
    prompt = "Affiche 42 avec une condition (~)."
    verdict = verify_contract(prompt, HEADER + "! 42\n",
                              ["42"])
    assert verdict["first_gap"] == "construct_missing"


def test_while_only_in_uncalled_function_is_gap():
    prompt = "Affiche 42 avec une boucle WHILE (`%%`)."
    code = (HEADER + "DEF F() ->\n    i = 0\n"
            "    %% i < 1 ->\n        i = i + 1\n"
            "    _retour = i\n! 42\n")
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["first_gap"] == "construct_missing"


# --- Régressions Ylan 6426072555 : présence != emploi effectif ---


def test_zero_turn_while_constant_display_not_verified():
    prompt = "Affiche 42 avec une boucle WHILE (`%%`)."
    code = (HEADER + "i = 0\n%% i < 0 ->\n"
            "    i = i + 1\n! 42\n")
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]
    assert any("emploi effectif" in verdict["explanation"]
               for _ in [0])


def test_repetition_wrong_literal_is_gap():
    prompt = "Affiche 1 sept fois avec une répétition (`% 7`)."
    code = HEADER + "% 1 ->\n    ! 1\n"
    verdict = verify_contract(prompt, code, ["1"])
    assert verdict["first_gap"] == "construct_literal_mismatch"
    assert verdict["status"] == "gap" and not verdict["ok"]
    assert not any("répétition" in k
                   for k in verdict["covered"]
                   if k.startswith("construct_literal:"))


def test_repetition_right_literal_presence_only():
    prompt = "Affiche 1 sept fois avec une répétition (`% 7`)."
    code = HEADER + "% 7 ->\n    ! 1\n"
    verdict = verify_contract(prompt, code, ["1"] * 7)
    # Littéral exact couvert, emploi effectif non vérifiable.
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]
    assert any(k.startswith("construct_literal:")
               for k in verdict["covered"])
    assert any(k.startswith("construct_presence:")
               for k in verdict["covered"])


def test_repetition_non_literal_count_unverifiable():
    prompt = "Affiche 1 sept fois avec une répétition (`% 7`)."
    code = HEADER + "n = 7\n% n ->\n    ! 1\n"
    verdict = verify_contract(prompt, code, ["1"] * 7)
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]


def test_condition_present_effective_use_unverifiable():
    prompt = "Affiche 42 avec une condition (~)."
    code = HEADER + "~ 1 == 1 ->\n    ! 42\n"
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["status"] == "unverifiable"
    assert not verdict["ok"]
    assert any(k.startswith("construct_presence:")
               for k in verdict["covered"])


# Lot C : témoins synthétiques inédits, indépendants des panels et modèles.
_PROMPT_WHILE = "Affiche 23 en utilisant une boucle WHILE (`%%`)."
_LOOP_FN = (
    "DEF AvancerBalise(n) ->\n"
    "    %% n < 23 ->\n"
    "        n = n + 1\n"
    "    _retour = n\n"
)


def test_while_in_helper_of_uncalled_function_not_credited():
    code = (HEADER + _LOOP_FN
            + "DEF RouteOubliee() ->\n"
              "    CALL AvancerBalise(22) -> r\n"
              "    _retour = r\n! 23\n")
    verdict = verify_contract(_PROMPT_WHILE, code, ["23"])
    assert verdict["first_gap"] == "construct_missing"
    assert verdict["checks"]["construct_presence:boucle WHILE (%%)"] is False


def test_recursive_helper_without_entry_not_credited():
    code = (HEADER + "DEF ResteInvisible(n) ->\n"
            "    %% n > 0 ->\n"
            "        CALL ResteInvisible(n - 1) -> r\n"
            "        n = 0\n"
            "    _retour = n\n! 23\n")
    verdict = verify_contract(_PROMPT_WHILE, code, ["23"])
    assert verdict["first_gap"] == "construct_missing"


def test_reachable_helper_via_assignment_call_counts_as_presence_only():
    code = (HEADER + _LOOP_FN
            + "DEF EntrerBalise() ->\n"
              "    r = CALL AvancerBalise(22)\n"
              "    _retour = r\n"
              "r = CALL EntrerBalise()\n! r\n")
    verdict = verify_contract(_PROMPT_WHILE, code, ["23"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["construct_presence:boucle WHILE (%%)"] is True
    assert verdict["checks"]["construct_effective_use:boucle WHILE (%%)"] == "unverifiable"


def test_reachable_helper_via_direct_call_counts_as_presence_only():
    code = (HEADER + _LOOP_FN
            + "DEF EntrerBalise() ->\n"
              "    CALL AvancerBalise(22) -> r\n"
              "    _retour = r\n"
              "CALL EntrerBalise() -> r\n! r\n")
    verdict = verify_contract(_PROMPT_WHILE, code, ["23"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["construct_presence:boucle WHILE (%%)"] is True


def test_required_recursive_function_needs_entry_call():
    prompt = "Définis `DEF Eclairer(n)`, appelle-la puis affiche 23."
    code = (HEADER + "DEF Eclairer(n) ->\n"
            "    CALL Eclairer(n) -> r\n"
            "    _retour = r\n! 23\n")
    verdict = verify_contract(prompt, code, ["23"])
    assert verdict["first_gap"] == "def_call_incoherent"
    assert not verdict["ok"]


def test_unexecuted_root_branch_does_not_prove_effective_use():
    code = (HEADER + _LOOP_FN
            + "~ 0 == 1 ->\n"
              "    CALL AvancerBalise(22) -> r\n"
              "! 23\n")
    verdict = verify_contract(_PROMPT_WHILE, code, ["23"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["construct_effective_use:boucle WHILE (%%)"] == "unverifiable"


def test_matching_quoted_state_is_verified():
    prompt = 'État fourni : `phase` vaut "en veille". Affiche `phase`.'
    code = HEADER + 'phase = "en veille"\n! phase\n'
    verdict = verify_contract(prompt, code, ["en veille"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["state_init:phase"] is True


def test_matching_numeric_string_state_is_verified_as_text():
    prompt = '`capteur` vaut "007". Affiche `capteur`.'
    code = HEADER + 'capteur = "007"\n! capteur\n'
    verdict = verify_contract(prompt, code, ["007"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["state_init:capteur"] is True


def test_different_quoted_state_fails_even_with_right_output():
    prompt = '`phase` vaut "en veille". Affiche "en veille".'
    code = HEADER + 'phase = "active"\n! "en veille"\n'
    verdict = verify_contract(prompt, code, ["en veille"])
    assert verdict["first_gap"] == "state_init_mismatch"
    assert "run" not in verdict["checks"]


def test_multiword_string_cannot_be_modified_then_restored():
    prompt = '`mode` vaut "en pause" et doit rester inchangé. Affiche `mode`.'
    code = HEADER + 'mode = "en pause"\nmode = "actif"\nmode = "en pause"\n! mode\n'
    verdict = verify_contract(prompt, code, ["en pause"])
    assert verdict["first_gap"] == "protected_state_modified"
    assert "run" not in verdict["checks"]


def test_preservation_fallback_only_freezes_the_named_state():
    prompt = ("État fourni : `palier` vaut 9 ; la valeur doit rester inchangée. "
              "État fourni : `tempo` vaut 2. Ajoute 3 à `tempo`, puis affiche-le.")
    code = HEADER + "palier = 9\ntempo = 2\ntempo = tempo + 3\n! tempo\n"
    verdict = verify_contract(prompt, code, ["5"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["protected:palier"] is True
    assert "protected:tempo" not in verdict["checks"]


def test_matching_plain_decimal_state_is_verified_without_rounding():
    prompt = '`niveau` vaut -1.250. Affiche `niveau`.'
    code = HEADER + "niveau = -1.25\n! niveau\n"
    verdict = verify_contract(prompt, code, ["-1.25"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["state_init:niveau"] is True


def test_fractional_state_cannot_be_truncated_to_integer():
    prompt = '`niveau` vaut -1.25. Affiche `niveau`.'
    code = HEADER + "niveau = -1\n! niveau\n"
    verdict = verify_contract(prompt, code, ["-1"])
    assert verdict["first_gap"] == "typed_state_mismatch"
    assert "run" not in verdict["checks"]


def test_different_decimal_is_rejected_even_with_the_expected_output():
    prompt = '`niveau` vaut 1.25. Affiche 1.25.'
    code = HEADER + "niveau = 1.26\n! 1.25\n"
    verdict = verify_contract(prompt, code, ["1.25"])
    assert verdict["first_gap"] == "state_init_mismatch"
    assert "run" not in verdict["checks"]


def test_wrong_call_arity_is_a_static_gap_even_on_unexecuted_path():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "~ 0 == 1 ->\n"
            "    CALL CalibrerJauge() -> r\n"
            "! 3\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "def_call_incoherent"
    assert verdict["checks"]["def_call_coherent"] is False
    assert "run" not in verdict["checks"]


def test_wrong_assignment_call_arity_is_a_static_gap():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "r = CALL CalibrerJauge(2, 8)\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "def_call_incoherent"
    assert verdict["checks"]["def_call_coherent"] is False
    assert "run" not in verdict["checks"]


def test_assignment_call_preserves_valid_argument_count():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "r = CALL CalibrerJauge(1 + 1)\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["checks"]["def_call_coherent"] is True
    assert verdict["status"] == "verified"


SCOPED_WHILE = (
    "Définis `DEF Cumuler(n)`. Utilise une boucle WHILE dans la "
    "fonction `Cumuler`. Appelle-la avec 2 et affiche le résultat."
)


def test_required_while_outside_named_function_is_not_credited():
    code = (HEADER + "DEF Cumuler(n) ->\n    _retour = n\n"
            "i = 0\n%% i < 1 ->\n    i = i + 1\n"
            "CALL Cumuler(2) -> r\n! r\n")
    verdict = verify_contract(SCOPED_WHILE, code, ["2"])
    assert verdict["first_gap"] == "construct_missing"
    assert verdict["checks"]["construct_scope:while:Cumuler"] is False
    assert "run" not in verdict["checks"]


def test_required_while_in_reached_helper_is_not_directly_inside_target():
    code = (HEADER + "DEF Compter(n) ->\n    i = 0\n"
            "    %% i < n ->\n        i = i + 1\n    _retour = i\n"
            "DEF Cumuler(n) ->\n    CALL Compter(n) -> _retour\n"
            "CALL Cumuler(2) -> r\n! r\n")
    verdict = verify_contract(SCOPED_WHILE, code, ["2"])
    assert verdict["first_gap"] == "construct_missing"
    assert verdict["checks"]["construct_scope:while:Cumuler"] is False


def test_required_while_inside_target_has_presence_not_execution_proof():
    code = (HEADER + "DEF Cumuler(n) ->\n    i = 0\n"
            "    %% i < n ->\n        i = i + 1\n    _retour = i\n"
            "CALL Cumuler(2) -> r\n! r\n")
    verdict = verify_contract(SCOPED_WHILE, code, ["2"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["construct_scope:while:Cumuler"] is True
    assert verdict["checks"]["construct_effective_use:boucle WHILE (%%)"] == "unverifiable"


def test_correct_arity_call_in_unexecuted_branch_cannot_certify_contract():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "~ 0 == 1 ->\n    CALL CalibrerJauge(2) -> r\n"
            "! 3\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_effective_use:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_call_after_stop_cannot_certify_contract():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "! 3\n@STOP\nCALL CalibrerJauge(2) -> r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_effective_use:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_direct_assignment_call_in_straight_line_remains_verifiable():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    _retour = n + 1\n"
            "r = CALL CalibrerJauge(2)\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["call_effective_use:CalibrerJauge"] is True


def test_homonymous_definitions_do_not_certify_an_imposed_signature():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 1\n"
            "DEF CalibrerJauge(autre) ->\n    _retour = 3\n"
            "CALL CalibrerJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["signature:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["call_effective_use:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_homonymous_definitions_with_no_matching_signature_are_still_a_gap():
    code = (HEADER + "DEF CalibrerJauge(a) ->\n    _retour = a + 1\n"
            "DEF CalibrerJauge(b) ->\n    _retour = b + 1\n"
            "CALL CalibrerJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["first_gap"] == "signature_mismatch"
    assert verdict["checks"]["signature:CalibrerJauge"] is False
    assert "run" not in verdict["checks"]


def test_while_in_only_one_homonym_does_not_certify_scope():
    code = (HEADER + "DEF Cumuler(n) ->\n    i = 0\n"
            "    %% i < n ->\n        i = i + 1\n    _retour = i\n"
            "DEF Cumuler(n) ->\n    _retour = n\n"
            "CALL Cumuler(2) -> r\n! r\n")
    verdict = verify_contract(SCOPED_WHILE, code, ["2"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["construct_scope:while:Cumuler"] == "unverifiable"


def test_literal_output_cannot_certify_requested_call_result():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 100\n"
            "CALL CalibrerJauge(2) -> r\n! 3\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_overwritten_call_destination_cannot_certify_requested_result():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 100\n"
            "r = CALL CalibrerJauge(2)\nr = 3\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] == "unverifiable"


def test_direct_unmodified_destination_is_output_evidence():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 1\n"
            "CALL CalibrerJauge(2) -> r\nautre = 10\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] is True


def test_alias_output_is_conservatively_unverifiable():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 1\n"
            "r = CALL CalibrerJauge(2)\nalias = r\n! alias\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_protected_initialization_after_stop_is_unverifiable():
    prompt = '`stock` vaut 42 et doit rester inchangé. Affiche 42.'
    verdict = verify_contract(prompt, HEADER + "! 42\n@STOP\nstock = 42\n", ["42"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["protected:stock"] == "unverifiable"
    assert verdict["checks"]["state_init:stock"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_protected_initialization_in_dead_branch_is_unverifiable():
    prompt = '`stock` vaut 42 et doit rester inchangé. Affiche 42.'
    code = HEADER + "~ 0 == 1 ->\n    stock = 42\n! 42\n"
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["protected:stock"] == "unverifiable"
    assert verdict["checks"]["state_init:stock"] == "unverifiable"


def test_protected_initialization_without_expected_value_still_needs_execution():
    prompt = '`stock` doit rester inchangé. Affiche 42.'
    verdict = verify_contract(prompt, HEADER + "! 42\n@STOP\nstock = 42\n", ["42"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["protected:stock"] == "unverifiable"


def test_protected_initialization_before_stop_is_verified():
    prompt = '`stock` vaut 42 et doit rester inchangé. Affiche `stock`.'
    verdict = verify_contract(prompt, HEADER + "stock = 42\n! stock\n@STOP\n", ["42"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["protected:stock"] is True
    assert verdict["checks"]["state_init:stock"] is True


def test_stop_inside_required_call_does_not_certify_result_output():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n    _retour = n + 100\n"
            "    ! 3\n    @STOP\nCALL CalibrerJauge(2) -> r\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_effective_use:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] == "unverifiable"
    assert verdict["checks"]["trace"] is True


def test_stop_in_nested_call_does_not_certify_assignment_call_output():
    code = (HEADER + "DEF Interrompre() ->\n    ! 3\n    @STOP\n"
            "DEF CalibrerJauge(n) ->\n    CALL Interrompre()\n"
            "    _retour = n + 1\nr = CALL CalibrerJauge(2)\n! r\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "unverifiable"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] == "unverifiable"


def test_unreached_internal_stop_and_later_outer_stop_keep_output_verified():
    code = (HEADER + "DEF CalibrerJauge(n) ->\n"
            "    ~ n < 0 ->\n        @STOP\n"
            "    _retour = n + 1\nCALL CalibrerJauge(2) -> r\n! r\n@STOP\n")
    verdict = verify_contract(PROMPT_DEF, code, ["3"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["call_result_output:CalibrerJauge"] is True


def test_decimal_protected_state_modified_then_restored_is_rejected():
    prompt = ("État fourni : `niveau` vaut 1.25 ; la valeur doit rester "
              "inchangée. Affiche `niveau`.")
    code = HEADER + "niveau = 1.25\nniveau = 2.5\nniveau = 1.25\n! niveau\n"
    verdict = verify_contract(prompt, code, ["1.25"])
    assert verdict["first_gap"] == "protected_state_modified"
    assert verdict["checks"]["protected:niveau"] is False
    assert "run" not in verdict["checks"]


def test_decimal_protected_state_intact_remains_verified():
    prompt = ("État fourni : `niveau` vaut 1.25 ; la valeur doit rester "
              "inchangée. Affiche `niveau`.")
    verdict = verify_contract(prompt, HEADER + "niveau = 1.25\n! niveau\n", ["1.25"])
    assert verdict["status"] == "verified"
    assert verdict["checks"]["protected:niveau"] is True
