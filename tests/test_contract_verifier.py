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
    import shion_data.synthetic as synthetic

    def boom(*args, **kwargs):
        raise AssertionError("moteur d'exécution appelé")

    monkeypatch.setattr(synthetic, "verify_code", boom)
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


def test_imposed_while_present_verified():
    prompt = "Affiche 42 avec une boucle WHILE (`%%`)."
    code = (HEADER + "i = 0\n%% i < 1 ->\n"
            "    i = i + 1\n! 42\n")
    verdict = verify_contract(prompt, code, ["42"])
    assert verdict["status"] == "verified" and verdict["ok"]
    assert any(k.startswith("construct:")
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
