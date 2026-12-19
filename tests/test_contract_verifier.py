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
