import json
import subprocess
import sys

from shion_native.intent_eval import behavior, dialogue, evaluate_contracts, suites


def test_shape_validity_execution_and_multi_input_intent_are_independent():
    f = suites()[0]
    hardcode = "@UVI\n~ 1 ->\n    ! 3\n|| ->\n    ! 3"
    result = behavior(hardcode,f["cases"],requires=f["requires"])
    assert result["parser_valid"] and result["executed"] == 4
    assert result["intent_cases"] == 1 and not result["intent"]
    trap = behavior("@UVI\n! 1 / 0",f["cases"])
    assert trap["parser_valid"] and trap["executed"] == 0
    assert not behavior("garbage",f["cases"])["parser_valid"]


def test_capability_gate_and_prompt_only_contract():
    f = suites()[0]
    calls = []
    def generate(text):
        calls.append(text)
        return '@UVI\nMODULE "hors-perimetre.uvi" -> x\n! 3'
    result = evaluate_contracts(generate,[f])["records"][0]
    assert len(calls) == 1 and calls[0].endswith(f["prompt"])
    assert f["id"] not in calls[0] and "12" not in calls[0]
    assert result["parser_valid"] and not result["capability_free"] and result["executed"] == 0


def test_dialogue_distinguishes_facts_contradictions_and_length():
    rules = {"required":[[r"indice 0"]],"forbidden":[r"indice 1"],"max_words":6}
    assert dialogue("Le premier a l’indice 0.",**rules)["passes"]
    assert not dialogue("Indice 0 ou indice 1.",**rules)["factual"]
    long = dialogue("Le premier a l’indice 0. " + "Encore. "*12,**rules)
    assert long["factual"] and not long["concise"] and not long["passes"]


def test_public_cli_fixture_smoke():
    result = subprocess.run([sys.executable,"-m","shion_native.intent_eval","--fixture-smoke"],
                            check=True,capture_output=True,text=True)
    totals = json.loads(result.stdout)["totals"]
    assert totals["executed_cases"] == totals["intent_cases"] == 14
    assert totals["factual"] == totals["concise"] == 4


def test_typed_state_rejects_correct_display_with_wrong_value_type():
    f = next(f for f in suites() if f["id"] == "typed-state")
    wrong = "@UVI\n~ valeur == 0 ->\n    resultat = 0\n|| ->\n    resultat = valeur\n! resultat"
    result = behavior(wrong,f["cases"],requires=f["requires"])
    assert result["executed"] == 3 and result["intent_cases"] == 2 and not result["intent"]
