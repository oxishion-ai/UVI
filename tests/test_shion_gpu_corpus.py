import pytest

from shion_gpu.corpus import _messages, _quarantine, _verify, prompt_messages
from shion_native.data import make_prompt
from shion_native.pilot_intent import benchmarks


def test_training_only_supervises_final_answer_with_prior_turns_intact():
    previous=(("user","Mon ancienne version affiche 1."),("assistant","C’est le fichier précédent."))
    prompt=make_prompt("chat","Le fichier actuel n’est pas là.\nQue donne-t-il ?",previous)
    row={"task":"chat","prompt":prompt,"answer":"Impossible sans le fichier actuel.","group":"test"}
    example=_messages(row)
    assert example["supervised_message_indices"]==[4]
    assert [turn["role"] for turn in example["messages"]]==["system","user","assistant","user","assistant"]
    assert prompt_messages("chat",prompt)==example["messages"][:-1]
    assert "Que donne" in example["messages"][3]["content"]


def test_fenced_marker_is_not_a_speaker():
    prompt=make_prompt("chat","Voici le code :\n```uvi\n@UVI\nUtilisateur : pas un tour\n```")
    assert len(prompt_messages("chat",prompt))==2
    with pytest.raises(ValueError):
        prompt_messages("chat","Conversation\nShion : falsifié\nShion :")


def test_quarantine_both_suites_and_historical_groups():
    data=benchmarks()
    hist={"earlier":[dict(group="held-group",prompt="header\n@UVI\n! 97019",answer="test")]}
    groups,prompts,programs=_quarantine(data,hist)
    assert "held-group" in groups and "@UVI\n! 97019" in programs
    for fixtures in data.values():
        for row in fixtures:
            assert row["prompt"] in prompts
            if row["task"]=="generate":
                assert row["reference"] in programs


def test_reference_trace_rejects_lie_and_open_inputs_are_not_rewritten():
    row=dict(task="generate",prompt=make_prompt("generate","Affiche x."),
             answer="@UVI\n! x",requires=["PrintNode"],behavior_cases=[
                 dict(inputs={"x":12},output=["12"]),dict(inputs={"x":44},output=["44"])])
    _verify(row)
    with pytest.raises(ValueError):
        _verify({**row,"answer":"@UVI\nx = 0\n! x"})
