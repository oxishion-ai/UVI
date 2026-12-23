"""Synthetic request and response rehearsal; no model, HTTP or private lots."""
import json
import pytest

from shion_data.def_while_grammar_wire_prep import (
    ARMS, MODEL_ALIAS, PATH, PINNED_GRAMMAR, FakeChatTransport, SyntheticReply,
    build_pair, canonical, classify, decode_reply, paired_schedule, run_dry, sha,
)


def case(i):
    # Transport-only synthetic witness, not a held-out evaluation example.
    return dict(id=f"wire_fixture_{i}", family="wire_rehearsal",
                function=f"WireFixture{i}", params=["n"],
                instruction="Témoin factice : ajoute onze à chaque tour.",
                visible=[dict(args=[1], expected=11), dict(args=[3], expected=33)],
                probes=[dict(args=[0], expected=0), dict(args=[2], expected=22),
                        dict(args=[4], expected=44)])


CASES = [case(i) for i in range(4)]


def script(c, step=11):
    name = c["function"]
    return (f"@UVI\nDEF {name}(n) ->\n    a = 0\n    %% n > 0 ->\n"
            f"        a = a + {step}\n        n = n - 1\n    _retour = a\n"
            f"CALL {name}(1) -> x\n! x\nCALL {name}(3) -> y\n! y\n")


def test_same_prompt_and_parameters_only_grammar_changes():
    raw, constrained = map(json.loads, build_pair(CASES[0]))
    grammar = constrained.pop("grammar")
    assert sha(grammar.encode()) == PINNED_GRAMMAR
    assert raw == constrained
    assert "expected" not in json.dumps(raw)
    assert "probes" not in json.dumps(raw)


def test_counterbalanced_frozen_pair_order():
    schedule = paired_schedule(CASES)
    assert len(schedule) == 8
    for i in range(4):
        pair = schedule[2*i:2*i+2]
        assert [x[0]["id"] for x in pair] == [CASES[i]["id"]]*2
        assert tuple(x[1] for x in pair) == (ARMS if i % 2 == 0 else ARMS[::-1])


@pytest.mark.parametrize("panel", [[], CASES[:3], CASES[:3]+[CASES[0]], CASES+[case(9)]])
def test_bad_panel_rejected(panel):
    with pytest.raises(ValueError):
        paired_schedule(panel)


def test_complete_mock_rehearsal_with_regressions_and_no_repair():
    schedule = paired_schedule(CASES)
    replies = []
    for c, arm, _ in schedule:
        i = CASES.index(c)
        text, reason = script(c), "stop"
        if i == 0 and arm == "baseline":
            text = text.removeprefix("@UVI\n")
        if i == 1 and arm == "grammar":
            text = script(c, 12)  # parse-valid wrong arithmetic
        if i == 2 and arm == "grammar":
            reason = "length"  # even a complete-looking prefix gets no credit
        if i == 3 and arm == "baseline":
            text = text.replace("DEF WireFixture3(n) ->", "DEF WireFixture3(n)")
        replies.append(SyntheticReply.from_text(text, reason))
    fake = FakeChatTransport(replies)
    report = run_dry(CASES, fake)
    assert report["fake_backend"] is True and not report["generation_authorized"]
    assert fake.calls == [("POST", PATH, body) for _, _, body in schedule]
    s = report["summary"]
    assert s["attempted"] == 8 and s["not_sent"] == 0
    assert s["complete_pairs"] == 4 and s["incomplete_pairs"] == 0
    assert s["gains"] == 2 and s["losses"] == 2
    assert s["arms"]["grammar"]["length"] == 1
    assert s["arms"]["grammar"]["format_ok"] == 4
    assert s["arms"]["baseline"]["format_ok"] == 3
    assert {r["score"]["first_gap"] for r in report["rows"]} >= {
        "raw_format", "parse", "trace_mismatch", "length_no_credit"}
    serialized = json.dumps(report)
    for c, reply in zip(schedule, replies):
        assert decode_reply(reply)[0] not in serialized
        assert c[0]["function"] not in serialized
    assert "messages" not in serialized and "content" not in serialized
    with pytest.raises(TypeError):
        run_dry(CASES, fake)


@pytest.mark.parametrize("reply", [
    SyntheticReply(b'{}', 500),
    SyntheticReply(b'not-json'),
    SyntheticReply(b'{"model":"a","model":"b","choices":[]}'),
    SyntheticReply(canonical({"model":"other","choices":[]})),
    SyntheticReply(canonical({"model":MODEL_ALIAS,"choices":[]})),
    SyntheticReply(canonical({"model":MODEL_ALIAS,"choices":[{"message":{"content":42},"finish_reason":"stop"}]})),
    SyntheticReply(canonical({"model":MODEL_ALIAS,"choices":[{"message":{"content":"x"},"finish_reason":"error"}]})),
    SyntheticReply(canonical({"model":MODEL_ALIAS,"choices":[{"message":{"content":"x","tool_calls":[]},"finish_reason":"stop"}]})),
])
def test_transport_errors_stop_without_retry(reply):
    fake = FakeChatTransport([reply]+[SyntheticReply.from_text(script(CASES[0]))]*7)
    report = run_dry(CASES, fake)
    assert len(fake.calls) == 1
    assert report["rows"][0]["status"] == "infra_failure"
    assert report["summary"]["not_sent"] == 7
    assert report["summary"]["complete_pairs"] == 0


def test_bad_transport_not_called():
    class Trap:
        def exchange(self, *_):
            raise AssertionError("real transport invoked")
    with pytest.raises(TypeError):
        run_dry(CASES, Trap())


def test_length_keeps_raw_observation_but_never_runs_vm(monkeypatch):
    def forbidden(*_):
        raise AssertionError("length entered VM")
    monkeypatch.setattr("shion_data.def_while_grammar_wire_prep.bounded_score", forbidden)
    row = classify(CASES[0], SyntheticReply.from_text(script(CASES[0]), "length"))
    assert row["score"]["parse"] is True
    assert row["score"]["vm_faithful_dev"] is False


def test_fake_requires_exactly_eight_recorded_responses():
    reply = SyntheticReply.from_text(script(CASES[0]))
    for count in (0, 7, 9):
        with pytest.raises(TypeError):
            FakeChatTransport([reply]*count)


def test_retired_or_private_id_cannot_be_used_in_dry_protocol():
    changed = [dict(CASES[0], id="retired_eval_case")] + CASES[1:]
    with pytest.raises(ValueError):
        paired_schedule(changed)
