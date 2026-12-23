"""In-memory transport rehearsal only; deliberately no real dispatch path.

One future comparison changes ONLY the grammar field. Prompts, settings,
scorer, ordering and denominators are fixed before any future measurement.
This module accepts no server address, API key, lot path or launch approval.
"""
import hashlib
import json
from dataclasses import dataclass

from shion_data.def_while_diagnostic_runner import (
    MODEL_ALIAS, SETTINGS, SYSTEM, make_prompt, bounded_score,
)
from shion_data.def_while_grammar_prep import prepare_constraint
from shion_data.def_while_observability import observe

ARMS = ("baseline", "grammar")
MAX_REQUESTS = 8
PATH = "/v1/chat/completions"
PINNED_GRAMMAR = "3baa9e18c7cd4bf00f54eed22894165be44567c865dee5900f9de3cb461aecc1"
_SAMPLING = ("temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "seed")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build_pair(case):
    """Pure JSON serialization preview; only the grammar field differs."""
    constraint = prepare_constraint()
    if (constraint["generation_authorized"] is not False
            or constraint["grammar_sha256"] != PINNED_GRAMMAR):
        raise ValueError("grammar_identity")
    # Same literal reminder for both arms; invariant is not varied here.
    payload = dict(model=MODEL_ALIAS, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": make_prompt(case, "rappel")},
    ], **{k: SETTINGS[k] for k in _SAMPLING})
    return (canonical(payload),
            canonical({**payload, **constraint["candidate_fields"]}))


def paired_schedule(cases):
    """Exactly four paired synthetic cases, counterbalanced AB/BA/AB/BA."""
    ids = [c["id"] for c in cases]
    if len(cases) != 4 or set(ids) != {f"wire_fixture_{i}" for i in range(4)}:
        raise ValueError("exact_four_distinct_cases")
    schedule = []
    for i, case in enumerate(cases):
        baseline, grammar = build_pair(case)
        pair = [(case, ARMS[0], baseline), (case, ARMS[1], grammar)]
        schedule.extend(pair if i % 2 == 0 else pair[::-1])
    return schedule


@dataclass(frozen=True)
class SyntheticReply:
    body: bytes
    status: int = 200

    @classmethod
    def from_text(cls, text, reason="stop"):
        return cls(canonical({"model": MODEL_ALIAS, "choices": [
            {"message": {"content": text}, "finish_reason": reason}
        ]}))


class FakeChatTransport:
    """No sockets ever opened. Consumes each prerecorded reply at most once."""
    def __init__(self, replies):
        self._replies = tuple(replies)
        if len(self._replies) != MAX_REQUESTS or any(type(r) is not SyntheticReply for r in self._replies):
            raise TypeError("eight_synthetic_replies_required")
        self.calls = []

    def exchange(self, method, path, body):
        if method != "POST" or path != PATH or type(body) is not bytes:
            raise ValueError("unexpected_wire")
        n = len(self.calls)
        if n >= MAX_REQUESTS or n >= len(self._replies):
            raise ValueError("fake_budget_exhausted")
        self.calls.append((method, path, body))
        return self._replies[n]


def decode_reply(reply):
    if type(reply) is not SyntheticReply or type(reply.status) is not int or reply.status != 200:
        raise ValueError("http_status")
    if type(reply.body) is not bytes or len(reply.body) > 65536:
        raise ValueError("response_size")
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate_response_key")
            result[k] = v
        return result
    def reject_constant(_):
        raise ValueError("invalid_json_constant")
    data = json.loads(reply.body.decode("utf-8"), object_pairs_hook=unique,
                      parse_constant=reject_constant)
    if not isinstance(data, dict) or data.get("model") != MODEL_ALIAS:
        raise ValueError("response_model")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("response_choice")
    choice = choices[0]
    message, reason = choice.get("message"), choice.get("finish_reason")
    if (not isinstance(message, dict) or "tool_calls" in message or "function_call" in message
            or type(message.get("content")) is not str or reason not in ("stop", "length")):
        raise ValueError("response_shape")
    text = message["content"]
    text.encode("utf-8")  # fail closed for an invalid Unicode scalar
    return text, reason


def classify(case, reply):
    """No repair or extraction; length is terminal non-credit, non-VM."""
    text, reason = decode_reply(reply)
    row = {"status": "response", "finish_reason": reason,
           "response_sha256": sha(text.encode("utf-8"))}
    if reason == "length":
        observation = observe(text)
        score = {"observation": observation,
                 "format": observation["format_code"] == "FORMAT_OK",
                 "parse": (None if observation["format_code"] != "FORMAT_OK"
                           else observation["parse"]["code"] == "PARSE_OK"),
                 "first_gap": "length_no_credit",
                 "vm_faithful_dev": False}
    else:
        score = bounded_score(case, text, 30)
    row["score"] = score
    row["measured"] = type(score.get("vm_faithful_dev")) is bool
    return row


def summarize(rows, scheduled=MAX_REQUESTS):
    """Separate scheduled, completed and measured, compare only full pairs."""
    arms = {}
    for arm in ARMS:
        members = [r for r in rows if r["arm"] == arm]
        scores = [r["score"] for r in members if r.get("status") == "response"]
        arms[arm] = {
            "scheduled": 4,
            "attempted": len(members),
            "responses": len(scores),
            "measured": sum(r.get("measured") is True for r in members),
            "format_ok": sum(s.get("format") is True for s in scores),
            "parse_evaluated": sum(type(s.get("parse")) is bool for s in scores),
            "parse_ok": sum(s.get("parse") is True for s in scores),
            "length": sum(r.get("finish_reason") == "length" for r in members),
            "vm_faithful": sum(s.get("vm_faithful_dev") is True for s in scores),
        }
    pairs = []
    for identity in sorted({r["id"] for r in rows}):
        matched = [r for r in rows if r["id"] == identity and r.get("measured") is True]
        if len(matched) == 2 and {r["arm"] for r in matched} == set(ARMS):
            pairs.append({r["arm"]: r["score"]["vm_faithful_dev"] for r in matched})
    return {"scheduled": scheduled, "attempted": len(rows),
            "not_sent": scheduled - len(rows), "arms": arms,
            "complete_pairs": len(pairs), "incomplete_pairs": 4-len(pairs),
            "gains": sum(p["grammar"] and not p["baseline"] for p in pairs),
            "losses": sum(p["baseline"] and not p["grammar"] for p in pairs)}


def run_dry(cases, transport):
    """Only the concrete in-memory double may be passed; no production call."""
    if type(transport) is not FakeChatTransport or transport.calls:
        raise TypeError("fresh_fake_transport_required")
    rows = []
    for case, arm, body in paired_schedule(cases):
        data = json.loads(body)
        identity = {"id": case["id"], "arm": arm, "request_sha256": sha(body),
                    "prompt_sha256": sha(canonical(data["messages"]))}
        try:
            row = classify(case, transport.exchange("POST", PATH, body))
        except (ValueError, TypeError, UnicodeError):
            rows.append({**identity, "status": "infra_failure", "measured": False})
            break
        rows.append({**identity, **row})
        if not row["measured"]:
            break
    return {"mode": "preparation_only", "fake_backend": True,
            "generation_authorized": False, "rows": rows,
            "summary": summarize(rows)}
