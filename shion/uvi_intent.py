"""Small, optional neural classifier for UVI documentation routing.

The score is an uncalibrated softmax output; not an authority for tool calls.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .backend import to_numpy, xp

DIM = 384
HIDDEN = 32
VERSION = 1
LABELS = ("bootstrap", "indent", "memory", "ports", "syntax", "unknown", "vm")
DEFAULT = Path(__file__).with_name("uvi_intent_weights.json")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in text if not unicodedata.combining(c))


def vector(text: str):
    """Bounded lexical features: signed hashed word and subword counts."""
    words = re.findall(r"[@_]?[a-z0-9]+(?:[._][a-z0-9]+)*", normalize(text[:2048]))
    x = [0.0] * DIM
    feats = ["w:" + w for w in set(words)]
    for w in set(words):
        w = "^" + w + "$"
        feats += ["c:" + w[i:i + 3] for i in range(len(w) - 2)]
    for f in feats:
        value = int.from_bytes(hashlib.blake2s(f.encode(), digest_size=4).digest(), "little")
        x[value % DIM] += 1 if value >> 31 else -1
    norm = sum(v * v for v in x) ** .5
    return xp.asarray([v / max(norm, 1) for v in x], dtype=xp.float32)


def forward(x, w1, b1, w2, b2):
    hidden = xp.tanh(x @ w1 + b1)
    logits = hidden @ w2 + b2
    exps = xp.exp(logits - logits.max(axis=-1, keepdims=True))
    return hidden, exps / exps.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Prediction:
    intent: str | None
    score: float


class IntentModel:
    def __init__(self, arrays, threshold):
        self._arrays = arrays
        self._threshold = threshold

    @classmethod
    def load(cls, path=DEFAULT) -> IntentModel:
        with Path(path).open("r", encoding="utf-8") as file:
            body = file.read(512_001)
        if len(body) > 512_000:
            raise ValueError("Intent checkpoint too large")
        d = json.loads(body)
        if not isinstance(d, dict) or d.get("version") != VERSION or d.get("labels") != list(LABELS):
            raise ValueError("Unsupported intent checkpoint")
        try:
            threshold = float(d.get("threshold"))
            arrays = tuple(xp.asarray(d[key], dtype=xp.float32)
                           for key in ("w1", "b1", "w2", "b2"))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Malformed intent checkpoint") from exc
        expected = ((DIM, HIDDEN), (HIDDEN,), (HIDDEN, len(LABELS)), (len(LABELS),))
        if not 0 < threshold <= 1 or any(a.shape != sh or not xp.isfinite(a).all()
                                          for a, sh in zip(arrays, expected)):
            raise ValueError("Malformed intent checkpoint")
        return cls(arrays, threshold)

    def predict(self, text: str) -> Prediction:
        if not isinstance(text, str):
            raise TypeError("Intent input must be text")
        x = vector(text)
        if not x.any():
            return Prediction(None, 0.0)
        probabilities = to_numpy(forward(x, *self._arrays)[1])
        i = int(probabilities.argmax())
        score = float(probabilities[i])
        return Prediction(None if score < self._threshold or LABELS[i] == "unknown"
                          else LABELS[i], score)
