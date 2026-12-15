"""Deterministic on CPU: python -m shion.train_uvi_intent --report report.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .backend import to_numpy, xp
from .uvi_intent import DEFAULT, DIM, HIDDEN, LABELS, VERSION, IntentModel, forward, normalize, vector

CORPUS = Path(__file__).with_name("uvi_intent_corpus.json")


def train(seed=7):
    data = json.loads(CORPUS.read_text(encoding="utf-8"))
    seen = set()
    for parts in data.values():
        for examples in parts:
            for e in examples:
                key = normalize(e)
                if key in seen:
                    raise ValueError(f"Duplicate corpus entry: {e!r}")
                seen.add(key)
    split = [[(e, label) for label in LABELS for e in data[label][i]]
             for i in range(3)]
    x = xp.stack([vector(e) for e, _ in split[0]])
    targets = xp.asarray([LABELS.index(y) for _, y in split[0]])
    onehot = xp.eye(len(LABELS), dtype=xp.float32)[targets]
    rng = xp.random.RandomState(seed)
    w1 = xp.asarray(rng.normal(0, .08, size=(DIM, HIDDEN)), dtype=xp.float32)
    b1 = xp.zeros(HIDDEN, dtype=xp.float32)
    w2 = xp.asarray(rng.normal(0, .08, size=(HIDDEN, len(LABELS))), dtype=xp.float32)
    b2 = xp.zeros(len(LABELS), dtype=xp.float32)
    for _ in range(640):
        h, p = forward(x, w1, b1, w2, b2)
        dz = (p - onehot) / len(x)
        dh = (dz @ w2.T) * (1 - h * h)
        w1 -= .22 * (x.T @ dh + .0007 * w1)
        w2 -= .22 * (h.T @ dz + .0007 * w2)
        b1 -= .22 * dh.sum(0)
        b2 -= .22 * dz.sum(0)
    arrays = w1, b1, w2, b2

    def assess(items, threshold):
        model = IntentModel(arrays, threshold)
        rows = []
        for example, expected in items:
            p = model.predict(example)
            rows.append({"text": example, "expected": expected,
                         "predicted": p.intent or "unknown", "score": round(p.score, 4)})
        return {
            "samples": len(rows),
            "correct": sum(r["expected"] == r["predicted"] for r in rows),
            "ood_accepted": sum(r["expected"] == "unknown" and r["predicted"] != "unknown" for r in rows),
            "known_abstentions": sum(r["expected"] != "unknown" and r["predicted"] == "unknown" for r in rows),
            "cases": rows,
        }

    # Never choose the abstention threshold using the evaluation split.
    def objective(t):
        result = assess(split[1], t)
        return (result["correct"] - result["ood_accepted"], -result["ood_accepted"], t)

    threshold = max((.30, .35, .40, .45, .50, .55, .60, .65), key=objective)
    weights = dict(zip(("w1", "b1", "w2", "b2"), (to_numpy(a).round(7).tolist() for a in arrays)))
    checkpoint = {"version": VERSION, "threshold": threshold, "labels": list(LABELS), **weights}
    report = {"seed": seed, "train_samples": len(split[0]), "threshold": threshold,
              "dataset_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
              "calibration": assess(split[1], threshold), "held_out": assess(split[2], threshold)}
    return checkpoint, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    weights, report = train()
    args.out.write_text(json.dumps(weights, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report["held_out"].items() if k != "cases"}))


if __name__ == "__main__":
    main()
