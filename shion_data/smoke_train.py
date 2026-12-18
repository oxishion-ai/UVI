"""Smoke d'entraînement Nano RoPE+BPE sur le synthétique v7 (Track B).

Preuve de câblage, pas un entraînement de production : quelques dizaines
de micro-pas CPU sur un échantillon du jeu synthétique, config Nano
modifiée par ``dataclasses.replace`` (vocab BPE, ``use_rope=True``,
``tokenizer="bpe"``) sans toucher aux presets livrés. Shion reste
désactivé par défaut ; aucun checkpoint n'est écrit dans le dépôt.

Dépend de la PR #4 (``shion/bpe.py``, RoPE dans ``shion/model.py`` et
``shion/config.py``) : sur une branche sans ces fondations, le script
échoue avec un message explicite. Pour un essai local avant merge de la
PR #4, lancer depuis un checkout qui la contient, par exemple :
``PYTHONPATH=<checkout PR#4> python -m shion_data.smoke_train`` avec ce
dossier de données accessible via ``--data``.

Usage :
  python -m shion_data.smoke_train --steps 60 --seq-len 96
"""
from __future__ import annotations

import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_records(path, limit):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= limit:
                break
    return records


def _text(record):
    return "\n".join(m["content"] for m in record["messages"]
                     if m["role"] in ("user", "assistant"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.smoke_train")
    parser.add_argument("--data", default=os.path.join(
        HERE, "data", "train_v7.jsonl"))
    parser.add_argument("--merges", default=os.path.join(
        HERE, "data", "bpe_merges.json"))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--records", type=int, default=600,
                        help="enregistrements d'entraînement (échantillon)")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        import numpy as np
        from dataclasses import replace
        from shion.bpe import ByteBPE
        from shion.config import NANO
        from shion.model import backward, forward_loss, init_params
    except ImportError as exc:
        raise SystemExit(
            "ERREUR: fondations Track B absentes (%s). Ce smoke exige la "
            "PR #4 (shion/bpe.py + RoPE) dans le checkout courant." % exc)

    if not os.path.isfile(args.merges):
        raise SystemExit(
            "ERREUR: fusions BPE absentes (%s). Lancer d'abord "
            "python -m shion_data.tokenizer_hookup." % args.merges)
    bpe = ByteBPE.load(args.merges)
    records = _load_records(args.data, args.records + 60)
    train_records, val_records = records[:args.records], records[args.records:]
    train_ids = []
    for record in train_records:
        train_ids.extend(bpe.encode(_text(record), add_bos=True,
                                    add_eos=True))
    val_ids = []
    for record in val_records:
        val_ids.extend(bpe.encode(_text(record), add_bos=True,
                                  add_eos=True))
    train_ids = np.array(train_ids, dtype=np.int64)
    val_ids = np.array(val_ids, dtype=np.int64)

    config = replace(NANO, name="shion-nano-rope-bpe-smoke",
                     vocab_size=bpe.vocab_size, use_rope=True,
                     tokenizer="bpe")
    rng = np.random.default_rng(args.seed)
    params = init_params(config, rng)
    # Adam en mémoire (smoke uniquement ; train.py garde l'offload disque).
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    def batch(ids):
        start = int(rng.integers(0, len(ids) - args.seq_len - 1))
        window = ids[start:start + args.seq_len + 1]
        return window[:-1], window[1:]

    def val_loss():
        losses = []
        saved = rng.bit_generator.state
        for _ in range(4):
            ids, targets = batch(val_ids)
            loss, _d, _c = forward_loss(params, config, ids, targets)
            losses.append(float(loss))
        rng.bit_generator.state = saved
        return sum(losses) / len(losses)

    print("config: vocab=%d d_model=%d couches=%d RoPE=%s params=%d"
          % (config.vocab_size, config.d_model, config.n_layer,
             config.use_rope, config.param_count()))
    print("jetons train=%d val=%d seq_len=%d pas=%d"
          % (len(train_ids), len(val_ids), args.seq_len, args.steps))
    initial_val = val_loss()
    losses = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids, targets = batch(train_ids)
        loss, dlogits, cache = forward_loss(params, config, ids, targets)
        grads = backward(dlogits, cache, config)
        norm = float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                                 for g in grads.values())))
        if norm > 1.0:
            grads = {k: g / norm for k, g in grads.items()}
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            m_hat = m[k] / (1 - 0.9 ** step)
            v_hat = v[k] / (1 - 0.999 ** step)
            params[k] = params[k] - args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        losses.append(float(loss))
        if step % 10 == 0 or step == args.steps:
            print("pas %d/%d perte=%.4f (moy.10=%.4f) %.1fs"
                  % (step, args.steps, losses[-1],
                     sum(losses[-10:]) / len(losses[-10:]),
                     time.time() - t0))
    final_val = val_loss()
    print("SMOKE OK perte train %.4f -> %.4f | val %.4f -> %.4f | %.1fs"
          % (losses[0], sum(losses[-10:]) / len(losses[-10:]),
             initial_val, final_val, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
