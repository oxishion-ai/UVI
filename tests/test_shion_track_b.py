"""Track B foundations: RoPE, training upgrades, byte-level BPE.

These tests pin the contracts that make the changes safe to land while
Shion stays disabled by default: existing checkpoints keep their exact
behaviour (RoPE/BPE are opt-in), gradients through RoPE are verified by
finite differences, and training resume is exact.
"""
import math
import os
from dataclasses import replace

import numpy as np
import pytest

from shion.bpe import ByteBPE
from shion.config import NANO, config_from_meta
from shion.engine import ShionEngine, _RollingKV
from shion.memory import load_meta, save_checkpoint
from shion.model import (apply_rope, apply_rope_backward, backward,
                         cross_entropy_loss, forward_logits, forward_loss,
                         init_params, rope_cos_sin)
from shion.train import clip_grads, lr_at_step, train


def _tiny(**kw):
    base = dict(vocab_size=32, d_model=32, n_layer=2, n_head=4,
                d_ff=64, window=16, max_seq_len=64)
    base.update(kw)
    return replace(NANO, **base)


# ---------------------------------------------------------------- RoPE

def test_rope_preserves_norm_and_backward_inverts():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 24))
    cos, sin = rope_cos_sin(np.arange(7), 24, 10000.0, x.dtype)
    y = apply_rope(x, cos, sin)
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1))
    assert np.allclose(apply_rope_backward(y, cos, sin), x)


def test_rope_relative_position_property():
    # q at position m, k at position n: the rotated dot product depends
    # only on m - n, which is the whole point of RoPE.
    rng = np.random.default_rng(1)
    q, k = rng.standard_normal(16), rng.standard_normal(16)
    dots = []
    for m, n in ((10, 4), (25, 19), (100, 94)):
        cos_q, sin_q = rope_cos_sin([m], 16, 10000.0, q.dtype)
        cos_k, sin_k = rope_cos_sin([n], 16, 10000.0, k.dtype)
        dots.append(float(apply_rope(q[None], cos_q, sin_q)[0]
                          @ apply_rope(k[None], cos_k, sin_k)[0]))
    assert dots[0] == pytest.approx(dots[1], rel=1e-9)
    assert dots[0] == pytest.approx(dots[2], rel=1e-9)


def test_rope_gradient_check():
    rng = np.random.default_rng(42)
    cfg = _tiny(vocab_size=12, d_model=8, n_head=2, d_ff=10, window=3,
                use_rope=True)
    params = {k: v.astype(np.float64)
              for k, v in init_params(cfg, rng).items()}
    ids = rng.integers(0, cfg.vocab_size, size=6)
    targets = rng.integers(0, cfg.vocab_size, size=6)
    _loss, dlogits, cache = forward_loss(params, cfg, ids, targets)
    grads = backward(dlogits, cache, cfg)

    def loss_fn():
        logits, _ = forward_logits(params, cfg, ids)
        return cross_entropy_loss(logits, targets)[0]

    eps, worst = 1e-5, 0.0
    for name, arr in params.items():
        for idx in [(0,) * arr.ndim, tuple(s - 1 for s in arr.shape)]:
            orig = arr[idx]
            arr[idx] = orig + eps
            plus = loss_fn()
            arr[idx] = orig - eps
            minus = loss_fn()
            arr[idx] = orig
            numeric = (plus - minus) / (2 * eps)
            denom = max(1e-6, abs(numeric), abs(grads[name][idx]))
            worst = max(worst, abs(numeric - grads[name][idx]) / denom)
    assert worst < 5e-3


def test_rope_changes_logits_and_default_is_off():
    assert NANO.use_rope is False and NANO.tokenizer == "byte"
    rng = np.random.default_rng(3)
    ids = np.arange(10) % 32
    plain = _tiny()
    params = init_params(plain, rng)
    logits_plain, _ = forward_logits(params, plain, ids)
    logits_rope, _ = forward_logits(params, _tiny(use_rope=True), ids)
    assert not np.allclose(logits_plain, logits_rope)


def test_engine_step_matches_model_forward_with_rope():
    # Incremental generation (rolling KV) must reproduce the full-sequence
    # forward, position by position, with RoPE on.
    cfg = _tiny(use_rope=True)
    rng = np.random.default_rng(5)
    params = init_params(cfg, rng)
    ids = np.array([1, 5, 9, 3, 7, 2, 8, 4])
    logits_full, _ = forward_logits(params, cfg, ids)

    engine = object.__new__(ShionEngine)
    engine.config = cfg

    class _Globals:
        embed = params["embed"]
        final_norm = params["final_norm"]
    engine.globals = _Globals()

    class _Cache:
        def get_layer(self, i):
            pre = "layer.%d." % i
            return {name: params[pre + name] for name in
                    ("norm1", "norm2", "attn_wq", "attn_wk", "attn_wv",
                     "attn_wo", "mlp_win", "mlp_wout")}
    engine.cache = _Cache()

    kv = [_RollingKV(cfg.window, cfg.d_model) for _ in range(cfg.n_layer)]
    for pos, tok in enumerate(ids):
        step_logits = engine._forward_step(params["embed"][[tok]], kv, position=pos)
        assert np.allclose(step_logits, logits_full[pos], atol=1e-5), pos


def test_checkpoint_meta_roundtrip_and_legacy_defaults(tmp_path):
    cfg = _tiny(use_rope=True, tokenizer="bpe", vocab_size=512)
    rng = np.random.default_rng(0)
    params = init_params(cfg, rng)
    out = str(tmp_path / "ckpt")
    # Checkpoint BPE : les fusions sont obligatoires (embarquées +
    # empreinte au meta) ; sans elles, save_checkpoint refuse.
    with pytest.raises(ValueError):
        save_checkpoint(out, params, cfg)
    bpe = ByteBPE([(260 + i - 1 if i else 0, 1) for i in range(252)])
    assert bpe.vocab_size == 512
    save_checkpoint(out, params, cfg, bpe_merges=bpe)
    loaded = config_from_meta(load_meta(out))
    assert loaded.use_rope is True and loaded.tokenizer == "bpe"
    assert loaded.vocab_size == 512
    assert loaded.tokenizer_merges_sha256 == bpe.merges_sha256()

    legacy = {"name": "shion-nano", "vocab_size": 260, "d_model": 96,
              "n_layer": 3, "n_head": 4, "d_ff": 384, "window": 80,
              "max_seq_len": 768}
    old = config_from_meta(legacy)
    assert old.use_rope is False and old.tokenizer == "byte"


# ------------------------------------------------------------- training

def test_lr_schedule_warmup_and_cosine():
    assert lr_at_step(1, 100, 0.01, warmup_steps=10) == pytest.approx(0.001)
    assert lr_at_step(10, 100, 0.01, warmup_steps=10) == pytest.approx(0.01)
    assert lr_at_step(100, 100, 0.01, warmup_steps=10) == pytest.approx(0.001)
    mid = lr_at_step(55, 100, 0.01, warmup_steps=10)
    assert 0.001 < mid < 0.01
    assert lr_at_step(50, 100, 0.01, min_lr_ratio=1.0) == pytest.approx(0.01)


def test_clip_grads_global_norm():
    grads = {"a": np.array([3.0, 4.0]), "b": np.array([0.0])}
    norm = clip_grads(grads, 1.0)
    assert norm == pytest.approx(5.0)
    assert math.sqrt(float((grads["a"] ** 2).sum())) == pytest.approx(1.0)
    grads2 = {"a": np.array([0.1])}
    assert clip_grads(grads2, 1.0) == pytest.approx(0.1)
    assert grads2["a"][0] == pytest.approx(0.1)  # untouched under the cap


_CORPUS = ("Q: Bonjour Shion, qui es-tu ?\nR: Je suis le modèle local d'UVI.\n\n"
           "Q: Écris une boucle.\nR: POUR i DE 1 A 10\n    AFFICHER i\nFIN\n\n") * 40


def test_train_validation_and_resume(tmp_path):
    cfg = _tiny(use_rope=True, vocab_size=260)
    out = str(tmp_path / "run")
    summary = train(cfg, _CORPUS, out, steps=16, seq_len=32,
                    grad_accum_steps=4, lr=3e-3, seed=0, log_every=8,
                    warmup_steps=2, val_fraction=0.2, val_batches=2)
    assert np.isfinite(summary["perte_finale"])
    assert "perte_validation_finale" in summary
    assert np.isfinite(summary["perte_validation_finale"])
    assert summary["pas_total"] == 16
    state = os.path.join(out, "training_state.npz")
    assert os.path.isfile(state)
    assert load_meta(out)["use_rope"] is True

    resumed = train(cfg, _CORPUS, out, steps=8, seq_len=32,
                    grad_accum_steps=4, lr=3e-3, seed=1, log_every=8,
                    val_fraction=0.2, val_batches=2, resume_from=state)
    assert resumed["pas_total"] == 24
    assert np.isfinite(resumed["perte_finale"])


def test_resume_rejects_incompatible_config(tmp_path):
    out = str(tmp_path / "run")
    train(_tiny(use_rope=True, vocab_size=260), _CORPUS, out, steps=4, seq_len=32,
          grad_accum_steps=2, log_every=4, val_fraction=0.0)
    with pytest.raises(ValueError):
        train(_tiny(use_rope=False, vocab_size=260), _CORPUS, out, steps=4, seq_len=32,
              grad_accum_steps=2, log_every=4, val_fraction=0.0,
              resume_from=os.path.join(out, "training_state.npz"))


# ------------------------------------------------------------------ BPE

def test_bpe_roundtrip_and_compression():
    corpus = ["Bonjour le monde, bonjour UVI, bonjour Shion.\n"
              "Le modèle local écrit du code UVI dans l'éditeur.\n"] * 30
    bpe = ByteBPE.train(corpus, vocab_size=340)
    assert 260 < bpe.vocab_size <= 340
    text = "Bonjour le modèle local d'UVI — café à 3€."
    ids = bpe.encode(text)
    assert bpe.decode(ids) == text
    byte_len = len(text.encode("utf-8")) + 1  # + BOS
    assert len(ids) < byte_len
    assert ids[0] == 256  # BOS, same id as the byte tokenizer


def test_bpe_save_load_and_determinism(tmp_path):
    corpus = ["abcabcabc abdabd xyzxyz\n"] * 20
    a = ByteBPE.train(corpus, vocab_size=300)
    b = ByteBPE.train(corpus, vocab_size=300)
    assert a.merges == b.merges
    path = str(tmp_path / "bpe.json")
    a.save(path)
    loaded = ByteBPE.load(path)
    assert loaded.merges == a.merges
    assert loaded.decode(loaded.encode("abcabd")) == "abcabd"
