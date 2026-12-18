"""Track B lot vitesse : entraînement batché (B, T) exact.

Le chemin batché doit calculer EXACTEMENT la moyenne des pertes et
gradients par séquence (perte normalisée par B*T, masque de fenêtre et
positions RoPE partagés par le lot) : c'est ce qui le rend interchangeable
avec l'accumulation manuelle historique. Vérifié en float64 à tolérance
serrée, RoPE activé et non, fenêtre plus courte que la séquence (le
masquage glissant est exercé), jetons dupliqués dans le lot (le
scatter-add de l'embedding lié est exercé), plus un contrôle par
différences finies du gradient batché et la régression batch_size=1
(chemin historique inchangé, tirages compris).
"""
from dataclasses import replace

import numpy as np
import pytest

from shion.config import NANO
from shion.model import backward, forward_loss, forward_logits, \
    cross_entropy_loss, init_params
from shion.train import OffloadedAdam, iter_batches, train

_TINY = dict(vocab_size=37, d_model=32, n_layer=2, n_head=4, d_ff=64,
             window=5)  # window < T : fenêtre glissante réellement active


def _setup(use_rope, batch=3, seq=11, seed=1):
    cfg = replace(NANO, use_rope=use_rope, **_TINY)
    rng = np.random.default_rng(seed)
    params = {k: v.astype(np.float64)
              for k, v in init_params(cfg, rng).items()}
    ids = rng.integers(0, cfg.vocab_size, size=(batch, seq))
    targets = rng.integers(0, cfg.vocab_size, size=(batch, seq))
    return cfg, params, ids, targets


def _unbatched_mean(cfg, params, ids, targets):
    losses, total = [], None
    for b in range(ids.shape[0]):
        loss, dlogits, cache = forward_loss(params, cfg, ids[b], targets[b])
        grads = backward(dlogits, cache, cfg)
        losses.append(float(loss))
        total = grads if total is None else {
            k: total[k] + grads[k] for k in grads}
    return float(np.mean(losses)), {k: v / ids.shape[0]
                                     for k, v in total.items()}


@pytest.mark.parametrize("use_rope", [True, False])
def test_batched_equals_mean_of_unbatched(use_rope):
    cfg, params, ids, targets = _setup(use_rope)
    loss, dlogits, cache = forward_loss(params, cfg, ids, targets)
    grads = backward(dlogits, cache, cfg)
    mean_loss, mean_grads = _unbatched_mean(cfg, params, ids, targets)
    assert abs(float(loss) - mean_loss) < 1e-12
    for name in grads:
        assert grads[name].shape == params[name].shape
        diff = float(np.abs(grads[name] - mean_grads[name]).max())
        assert diff < 1e-10, (name, diff)


@pytest.mark.parametrize("use_rope", [True, False])
def test_batch_one_equals_unbatched(use_rope):
    cfg, params, ids, targets = _setup(use_rope, batch=1)
    loss, dlogits, cache = forward_loss(params, cfg, ids, targets)
    grads = backward(dlogits, cache, cfg)
    mean_loss, mean_grads = _unbatched_mean(cfg, params, ids, targets)
    assert abs(float(loss) - mean_loss) < 1e-12
    for name in grads:
        assert float(np.abs(grads[name] - mean_grads[name]).max()) < 1e-10


def test_batched_gradient_finite_differences():
    cfg, params, ids, targets = _setup(use_rope=True, batch=2, seq=7)

    def loss_fn():
        logits, _ = forward_logits(params, cfg, ids)
        return float(cross_entropy_loss(logits, targets)[0])

    _loss, dlogits, cache = forward_loss(params, cfg, ids, targets)
    grads = backward(dlogits, cache, cfg)
    eps = 1e-6
    coords = [("embed", (3, 5)), ("embed", (ids[0, 0], 0)),
              ("layer.0.attn_wq", (2, 7)), ("layer.1.mlp_win", (4, 40)),
              ("layer.0.norm1", (9,)), ("final_norm", (1,))]
    for name, idx in coords:
        orig = params[name][idx]
        params[name][idx] = orig + eps
        plus = loss_fn()
        params[name][idx] = orig - eps
        minus = loss_fn()
        params[name][idx] = orig
        numeric = (plus - minus) / (2 * eps)
        assert abs(numeric - grads[name][idx]) < 1e-6, (name, idx)


def test_batched_float32_stays_float32():
    # Régression : un scalaire np.float64 (scale d'attention) promouvait
    # scores/P/O puis tout le réseau en float64 sous NumPy 2 (NEP 50),
    # lot mesuré 2x plus lent. Le chemin batché doit rester au dtype
    # des paramètres, comme le chemin historique.
    cfg = replace(NANO, use_rope=True, **_TINY)
    rng = np.random.default_rng(0)
    params = init_params(cfg, rng)
    assert all(v.dtype == np.float32 for v in params.values())
    ids = rng.integers(0, cfg.vocab_size, size=(3, 11))
    targets = rng.integers(0, cfg.vocab_size, size=(3, 11))
    _loss, dlogits, cache = forward_loss(params, cfg, ids, targets)
    grads = backward(dlogits, cache, cfg)
    assert dlogits.dtype == np.float32
    assert all(g.dtype == np.float32 for g in grads.values())


def test_forward_logits_rejects_bad_rank():
    cfg, params, ids, _targets = _setup(use_rope=True)
    with pytest.raises(ValueError):
        forward_logits(params, cfg, ids[:, :, None])


def test_iter_batches_shapes_and_shift():
    corpus = np.arange(500, dtype=np.int64)
    rng = np.random.default_rng(0)
    batches = list(iter_batches(corpus, seq_len=16, steps=4, rng=rng,
                                batch_size=5))
    assert len(batches) == 4
    for ids, targets in batches:
        assert ids.shape == targets.shape == (5, 16)
        # Corpus = arange : cibles décalées d'un cran, lignes contiguës.
        assert np.array_equal(targets, ids + 1)
        assert np.array_equal(ids[:, 1:], ids[:, :-1] + 1)


def test_adam_inplace_bit_identical_to_canonical(tmp_path):
    # Le pas Adam en place (lot vitesse) doit donner bit à bit le même
    # résultat que la formule canonique avec temporaires.
    rng = np.random.default_rng(3)
    shapes = {"a": (17, 9), "b": (5,)}
    params = {k: rng.standard_normal(s).astype(np.float32)
              for k, s in shapes.items()}
    ref = {k: v.copy() for k, v in params.items()}
    m = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    v = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    opt = OffloadedAdam(shapes, str(tmp_path / "adam"), lr=1e-3)
    for t in range(1, 4):
        grads = {k: rng.standard_normal(s).astype(np.float32)
                 for k, s in shapes.items()}
        opt.step(params, grads)
        bias1, bias2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        for name, g in grads.items():
            m[name][:] = 0.9 * m[name] + (1.0 - 0.9) * g
            v[name][:] = 0.999 * v[name] + (1.0 - 0.999) * (g * g)
            m_hat = m[name] / bias1
            v_hat = v[name] / bias2
            ref[name] -= 1e-3 * m_hat / (np.sqrt(v_hat) + 1e-8)
        for name in shapes:
            assert np.array_equal(params[name], ref[name]), (t, name)
            assert np.array_equal(np.asarray(opt.m[name]), m[name])
            assert np.array_equal(np.asarray(opt.v[name]), v[name])


_TEXT = ("Q: compte\nR: compteur = 0\n% 10 ->\n"
         "    compteur = compteur + 1\n! compteur\n\n") * 40


def _train_tiny(tmp_path, name, **kwargs):
    cfg = replace(NANO, name="shion-nano-batch-test", d_model=48,
                  n_layer=2, n_head=4, d_ff=96, window=64, use_rope=True)
    return train(cfg, _TEXT, str(tmp_path / name), steps=6, seq_len=32,
                 grad_accum_steps=2, lr=3e-3, log_every=3,
                 val_fraction=0.1, val_batches=4, **kwargs)


def test_train_batch_one_is_historical_path(tmp_path):
    # batch_size=1 explicite == défaut, au bit près (mêmes tirages).
    default = _train_tiny(tmp_path, "default")
    explicit = _train_tiny(tmp_path, "explicit", batch_size=1)
    assert default["perte_initiale"] == explicit["perte_initiale"]
    assert default["perte_finale"] == explicit["perte_finale"]
    assert default["perte_validation_finale"] == \
        explicit["perte_validation_finale"]
    assert explicit["batch_size"] == 1.0
    assert explicit["jetons_vus"] == 6 * 1 * 32


def test_train_batched_and_resume_other_batch_refused(tmp_path):
    summary = _train_tiny(tmp_path, "batched", batch_size=4)
    assert summary["batch_size"] == 4.0
    assert summary["jetons_vus"] == 6 * 4 * 32
    assert np.isfinite(summary["perte_finale"])
    # batch_size fait partie de l'identité du run (revue Ylan PR #7) :
    # en changer n'est ni une reprise exacte ni une prolongation du
    # même protocole, c'est un nouveau run — refusé dans les deux modes.
    state = str(tmp_path / "batched" / "training_state.npz")
    for mode in ("exact", "extend"):
        with pytest.raises(ValueError, match="batch_size"):
            _train_tiny(tmp_path, "batched", batch_size=2,
                        resume_from=state, resume_mode=mode)
    with pytest.raises(ValueError):
        _train_tiny(tmp_path, "bad", batch_size=0)


def test_legacy_state_without_batch_size_resumes_batch_one(tmp_path):
    # Rejeu Ylan PR #7 : un checkpoint réellement produit par PR #6
    # n'a pas de champ batch_size (il n'existait pas, seul batch 1
    # était possible). Il doit reprendre en batch 1 (exact et extend),
    # et rester refusé en batch > 1.
    import json

    _train_tiny(tmp_path, "legacy")
    state = tmp_path / "legacy" / "training_state.npz"
    with np.load(state) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(str(arrays["meta_json"][0]))
    assert meta["run"].pop("batch_size") == 1
    arrays["meta_json"] = np.array([json.dumps(meta)])
    legacy = str(tmp_path / "legacy_state.npz")
    np.savez(legacy, **arrays)
    # Prolongation batch 1 : licite, pas total avance.
    resumed = _train_tiny(tmp_path, "legacy", batch_size=1,
                          resume_from=legacy, resume_mode="extend")
    assert resumed["pas_total"] == 12.0
    # Batch > 1 : refusé dans les deux modes.
    for mode in ("exact", "extend"):
        with pytest.raises(ValueError, match="batch_size"):
            _train_tiny(tmp_path, "legacy", batch_size=2,
                        resume_from=legacy, resume_mode=mode)
    # Reprise exacte legacy : interruption à 3/6 (état capturé au
    # checkpoint), champ retiré, continuation batch 1 bit à bit
    # égale au run ininterrompu.
    import shion.train as train_mod

    cfg = replace(NANO, name="shion-nano-batch-test", d_model=48,
                  n_layer=2, n_head=4, d_ff=96, window=64, use_rope=True)
    kw = dict(seq_len=32, grad_accum_steps=2, lr=3e-3, log_every=6,
              val_fraction=0.1, val_batches=4)
    train(cfg, _TEXT, str(tmp_path / "full"), steps=6, **kw)
    original_save = train_mod._save_training_state

    def capture(path, *args, **kwargs):
        original_save(path, *args, **kwargs)
        if args[2] == 3:
            with np.load(path) as data:
                arrays = {k: data[k] for k in data.files}
            meta = json.loads(str(arrays["meta_json"][0]))
            meta["run"].pop("batch_size")
            arrays["meta_json"] = np.array([json.dumps(meta)])
            np.savez(str(tmp_path / "legacy_cut.npz"), **arrays)

    train_mod._save_training_state = capture
    try:
        train(cfg, _TEXT, str(tmp_path / "cut"), steps=6,
              save_every=3, **kw)
    finally:
        train_mod._save_training_state = original_save
    train(cfg, _TEXT, str(tmp_path / "cut"), steps=3,
          resume_from=str(tmp_path / "legacy_cut.npz"),
          resume_mode="exact", **kw)
    with np.load(tmp_path / "full" / "training_state.npz") as a, \
            np.load(tmp_path / "cut" / "training_state.npz") as b:
        for name in a.files:
            if name.startswith(("param::", "m::", "v::")):
                assert np.array_equal(a[name], b[name]), name


@pytest.mark.parametrize("interrupt", [6, 7])
def test_bpe_batch4_exact_resume_matches_uninterrupted(
        tmp_path, monkeypatch, interrupt):
    # Revue Ylan PR #7 (protocole de son rejeu) : BPE + batch 4,
    # 13 micro-pas, accumulation 3, warmup + cosinus, interruptions
    # après 6 (bord d'accumulation) et 7 (milieu d'accumulation).
    # Reprise exacte = mêmes lots, mêmes LR, poids ET moments Adam
    # bit à bit égaux au run ininterrompu, compteur opt.t inclus.
    import json
    import os
    import shutil

    import shion.train as train_mod
    from shion.bpe import ByteBPE

    texts = [
        "Q: Écris un programme UVI qui affiche les nombres pairs.\n"
        "R: ```uvi\n@UVI\n@SYNTAX INDENT\n% 5 ->\n    ! \"pair\"\n```\n\n",
        "Q: Compte les nombres de 1 à 10 dans compteur.\n"
        "R: compteur = 0\n% 10 ->\n    compteur = compteur + 1\n"
        "! compteur\n\n",
    ] * 30
    merges = str(tmp_path / "bpe_merges.json")
    ByteBPE.train(texts, vocab_size=340).save(merges)
    cfg = replace(NANO, name="shion-nano-batch-bpe-test", d_model=48,
                  n_layer=2, n_head=4, d_ff=96, window=64, use_rope=True)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("".join(json.dumps({
        "id": "uvi-train-v7-%04d" % i,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user",
             "content": "Écris un programme qui affiche %d." % i},
            {"role": "assistant",
             "content": "```uvi\n@UVI\n@SYNTAX INDENT\n! %d\n```" % i},
        ]}) + "\n" for i in range(40)), encoding="utf-8")
    kw = dict(seq_len=32, grad_accum_steps=3, batch_size=4, lr=3e-3,
              warmup_steps=2, min_lr_ratio=0.1, log_every=13,
              val_fraction=0.0, tokenizer_kind="bpe", merges_path=merges,
              dataset_jsonl=str(dataset), seed=11)

    lots, lrs = [], []
    original_forward = train_mod.forward_loss
    original_step = train_mod.OffloadedAdam.step

    def recording_forward(params, config, ids, targets):
        lots.append(np.array(ids, copy=True))
        return original_forward(params, config, ids, targets)

    def recording_step(self, params, grads):
        lrs.append(self.lr)
        return original_step(self, params, grads)

    monkeypatch.setattr(train_mod, "forward_loss", recording_forward)
    monkeypatch.setattr(train_mod.OffloadedAdam, "step", recording_step)

    out_a = str(tmp_path / "a")
    train(cfg, None, out_a, steps=13, **kw)
    lots_a, lrs_a = list(lots), list(lrs)
    lots.clear(); lrs.clear()

    out_b = str(tmp_path / "b")
    original_save = train_mod._save_training_state

    def interrupt_after_checkpoint(path, *args, **kwargs):
        original_save(path, *args, **kwargs)
        if args[2] == interrupt:
            shutil.copy(path, path + ".interrupt")

    monkeypatch.setattr(train_mod, "_save_training_state",
                        interrupt_after_checkpoint)
    train(cfg, None, out_b, steps=13, save_every=interrupt, **kw)
    monkeypatch.setattr(train_mod, "_save_training_state", original_save)
    train(cfg, None, out_b, steps=13 - interrupt,
          resume_from=os.path.join(out_b, "training_state.npz.interrupt"),
          **kw)

    # Mêmes lots tirés (formes batchées incluses) et mêmes LR appliqués :
    # segment interrompu (avant le checkpoint) + segment repris, contre
    # le run ininterrompu. Le run B complet sert à produire l'état
    # d'interruption, ses lots postérieurs au checkpoint sont ignorés.
    lots_b = lots[:interrupt] + lots[13:]
    lrs_b = lrs[:interrupt // 3] + lrs[5:]
    assert len(lots_b) == len(lots_a) == 13
    for got, expected in zip(lots_b, lots_a):
        assert got.shape == (4, 32)
        assert np.array_equal(got, expected)
    assert lrs_b == lrs_a
    assert len(lrs_a) == 5  # ceil(13/3) pas d'optimiseur, partiel inclus

    with np.load(os.path.join(out_a, "training_state.npz")) as a, \
            np.load(os.path.join(out_b, "training_state.npz")) as b:
        assert int(a["step"][0]) == int(b["step"][0]) == 13
        assert int(a["opt_t"][0]) == int(b["opt_t"][0]) == 5
        assert int(a["accum_count"][0]) == int(b["accum_count"][0]) == 0
        names = [k for k in a.files
                 if k.startswith(("param::", "m::", "v::"))]
        assert len(names) == 54  # 18 tenseurs x (poids, m, v)
        for name in names:
            assert np.array_equal(a[name], b[name]), name
