"""Track B : perte completion-only (masque prompt/padding).

Sémantique verrouillée ici (voir model.cross_entropy_loss) : moyenne par
séquence des jetons supervisés, puis moyenne sur le lot -- le gradient
batché égale la moyenne des gradients par enregistrement, comme le
chemin historique, et NON la moyenne globale par jeton supervisé.
Côté données (train.encode_completion_example) : préfixe prompt jeton
pour jeton identique à l'inférence (BOS + "Q: ...\\nR:", sans espace
final), complétion " réponse\\n\\n" + EOS encodée séparément (frontière
BPE sûre), enregistrements trop longs écartés et comptés, jamais
tronqués.
"""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from shion import tokenizer
from shion.bpe import ByteBPE
from shion.config import NANO
from shion.model import backward, cross_entropy_loss, forward_loss, \
    forward_logits, init_params
from shion.train import build_completion_examples, \
    completion_prompt_text, completion_suffix_text, \
    encode_completion_example, format_record_text, \
    iter_completion_batches, train, _evaluate_completion_loss


def _record(user="Compte jusqu'à 3.", assistant="! 1\n! 2\n! 3", rid="r0"):
    return {"id": rid, "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant}]}


def _byte_raw(text):
    return tokenizer.encode(text, add_bos=False, add_eos=False)


# --- cross_entropy_loss masquée -------------------------------------------

def test_masked_ce_hand_computed():
    logits = np.array([[2.0, 0.0, -1.0],
                       [0.0, 1.0, 0.0],
                       [5.0, 5.0, 5.0]])          # ligne masquée
    targets = np.array([0, 2, 1])
    mask = np.array([1.0, 1.0, 0.0])
    loss, dlogits = cross_entropy_loss(logits.copy(), targets, mask)

    def nll(row, target):
        m = max(row)
        return m + math.log(sum(math.exp(x - m) for x in row)) - row[target]

    expected = (nll(logits[0], 0) + nll(logits[1], 2)) / 2.0
    assert abs(float(loss) - expected) < 1e-12
    # dlogits = (softmax - onehot) / nb supervisés, zéro exact si masqué.
    for t in (0, 1):
        p = np.exp(logits[t] - logits[t].max())
        p /= p.sum()
        p[targets[t]] -= 1.0
        assert np.allclose(dlogits[t], p / 2.0, atol=1e-12)
    assert np.array_equal(dlogits[2], np.zeros(3))


def test_masked_positions_do_not_affect_loss_or_dlogits():
    # Test direct dlogits : changer cibles ET logits aux positions
    # masquées ne change ni la perte ni les gradients des positions
    # supervisées, et dlogits y reste exactement zéro. (Dans le modèle
    # complet, les jetons de prompt influencent toujours la complétion
    # via l'attention -- c'est le contexte, voulu ; ce qui est coupé,
    # c'est le gradient DIRECT de prédiction du prompt.)
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((2, 6, 9))
    targets = rng.integers(0, 9, size=(2, 6))
    mask = np.array([[0, 0, 1, 1, 1, 0],
                     [0, 1, 1, 0, 0, 0]], dtype=np.float64)
    loss, dlogits = cross_entropy_loss(logits.copy(), targets, mask)

    logits2 = logits.copy()
    targets2 = targets.copy()
    logits2[mask == 0] += 10.0
    targets2[mask == 0] = (targets2[mask == 0] + 1) % 9
    loss2, dlogits2 = cross_entropy_loss(logits2, targets2, mask)
    assert float(loss) == float(loss2)
    assert np.array_equal(dlogits, dlogits2)
    assert np.array_equal(dlogits[mask == 0],
                          np.zeros((int((mask == 0).sum()), 9)))


def test_all_ones_mask_equals_legacy_and_none_is_legacy():
    rng = np.random.default_rng(1)
    for shape in [(7, 11), (3, 7, 11)]:
        logits = rng.standard_normal(shape)
        targets = rng.integers(0, 11, size=shape[:-1])
        loss, dlogits = cross_entropy_loss(logits.copy(), targets)
        loss1, dlogits1 = cross_entropy_loss(
            logits.copy(), targets, np.ones(shape[:-1]))
        assert abs(float(loss) - float(loss1)) < 1e-12
        assert np.abs(dlogits - dlogits1).max() < 1e-12


def test_mask_shape_mismatch_and_all_zero():
    logits = np.zeros((2, 4, 5))
    targets = np.zeros((2, 4), dtype=np.int64)
    with pytest.raises(ValueError):
        cross_entropy_loss(logits.copy(), targets, np.ones((2, 3)))
    loss, dlogits = cross_entropy_loss(logits.copy(), targets,
                                       np.zeros((2, 4)))
    assert float(loss) == 0.0
    assert np.array_equal(dlogits, np.zeros_like(logits))
    # Une séquence sans jeton supervisé compte dans B (contribue 0) :
    # perte = moitié de celle de la séquence supervisée seule.
    mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.float64)
    loss_b, _ = cross_entropy_loss(logits.copy(), targets, mask)
    loss_1, _ = cross_entropy_loss(logits[0].copy(), targets[0],
                                   np.ones(4))
    assert abs(float(loss_b) - float(loss_1) / 2.0) < 1e-12


def test_batched_masked_equals_mean_of_sequences_not_global_token_mean():
    # Longueurs supervisées différentes par séquence : la sémantique
    # choisie est la moyenne PAR SÉQUENCE (équivalence lot/accumulation),
    # pas la moyenne globale par jeton supervisé.
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((3, 8, 13))
    targets = rng.integers(0, 13, size=(3, 8))
    mask = np.zeros((3, 8))
    mask[0, 6:] = 1.0    # 2 jetons supervisés
    mask[1, 2:] = 1.0    # 6
    mask[2, 4:] = 1.0    # 4
    loss, dlogits = cross_entropy_loss(logits.copy(), targets, mask)
    per_seq = [cross_entropy_loss(logits[b].copy(), targets[b], mask[b])
               for b in range(3)]
    assert abs(float(loss)
               - float(np.mean([float(l) for l, _ in per_seq]))) < 1e-12
    for b in range(3):
        assert np.allclose(dlogits[b], per_seq[b][1] / 3.0, atol=1e-12)
    # La moyenne globale par jeton donnerait un autre nombre ici.
    weights = mask / mask.sum()
    nll = np.array([[cross_entropy_loss(
        logits[b, t:t + 1].copy(), targets[b, t:t + 1],
        np.ones(1))[0] for t in range(8)] for b in range(3)])
    global_mean = float((weights * nll).sum())
    assert abs(float(loss) - global_mean) > 1e-3


def _tiny_model(seed=3):
    cfg = replace(NANO, vocab_size=37, d_model=32, n_layer=2, n_head=4,
                  d_ff=64, window=5, use_rope=True)
    rng = np.random.default_rng(seed)
    params = {k: v.astype(np.float64)
              for k, v in init_params(cfg, rng).items()}
    return cfg, params, rng


def test_masked_model_gradient_finite_differences_and_batch_mean():
    cfg, params, rng = _tiny_model()
    ids = rng.integers(0, cfg.vocab_size, size=(2, 9))
    targets = rng.integers(0, cfg.vocab_size, size=(2, 9))
    mask = np.zeros((2, 9))
    mask[0, 5:] = 1.0
    mask[1, 3:7] = 1.0

    loss, dlogits, cache = forward_loss(params, cfg, ids, targets,
                                        loss_mask=mask)
    grads = backward(dlogits, cache, cfg)

    # Lot = moyenne des séquences, gradients compris.
    seq_grads, seq_losses = [], []
    for b in range(2):
        l, dl, c = forward_loss(params, cfg, ids[b], targets[b],
                                loss_mask=mask[b])
        seq_losses.append(float(l))
        seq_grads.append(backward(dl, c, cfg))
    assert abs(float(loss) - float(np.mean(seq_losses))) < 1e-12
    for name in grads:
        mean_g = (seq_grads[0][name] + seq_grads[1][name]) / 2.0
        assert np.abs(grads[name] - mean_g).max() < 1e-10, name

    # Différences finies sur la perte masquée.
    def loss_fn():
        logits, _ = forward_logits(params, cfg, ids)
        return float(cross_entropy_loss(logits, targets, mask)[0])

    eps = 1e-6
    for name, idx in [("embed", (3, 5)), ("embed", (ids[0, 0], 0)),
                      ("layer.0.attn_wq", (2, 7)),
                      ("layer.1.mlp_win", (4, 40)),
                      ("final_norm", (1,))]:
        orig = params[name][idx]
        params[name][idx] = orig + eps
        plus = loss_fn()
        params[name][idx] = orig - eps
        minus = loss_fn()
        params[name][idx] = orig
        numeric = (plus - minus) / (2 * eps)
        assert abs(numeric - grads[name][idx]) < 1e-6, (name, idx)


def test_all_zero_mask_gives_zero_model_grads():
    cfg, params, rng = _tiny_model()
    ids = rng.integers(0, cfg.vocab_size, size=(2, 9))
    targets = rng.integers(0, cfg.vocab_size, size=(2, 9))
    loss, dlogits, cache = forward_loss(params, cfg, ids, targets,
                                        loss_mask=np.zeros((2, 9)))
    assert float(loss) == 0.0
    grads = backward(dlogits, cache, cfg)
    assert all(np.array_equal(g, np.zeros_like(g)) for g in grads.values())


# --- Encodage d'un enregistrement -----------------------------------------

def test_record_encoding_byte_mask_positions_and_padding():
    record = _record()
    seq_len = 96
    ids, targets, mask = encode_completion_example(record, _byte_raw,
                                                   seq_len)
    prompt_ids = [tokenizer.BOS] + _byte_raw(
        completion_prompt_text("Compte jusqu'à 3."))
    completion_ids = _byte_raw(
        completion_suffix_text("! 1\n! 2\n! 3")) + [tokenizer.EOS]
    full = prompt_ids + completion_ids

    assert ids.shape == targets.shape == mask.shape == (seq_len,)
    assert list(ids[:len(full) - 1]) == full[:-1]
    assert list(targets[:len(full) - 1]) == full[1:]
    # Masque : 0 sur le prompt (cibles = jetons du prompt), 1 sur toute
    # la complétion EOS inclus, 0 sur le padding.
    assert mask[:len(prompt_ids) - 1].sum() == 0
    assert mask[len(prompt_ids) - 1:len(full) - 1].sum() \
        == len(completion_ids)
    assert mask[len(full) - 1:].sum() == 0
    # Premier jeton supervisé prédit depuis le dernier jeton du prompt,
    # dernier supervisé = EOS (apprendre à s'arrêter).
    first = len(prompt_ids) - 1
    assert ids[first] == prompt_ids[-1]
    assert targets[first] == completion_ids[0] == ord(" ")
    assert targets[len(full) - 2] == tokenizer.EOS
    # Padding à droite, jamais supervisé.
    assert (ids[len(full) - 1:] == tokenizer.PAD).all()
    assert (targets[len(full) - 1:] == tokenizer.PAD).all()
    # Décodage : exactement le gabarit historique / d'inférence.
    assert tokenizer.decode(full) == format_record_text(record)
    assert tokenizer.decode(
        [int(t) for t in targets[mask == 1]]) == " ! 1\n! 2\n! 3\n\n"


def test_record_encoding_bpe_boundary_prefix_matches_inference():
    # Fusions qui traverseraient la frontière prompt/complétion si on
    # encodait en un bloc : "R:" puis "R: " (espace de tête inclus).
    bpe = ByteBPE([(ord("R"), ord(":")), (260, ord(" "))])
    raw = lambda text: bpe.encode(text, add_bos=False, add_eos=False)
    record = _record(user="Compte.", assistant="! 1")
    ids, targets, mask = encode_completion_example(record, raw, 64)
    full = [int(ids[0])] + [int(t) for t in targets
                            if t != tokenizer.PAD]

    # Préfixe = exactement ce que engine.chat encode (BOS + "Q:..\nR:").
    inference_prefix = [tokenizer.BOS] + raw("Q: Compte.\nR:")
    assert full[:len(inference_prefix)] == inference_prefix
    # L'encodage en un bloc aurait fusionné "R: " et donné un autre
    # préfixe : c'est précisément ce qu'on évite.
    joint = bpe.encode(format_record_text(record),
                       add_bos=True, add_eos=True)
    assert joint != full
    assert joint[:len(inference_prefix)] != inference_prefix
    # Équivalence de décodage malgré la tokenisation de frontière.
    assert bpe.decode(full) == format_record_text(record)
    assert targets[mask == 1][-1] == tokenizer.EOS


def test_record_encoding_bpe_trained_prefix_and_decode():
    texts = ["Q: Écris un programme qui affiche les nombres pairs.\n"
             "R: ```uvi\n@UVI\n@SYNTAX INDENT\n% 5 ->\n"
             "    ! \"pair\"\n```\n\n",
             "Q: Compte dans compteur.\n"
             "R: compteur = 0\n% 10 ->\n"
             "    compteur = compteur + 1\n! compteur\n\n"] * 30
    bpe = ByteBPE.train(texts, vocab_size=340)
    raw = lambda text: bpe.encode(text, add_bos=False, add_eos=False)
    for record in (_record(),
                   _record(user="Écris un programme qui affiche 3.",
                           assistant="```uvi\n@UVI\n@SYNTAX INDENT\n"
                                     "! 3\n```")):
        ids, targets, mask = encode_completion_example(record, raw, 128)
        full = [int(ids[0])] + [int(t) for t in targets
                                if t != tokenizer.PAD]
        user = record["messages"][1]["content"]
        inference_prefix = [tokenizer.BOS] + raw(
            completion_prompt_text(user))
        assert full[:len(inference_prefix)] == inference_prefix
        assert bpe.decode(full) == format_record_text(record)
        assert mask.sum() >= 2  # au moins un jeton de réponse + EOS
        assert targets[mask == 1][-1] == tokenizer.EOS


def test_too_long_records_skipped_never_truncated():
    short = _record(rid="short")
    long = _record(user="mot " * 60, assistant="! 1\n" * 60, rid="long")
    # seq_len exactement suffisant pour `short` : gardé ; un de moins : écarté.
    _ex, stats = build_completion_examples([short], _byte_raw, 10 ** 6)
    exact = stats["max_seq_len_needed"]
    assert encode_completion_example(short, _byte_raw, exact) is not None
    assert encode_completion_example(short, _byte_raw, exact - 1) is None

    examples, stats = build_completion_examples(
        [short, long], _byte_raw, exact)
    assert stats["records"] == 2
    assert stats["kept"] == 1 and stats["skipped_too_long"] == 1
    assert stats["max_seq_len_needed"] > exact
    ids, targets, mask = examples
    assert ids.shape == (1, exact)
    # L'exemple gardé est complet : EOS supervisé présent, pas de
    # complétion partielle silencieuse.
    assert targets[0][mask[0] == 1][-1] == tokenizer.EOS
    assert stats["completion_tokens"] == int(mask.sum())


def test_iter_completion_batches_shapes_and_determinism():
    records = [_record(user="Question %d ?" % i, assistant="! %d" % i,
                       rid="r%d" % i) for i in range(10)]
    examples, stats = build_completion_examples(records, _byte_raw, 64)
    assert stats["kept"] == 10

    batches = list(iter_completion_batches(
        examples, steps=4, rng=np.random.default_rng(0), batch_size=3))
    assert len(batches) == 4
    for ids, targets, mask in batches:
        assert ids.shape == targets.shape == mask.shape == (3, 64)
        assert (mask.sum(axis=1) >= 2).all()
    again = list(iter_completion_batches(
        examples, steps=4, rng=np.random.default_rng(0), batch_size=3))
    for a, b in zip(batches, again):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))

    single = list(iter_completion_batches(
        examples, steps=2, rng=np.random.default_rng(0), batch_size=1))
    assert single[0][0].shape == (64,)  # chemin 1D historique
    with pytest.raises(ValueError):
        list(iter_completion_batches(
            build_completion_examples([], _byte_raw, 64)[0],
            steps=1, rng=np.random.default_rng(0), batch_size=2))


def test_evaluate_completion_loss_deterministic_mean_per_record():
    cfg, params, _rng = _tiny_model()
    cfg = replace(cfg, vocab_size=tokenizer.VOCAB_SIZE)
    rng = np.random.default_rng(4)
    params = {k: v.astype(np.float64)
              for k, v in init_params(cfg, rng).items()}
    records = [_record(user="Question %d ?" % i,
                       assistant="! %d\n! %d" % (i, i + 1),
                       rid="r%d" % i) for i in range(6)]
    examples, _stats = build_completion_examples(records, _byte_raw, 64)
    ids, targets, mask = examples

    v1 = _evaluate_completion_loss(params, cfg, examples, max_records=4,
                                   batch_size=3)
    v2 = _evaluate_completion_loss(params, cfg, examples, max_records=4,
                                   batch_size=2)
    assert abs(v1 - v2) < 1e-12  # mêmes enregistrements, quel que soit B
    manual = float(np.mean([
        float(forward_loss(params, cfg, ids[i], targets[i],
                           loss_mask=mask[i])[0]) for i in range(4)]))
    assert abs(v1 - manual) < 1e-12
    # max_records <= 0 : tous les enregistrements.
    vall = _evaluate_completion_loss(params, cfg, examples, max_records=0,
                                     batch_size=4)
    manual_all = float(np.mean([
        float(forward_loss(params, cfg, ids[i], targets[i],
                           loss_mask=mask[i])[0]) for i in range(6)]))
    assert abs(vall - manual_all) < 1e-12


# --- Intégration train() ----------------------------------------------------

def _dataset_file(tmp_path, n=40, long_every=0):
    records = []
    for i in range(n):
        assistant = "```uvi\n@UVI\n@SYNTAX INDENT\n! %d\n```" % i
        if long_every and i % long_every == 0:
            assistant += "\n" + "! 0\n" * 80  # trop long pour seq_len=128
        records.append({
            "id": "uvi-train-v7-%04d" % i,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user",
                 "content": "Écris un programme qui affiche %d." % i},
                {"role": "assistant", "content": assistant}]})
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records),
                    encoding="utf-8")
    return str(path)


def _tiny_cfg():
    return replace(NANO, name="shion-nano-completion-test", d_model=48,
                   n_layer=2, n_head=4, d_ff=96, window=64, use_rope=True)


def test_train_completion_only_end_to_end(tmp_path):
    dataset = _dataset_file(tmp_path, n=40, long_every=5)
    history = []
    summary = train(_tiny_cfg(), None, str(tmp_path / "ckpt"), steps=6,
                    seq_len=128, grad_accum_steps=2, batch_size=3, lr=3e-3,
                    log_every=3, val_fraction=0.25, val_batches=0,
                    dataset_jsonl=dataset, completion_only=True,
                    history=history)
    assert summary["completion_only"] == 1.0
    assert summary["seq_len"] == 128
    assert summary["enregistrements_train"] == 30
    assert summary["enregistrements_validation"] == 10
    # Les enregistrements trop longs sont comptés, pas tronqués.
    assert summary["enregistrements_ignores_train"] \
        + summary["enregistrements_ignores_validation"] > 0
    assert summary["jetons_supervises_train"] > 0
    assert summary["jetons_supervises_vus"] > 0
    assert np.isfinite(summary["perte_finale"])
    assert "perte_validation_initiale" in summary
    assert "perte_validation_finale" in summary
    assert any(e.get("completion_only") for e in history
               if "val_loss" in e)

    # batch_size=1 : chemin 1D, même API.
    summary1 = train(_tiny_cfg(), None, str(tmp_path / "ckpt1"), steps=4,
                     seq_len=128, grad_accum_steps=2, batch_size=1, lr=3e-3,
                     log_every=2, val_fraction=0.25, val_batches=3,
                     dataset_jsonl=dataset, completion_only=True)
    assert summary1["completion_only"] == 1.0
    assert np.isfinite(summary1["perte_validation_finale"])


def test_train_completion_only_refusals(tmp_path):
    # Sans dataset_jsonl : pas de frontière prompt/complétion.
    with pytest.raises(ValueError):
        train(_tiny_cfg(), "Q: x\nR: y\n\n" * 50, str(tmp_path / "a"),
              steps=2, seq_len=32, completion_only=True)
    # seq_len trop petit pour tous les enregistrements : refus explicite
    # plutôt qu'entraîner sur du vide ou du tronqué.
    dataset = _dataset_file(tmp_path, n=10)
    with pytest.raises(ValueError):
        train(_tiny_cfg(), None, str(tmp_path / "b"), steps=2, seq_len=8,
              dataset_jsonl=dataset, completion_only=True)


def test_train_completion_only_bpe_end_to_end(tmp_path):
    # Le chemin réellement visé par le run Track B : BPE + RoPE +
    # completion-only, seq_len court grâce aux fusions.
    texts = ["Q: Écris un programme qui affiche %d.\n"
             "R: ```uvi\n@UVI\n@SYNTAX INDENT\n! %d\n```\n\n" % (i, i)
             for i in range(20)] * 10
    bpe = ByteBPE.train(texts, vocab_size=340)
    merges = str(tmp_path / "bpe_merges.json")
    bpe.save(merges)
    dataset = _dataset_file(tmp_path, n=40)
    summary = train(_tiny_cfg(), None, str(tmp_path / "ckpt-bpe"), steps=6,
                    seq_len=64, grad_accum_steps=2, batch_size=4, lr=3e-3,
                    log_every=3, val_fraction=0.25, val_batches=0,
                    tokenizer_kind="bpe", merges_path=merges,
                    dataset_jsonl=dataset, completion_only=True)
    assert summary["completion_only"] == 1.0
    assert summary["vocab_size"] == bpe.vocab_size
    assert summary["enregistrements_ignores_train"] == 0
    assert np.isfinite(summary["perte_validation_finale"])


def test_train_legacy_default_unchanged_summary(tmp_path):
    dataset = _dataset_file(tmp_path, n=20)
    summary = train(_tiny_cfg(), None, str(tmp_path / "legacy"), steps=4,
                    seq_len=32, grad_accum_steps=2, lr=3e-3, log_every=2,
                    val_fraction=0.25, val_batches=2,
                    dataset_jsonl=dataset)
    assert summary["completion_only"] == 0.0
    assert "jetons_supervises_vus" not in summary
    assert np.isfinite(summary["perte_validation_finale"])


def test_iter_completion_batches_length_bucket_trims_padding():
    records = [
        _record(user="Q ?", assistant="! 1", rid="short"),
        _record(user="Question beaucoup plus longue " * 4,
                assistant="! " + " + ".join(str(i) for i in range(15)),
                rid="long"),
    ] * 20
    examples, stats = build_completion_examples(records, _byte_raw, 320)
    assert stats["kept"] == 40
    batches = list(iter_completion_batches(
        examples, steps=12, rng=np.random.default_rng(1), batch_size=4,
        length_bucket=True))
    assert len(batches) == 12
    for ids, targets, mask in batches:
        assert ids.shape == targets.shape == mask.shape
        assert ids.shape[0] == 4 and ids.shape[1] < 320
        # Aucune colonne de padding pur à droite : la dernière colonne
        # contient au moins un jeton supervisé (EOS du plus long).
        assert mask[:, -1].sum() >= 1
    # Le bucketing ne perd ni ne duplique de jetons supervisés par lot
    # par rapport aux exemples sources tirés : masque inchangé par ligne.
    assert all(int(mask.sum()) >= 4 for _i, _t, mask in batches)


def test_resume_lr_schedule_is_segment_relative(tmp_path):
    # Régression : à la reprise, le planning LR doit repartir sur la
    # durée du nouveau segment. Avant le correctif, opt.t (pas des
    # segments précédents) dépassait total_opt_steps et le LR restait
    # collé au plancher (lr*0.1) pendant tout le segment repris.
    dataset = _dataset_file(tmp_path, n=20)
    first = str(tmp_path / "seg1")
    train(_tiny_cfg(), None, first, steps=8, seq_len=96,
          grad_accum_steps=2, batch_size=2, lr=1e-2, log_every=4,
          val_fraction=0.0, dataset_jsonl=dataset, completion_only=True)
    history = []
    train(_tiny_cfg(), None, str(tmp_path / "seg2"), steps=8, seq_len=96,
          grad_accum_steps=2, batch_size=2, lr=1e-2, warmup_steps=2,
          log_every=2, val_fraction=0.0, dataset_jsonl=dataset,
          completion_only=True, resume_mode="extend",
          resume_from=first + "/training_state.npz", history=history)
    lrs = [entry["lr"] for entry in history if "lr" in entry]
    assert lrs, history
    # Warmup du segment : le LR monte vers le pic demandé, il ne reste
    # pas au plancher 1e-3.
    assert max(lrs) > 5e-3, lrs


# --- Reprise exacte completion-only + bucketing (revue Ylan PR #8) -------

def _varied_dataset_file(tmp_path, n=60):
    records = []
    for i in range(n):
        lines = "\n".join("! %d" % (i + j) for j in range(1 + i % 7))
        records.append({
            "id": "varied-%04d" % i,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user",
                 "content": "Écris un programme qui affiche %d." % i},
                {"role": "assistant",
                 "content": "```uvi\n@UVI\n@SYNTAX INDENT\n%s\n```"
                            % lines}]})
    path = tmp_path / "varied.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records),
                    encoding="utf-8")
    return str(path)


def _state_arrays(path):
    with np.load(path) as data:
        return {k: data[k].copy() for k in data.files
                if k != "meta_json"}


def _assert_states_bit_equal(path_a, path_b):
    a, b = _state_arrays(path_a), _state_arrays(path_b)
    assert set(a) == set(b)
    for key in a:
        assert np.array_equal(a[key], b[key]), key


def _capture_states(monkeypatch, tmp_path, cuts):
    """Copie l'état de reprise aux pas demandés (interruption réelle
    après sauvegarde, protocole Ylan)."""
    import shutil
    from shion import train as train_mod
    original = train_mod._save_training_state
    captured = {}

    def capture(path, params, opt, step, config, **kwargs):
        original(path, params, opt, step, config, **kwargs)
        if step in cuts:
            dest = str(tmp_path / ("state_at_%d.npz" % step))
            shutil.copyfile(path, dest)
            captured[step] = dest

    monkeypatch.setattr(train_mod, "_save_training_state", capture)
    return captured


def test_exact_resume_completion_bucketing_bit_equal(tmp_path,
                                                      monkeypatch):
    # Protocole Ylan PR #8 : BPE + completion-only + bucketing,
    # batch 4, 13 micro-pas, accumulation 3, warmup/cosinus,
    # interruptions après sauvegarde aux pas 6 et 7. Avant correctif :
    # 30/30 poids/moments divergents (pool de bucketing non persisté).
    texts = ["Q: Écris un programme qui affiche %d.\n"
             "R: ```uvi\n@UVI\n@SYNTAX INDENT\n! %d\n```\n\n" % (i, i)
             for i in range(30)] * 10
    bpe = ByteBPE.train(texts, vocab_size=340)
    merges = str(tmp_path / "bpe_merges.json")
    bpe.save(merges)
    dataset = _varied_dataset_file(tmp_path)
    kw = dict(seq_len=64, grad_accum_steps=3, batch_size=4, lr=3e-3,
              warmup_steps=2, log_every=13, val_fraction=0.25,
              val_batches=2, tokenizer_kind="bpe", merges_path=merges,
              dataset_jsonl=dataset, completion_only=True,
              completion_length_bucket=True)
    captured = _capture_states(monkeypatch, tmp_path, cuts=(6, 7))
    full = str(tmp_path / "full")
    train(_tiny_cfg(), None, full, steps=13, save_every=1, **kw)
    assert set(captured) == {6, 7}
    for cut in (6, 7):
        resumed = str(tmp_path / ("resumed%d" % cut))
        train(_tiny_cfg(), None, resumed, steps=13 - cut,
              resume_from=captured[cut], resume_mode="exact", **kw)
        _assert_states_bit_equal(full + "/training_state.npz",
                                 resumed + "/training_state.npz")


def test_exact_resume_completion_bucketing_beyond_first_pool(
        tmp_path, monkeypatch):
    # Pool bucketing batch 4 : 32 lots. Interruption au pas 40 (dans
    # le deuxième pool), reprise exacte jusqu'à 45 : bit à bit égal.
    dataset = _varied_dataset_file(tmp_path)
    kw = dict(seq_len=96, grad_accum_steps=3, batch_size=4, lr=3e-3,
              warmup_steps=2, log_every=45, val_fraction=0.0,
              dataset_jsonl=dataset, completion_only=True,
              completion_length_bucket=True)
    captured = _capture_states(monkeypatch, tmp_path, cuts=(40,))
    full = str(tmp_path / "full45")
    train(_tiny_cfg(), None, full, steps=45, save_every=1, **kw)
    resumed = str(tmp_path / "resumed40")
    train(_tiny_cfg(), None, resumed, steps=5,
          resume_from=captured[40], resume_mode="exact", **kw)
    _assert_states_bit_equal(full + "/training_state.npz",
                             resumed + "/training_state.npz")


def test_phase_transition_from_final_pr7_state_format(tmp_path,
                                                      monkeypatch):
    # Un état réellement écrit au format #7 finale (config sous
    # `config`, aucun champ completion) : reprise exacte et
    # prolongation vers completion-only refusées (mode épinglé),
    # transition de phase explicitement déclarée acceptée.
    dataset = _varied_dataset_file(tmp_path)
    first = str(tmp_path / "all_tokens")
    train(_tiny_cfg(), None, first, steps=6, seq_len=64,
          grad_accum_steps=2, batch_size=2, lr=3e-3, log_every=6,
          val_fraction=0.25, val_batches=2, dataset_jsonl=dataset)
    # Émule le format #7 finale : retire les champs postérieurs.
    state_path = first + "/training_state.npz"
    with np.load(state_path) as data:
        arrays = {k: data[k].copy() for k in data.files}
    meta = json.loads(str(arrays["meta_json"][0]))
    assert "config" in meta and "name" not in meta
    for key in ("completion_only", "completion_length_bucket",
                "train_records_sha256", "val_records_sha256"):
        meta["run"].pop(key, None)
    meta.pop("sampler_state", None)
    arrays["meta_json"] = np.array([json.dumps(meta)])
    legacy = str(tmp_path / "pr7_state.npz")
    np.savez(legacy, **arrays)

    kw = dict(seq_len=96, grad_accum_steps=2, batch_size=4, lr=3e-3,
              log_every=4, val_fraction=0.25, val_batches=2,
              dataset_jsonl=dataset, completion_only=True,
              completion_length_bucket=True)
    for mode in ("exact", "extend"):
        with pytest.raises(ValueError):
            train(_tiny_cfg(), None, str(tmp_path / ("bad_" + mode)),
                  steps=4, resume_from=legacy, resume_mode=mode, **kw)
    captured = _capture_states(monkeypatch, tmp_path, cuts=(8,))
    summary = train(_tiny_cfg(), None, str(tmp_path / "phase"), steps=4,
                    save_every=1, resume_from=legacy,
                    resume_mode="phase", **kw)
    assert summary["completion_only"] == 1.0
    assert summary["pas_total"] == 10.0
    # Et la phase elle-même se reprend exactement ensuite (coupure
    # au pas 8, dans le pool de bucketing de la nouvelle phase).
    train(_tiny_cfg(), None, str(tmp_path / "phase_resumed"), steps=2,
          resume_from=captured[8], resume_mode="exact", **kw)
    _assert_states_bit_equal(
        str(tmp_path / "phase" / "training_state.npz"),
        str(tmp_path / "phase_resumed" / "training_state.npz"))


def test_exact_resume_pins_completion_mode_and_split(tmp_path):
    dataset = _varied_dataset_file(tmp_path)
    kw = dict(seq_len=96, grad_accum_steps=2, batch_size=2, lr=3e-3,
              log_every=6, val_fraction=0.25, val_batches=2,
              dataset_jsonl=dataset, completion_only=True,
              completion_length_bucket=True)
    first = str(tmp_path / "pinned")
    train(_tiny_cfg(), None, first, steps=6, **kw)
    state = first + "/training_state.npz"
    # Bucketing différent : refusé en exact comme en extend.
    for mode in ("exact", "extend"):
        with pytest.raises(ValueError):
            train(_tiny_cfg(), None, str(tmp_path / ("bucket_" + mode)),
                  steps=2, resume_from=state, resume_mode=mode,
                  **dict(kw, completion_length_bucket=False))
    # Séparation train/val différente : refusée en exact.
    with pytest.raises(ValueError):
        train(_tiny_cfg(), None, str(tmp_path / "split"), steps=2,
              resume_from=state, resume_mode="exact",
              **dict(kw, val_fraction=0.5))


def _strip_split_fields(state_path, dest):
    with np.load(state_path) as data:
        arrays = {k: data[k].copy() for k in data.files}
    meta = json.loads(str(arrays["meta_json"][0]))
    for key in ("completion_only", "completion_length_bucket",
                "train_records_sha256", "val_records_sha256"):
        meta["run"].pop(key, None)
    meta.pop("sampler_state", None)
    arrays["meta_json"] = np.array([json.dumps(meta)])
    np.savez(dest, **arrays)
    return dest


def test_legacy_exact_jsonl_split_not_provable_refused(tmp_path):
    # Revue Ylan PR #8 : état #7 finale sur JSONL val_fraction=.25 --
    # corpus_sha256 + fraction ne fixent pas la partition (seed du
    # split absente de l'état). exact/extend refusés même à seed
    # égale, phase explicite acceptée.
    dataset = _varied_dataset_file(tmp_path)
    kw = dict(seq_len=64, grad_accum_steps=2, batch_size=2, lr=3e-3,
              log_every=6, val_fraction=0.25, val_batches=2,
              dataset_jsonl=dataset)
    first = str(tmp_path / "legacy_split")
    train(_tiny_cfg(), None, first, steps=6, seed=13, **kw)
    legacy = _strip_split_fields(first + "/training_state.npz",
                                 str(tmp_path / "legacy_state.npz"))
    for mode in ("exact", "extend"):
        for seed in (13, 45):
            with pytest.raises(ValueError):
                train(_tiny_cfg(), None,
                      str(tmp_path / ("bad_%s_%d" % (mode, seed))),
                      steps=2, seed=seed, resume_from=legacy,
                      resume_mode=mode, **kw)
    summary = train(_tiny_cfg(), None, str(tmp_path / "phase_ok"),
                    steps=2, seed=45, resume_from=legacy,
                    resume_mode="phase", **kw)
    assert summary["pas_total"] == 8.0


def test_legacy_exact_deducible_split_still_exact(tmp_path, monkeypatch):
    # val_fraction=0 : train = corpus entier, validation vide, la
    # séparation est déductible -- le chemin legacy exact reste licite
    # et bit à bit égal.
    dataset = _varied_dataset_file(tmp_path)
    kw = dict(seq_len=64, grad_accum_steps=3, batch_size=2, lr=3e-3,
              log_every=13, val_fraction=0.0, dataset_jsonl=dataset)
    captured = _capture_states(monkeypatch, tmp_path, cuts=(7,))
    full = str(tmp_path / "full_legacy")
    train(_tiny_cfg(), None, full, steps=13, save_every=1, **kw)
    legacy = _strip_split_fields(captured[7],
                                 str(tmp_path / "legacy_at_7.npz"))
    resumed = str(tmp_path / "resumed_legacy")
    train(_tiny_cfg(), None, resumed, steps=6, resume_from=legacy,
          resume_mode="exact", **kw)
    _assert_states_bit_equal(full + "/training_state.npz",
                             resumed + "/training_state.npz")


def test_external_split_leakage_refused(tmp_path):
    # Copies train -> validation renommées et contrast_group partagé :
    # refusés. Split externe distinct valide : accepté.
    train_records = [_record(user="Question %d ?" % i,
                             assistant="! %d" % i, rid="train-%d" % i)
                     for i in range(20)]
    for r in train_records[:5]:
        r["contrast_group"] = "groupe-a"
    train_path = tmp_path / "train_ext.jsonl"
    train_path.write_text(
        "".join(json.dumps(r) + "\n" for r in train_records),
        encoding="utf-8")
    kw = dict(seq_len=64, grad_accum_steps=2, batch_size=2, lr=3e-3,
              log_every=2, val_fraction=0.0, val_batches=2,
              dataset_jsonl=str(train_path), completion_only=True)

    def write_val(records, name):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records),
                        encoding="utf-8")
        return str(path)

    copies = [dict(r, id="renamed-%d" % i)
              for i, r in enumerate(train_records[:3])]
    with pytest.raises(ValueError):
        train(_tiny_cfg(), None, str(tmp_path / "leak_copy"), steps=2,
              val_dataset_jsonl=write_val(copies, "val_copy.jsonl"),
              **kw)
    grouped = [_record(user="Autre question ?", assistant="! 99",
                       rid="val-group")]
    grouped[0]["contrast_group"] = "groupe-a"
    with pytest.raises(ValueError):
        train(_tiny_cfg(), None, str(tmp_path / "leak_group"), steps=2,
              val_dataset_jsonl=write_val(grouped, "val_group.jsonl"),
              **kw)
    valid = [_record(user="Question validation %d ?" % i,
                     assistant="! %d" % (100 + i), rid="val-%d" % i)
             for i in range(5)]
    summary = train(_tiny_cfg(), None, str(tmp_path / "valid_split"),
                    steps=2,
                    val_dataset_jsonl=write_val(valid, "val_ok.jsonl"),
                    **kw)
    assert summary["enregistrements_validation"] == 5
