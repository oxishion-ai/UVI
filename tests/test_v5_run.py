"""Tests du harnais v5 (shion_data/v5_run.py) sur faux enregistrements.

Couvre, sans modèle ni générateurs réels : défauts CLI (pool curé
v5 4 500 + rejeu v4 1 500, 3 époques complètes, LR 3e-4, seq_len
auto mesuré, reprise checkpoint v4, banc gelé 6df1784, sweep n=32),
combinaison des splits group-aware (namespace v4/v5), dédup croisée
par groupe, comptabilité jetons/époques (couverture complète sans
remise), choix mesuré de seq_len, sélection sweep stratifiée,
sous-ensemble d'éval 40, taxonomie vs v4 et rendu markdown.
Le module testé est stdlib-only à l'import.
"""
import pytest

from shion_data import v5_run


def _record(rid, version="v5", category="cat_a", group=None,
            prompt_hash=None, user="fais un truc", assistant="voici"):
    return {
        "id": rid,
        "category": category,
        "generator_version": version,
        "contrast_group": group,
        "prompt_sha256": prompt_hash or ("hash-" + rid),
        "expected_output": ["ok"],
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _grouped(prefix, version, n_groups=4, size=2, category="cat_a",
             group_offset=0):
    records = []
    for g in range(n_groups):
        for v in range(size):
            records.append(_record(
                "%s-%d-%d" % (prefix, g, v), version=version,
                category=category,
                group="cg-%06d" % (g + 1 + group_offset)))
    return records


# ---------------------------------------------------------------------------
# CLI / reprise
# ---------------------------------------------------------------------------

def test_cli_defaults_curated_pool_and_resume():
    args = v5_run.build_parser().parse_args([])
    assert args.v5_count == 4500 and args.v4_count == 1500
    assert args.v5_count + args.v4_count == 6000
    assert args.epochs == 3.0 and args.steps == 0
    assert args.seq_len == 0  # auto, mesuré sur les longueurs réelles
    assert args.max_skipped_fraction == 0.01
    assert args.batch_size == 4 and args.grad_accum == 2
    assert args.lr == 3e-4 and args.warmup_steps == 50
    assert args.sweep_examples >= 24
    assert args.eval_per_category == 8  # 40 tâches sur 5 catégories
    assert args.merges.endswith(
        "shion_data/data/bpe_merges_synthetic.json")
    assert v5_run.resolve_resume(args) == v5_run.DEFAULT_RESUME
    assert "track-b-v4-micro-epochs3" in v5_run.DEFAULT_RESUME
    assert v5_run.DEFAULT_OUT.endswith("track-b-v5-micro")
    assert "UVI-eval-frozen-6df1784" in v5_run.DEFAULT_EVAL_HARNESS_DIR
    assert v5_run.BENCH_COMMIT.startswith("6df1784")
    # Mêmes prompts échantillons que v4, verbatim comparables.
    assert len(v5_run.SAMPLE_PROMPTS) == 5
    assert any("TriplerSignal" in p for p in v5_run.SAMPLE_PROMPTS)
    assert any("Nora" in p for p in v5_run.SAMPLE_PROMPTS)


def test_fresh_and_explicit_resume():
    parser = v5_run.build_parser()
    assert v5_run.resolve_resume(parser.parse_args(["--fresh"])) is None
    assert v5_run.resolve_resume(
        parser.parse_args(["--resume", ""])) is None
    assert v5_run.resolve_resume(parser.parse_args(
        ["--resume", "/tmp/x/training_state.npz"])
    ) == "/tmp/x/training_state.npz"


def test_validate_args_rejects_bad_combinations():
    parser = v5_run.build_parser()
    for argv in (["--v5-count", "0", "--v4-count", "0"],
                 ["--epochs", "0"],
                 ["--seq-len", "-1"],
                 ["--val-fraction", "1.0"],
                 ["--min-lr-ratio", "2"],
                 ["--eval-per-category", "0"]):
        with pytest.raises(ValueError):
            v5_run.validate_args(parser.parse_args(argv))
    # --steps explicite (segment) rend --epochs 0 licite, seq_len 0
    # (auto) est le défaut licite.
    v5_run.validate_args(parser.parse_args(
        ["--epochs", "0", "--steps", "10"]))


# ---------------------------------------------------------------------------
# Combinaison / split / dédup
# ---------------------------------------------------------------------------

def test_combine_splits_namespaces_groups_and_shuffles():
    v4_train = _grouped("v4tr", "v4", n_groups=5)
    v4_val = _grouped("v4va", "v4", n_groups=2, group_offset=100)
    v5_train = _grouped("v5tr", "v5", n_groups=6)
    v5_val = _grouped("v5va", "v5", n_groups=2, group_offset=100)
    train, val = v5_run.combine_splits(
        v4_train, v4_val, v5_train, v5_val, seed=7)
    assert len(train) == 22 and len(val) == 8
    assert {r["dataset_version"] for r in train} == {"v4", "v5"}
    groups = {r["contrast_group"] for r in train + val}
    assert "v4:cg-000001" in groups and "v5:cg-000001" in groups
    v5_run.assert_groups_intact(train, val)
    for records in (train, val):
        seen = {}
        for i, record in enumerate(records):
            seen.setdefault(record["contrast_group"], []).append(i)
        for positions in seen.values():
            assert positions == list(range(positions[0],
                                           positions[0]
                                           + len(positions)))
    train2, val2 = v5_run.combine_splits(
        v4_train, v4_val, v5_train, v5_val, seed=7)
    assert [r["id"] for r in train] == [r["id"] for r in train2]
    assert [r["id"] for r in val] == [r["id"] for r in val2]
    assert v4_train[0]["contrast_group"] == "cg-000001"
    assert "dataset_version" not in v4_train[0]


def test_assert_groups_intact_detects_overlap():
    train = [_record("a", group="v5:cg5-000001")]
    val = [_record("b", group="v5:cg5-000001")]
    with pytest.raises(ValueError):
        v5_run.assert_groups_intact(train, val)


def test_cross_version_dedup_drops_whole_group():
    reference = [_record("v4-1", version="v4", prompt_hash="dup")]
    candidates = [
        _record("v5-1", group="cg5-000001", prompt_hash="dup"),
        _record("v5-2", group="cg5-000001", prompt_hash="other"),
        _record("v5-3", group="cg5-000002", prompt_hash="fine"),
        _record("v5-4", group="cg5-000002", prompt_hash="fine2"),
    ]
    kept, stats = v5_run.drop_cross_version_prompt_duplicates(
        reference, candidates)
    assert [r["id"] for r in kept] == ["v5-3", "v5-4"]
    assert stats["dropped_records"] == 2
    assert stats["dropped_groups"] == 1


# ---------------------------------------------------------------------------
# Comptabilité jetons / seq_len / époques
# ---------------------------------------------------------------------------

def _fake_encode(text):
    return list(range(len(text.split())))


def test_token_accounting_and_lengths_consistent():
    records = [
        _record("a", version="v5", user="un deux trois",
                assistant="quatre cinq"),
        _record("b", version="v4", user="un", assistant="deux"),
    ]
    lengths = v5_run.record_token_lengths(records, _fake_encode)
    accounting = v5_run.token_accounting(records, _fake_encode, 1000)
    assert accounting["kept"] == 2
    assert accounting["max_seq_len_needed"] == max(lengths)
    assert accounting["real_tokens_kept"] == sum(lengths)
    tight = v5_run.token_accounting(records, _fake_encode,
                                    min(lengths))
    assert tight["kept"] == 1 and tight["skipped_too_long"] == 1
    assert tight["by_version"]["v5"]["skipped_too_long"] == 1


def test_choose_seq_len_measured_smallest():
    # 99 enregistrements de 100, un de 300 : à 1 % d'écartés permis,
    # seq_len couvre les 100 (arrondi au multiple de 16) et écarte 1.
    choice = v5_run.choose_seq_len([100] * 99 + [300], 0.01)
    assert choice["seq_len"] == 112
    assert choice["skipped_at_seq_len"] == 1
    assert choice["max_length_needed"] == 300
    # Sans écart permis, seq_len couvre le plus long.
    strict = v5_run.choose_seq_len([100] * 99 + [300], 0.0)
    assert strict["seq_len"] == 304
    assert strict["skipped_at_seq_len"] == 0
    # Plancher minimum respecté.
    small = v5_run.choose_seq_len([10] * 50, 0.01)
    assert small["seq_len"] == 96
    with pytest.raises(ValueError):
        v5_run.choose_seq_len([], 0.01)


def test_plan_training_three_full_epochs():
    plan = v5_run.plan_training(
        kept_train_records=5400, batch_size=4, grad_accum=2,
        epochs=3.0, seq_len=224, supervised_tokens_per_epoch=300000)
    assert plan["micro_steps"] == 4050
    assert plan["optimizer_steps"] == 2025
    assert plan["records_seen"] == 16200
    assert plan["epochs_seen"] == 3.0
    # Époques sans remise : couverture unique complète, pas
    # l'espérance du tirage avec remise.
    assert plan["expected_unique_fraction"] == 1.0
    assert plan["expected_unique_records"] == 5400
    assert plan["supervised_tokens_seen_expected"] == 900000
    assert "without replacement" in plan["sampling"]
    # Segment explicite (reprise après redémarrage).
    segment = v5_run.plan_training(
        5400, 4, 2, 3.0, 224, 300000, steps_override=1000)
    assert segment["source"] == "steps_override"
    assert segment["micro_steps"] == 1000
    assert segment["records_seen"] == 4000


def test_plan_training_partial_final_lot_per_epoch():
    # Cas Ylan (revue PR #9, porté PR #10) : 21 exemples, batch 4, 3 époques.
    # Chaque époque = 6 micro-lots (5 pleins + 1 de 1), donc 18 lots
    # et 63 enregistrements, pas 16 lots / 64 tirages avec remise.
    plan = v5_run.plan_training(21, 4, 3, 3, 112, 400)
    assert plan["micro_steps_per_epoch"] == 6
    assert plan["last_lot_size"] == 1
    assert plan["micro_steps"] == 18
    assert plan["records_seen"] == 63
    assert plan["epochs_seen"] == 3.0
    assert plan["complete_epochs"] == 3
    assert plan["partial_epoch_fraction"] == 0
    # Début d'époque : distingué des passages complets.
    plan2 = v5_run.plan_training(21, 4, 3, 1.5, 112, 400)
    assert plan2["complete_epochs"] == 1
    assert plan2["partial_epoch_fraction"] == pytest.approx(0.5)
    assert plan2["micro_steps"] == 6 + 3  # 11 records -> 3 lots
    # Bucketing : le lot de 1 peut tomber parmi les 3 lots traversés,
    # compte réel borné 21+9 .. 21+12, pas 32 annoncé comme réalisé.
    assert plan2["records_seen_min"] == 21 + 9
    assert plan2["records_seen_max"] == 21 + 12
    assert plan2["records_seen_exact"] is False
    # steps_override : le lot partiel borne les enregistrements vus.
    plan3 = v5_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=6)
    assert plan3["records_seen"] == 21
    assert plan3["complete_epochs"] == 1
    plan4 = v5_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=7)
    assert plan4["records_seen"] == 25  # borne max (compat)
    assert plan4["records_seen_min"] == 22
    assert plan4["records_seen_max"] == 25
    assert plan4["records_seen_exact"] is False
    assert plan4["partial_epoch_fraction"] == pytest.approx(4 / 21)
    # Cas Ylan : 21/4, --steps 5 -> 17 ou 20 selon la graine.
    plan5 = v5_run.plan_training(21, 4, 1, 0, 112, 400,
                                 steps_override=5)
    assert (plan5["records_seen_min"],
            plan5["records_seen_max"]) == (17, 20)
    # Époques complètes : borne exacte.
    assert plan["records_seen_exact"] is True
    assert plan["records_seen_min"] == plan["records_seen_max"] == 63


def test_resume_mode_explicit_phase_by_default():
    parser = v5_run.build_parser()
    # Parcours documenté : reprise checkpoint v4 -> pool v5 = phase.
    args = parser.parse_args([])
    assert args.resume_mode is None
    assert v5_run.resolve_resume_mode(
        args, v5_run.resolve_resume(args)) == "phase"
    # Sans reprise : exact (sans objet), jamais phase implicite.
    fresh = parser.parse_args(["--fresh"])
    assert v5_run.resolve_resume_mode(
        fresh, v5_run.resolve_resume(fresh)) == "exact"
    # Mode explicite honoré tel quel, exact non affaibli.
    for mode in ("exact", "extend", "phase"):
        parsed = parser.parse_args(["--resume-mode", mode])
        v5_run.validate_args(parsed)
        assert v5_run.resolve_resume_mode(parsed, "/tmp/x") == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["--resume-mode", "approx"])
    bad = parser.parse_args([])
    bad.resume_mode = "approx"
    with pytest.raises(ValueError):
        v5_run.validate_args(bad)
    with pytest.raises(ValueError):
        v5_run.resolve_resume_mode(bad, "/tmp/x")


def test_eval_filter_always_pinned_even_skip_eval(tmp_path):
    from shion_data.synthetic import (assert_pinned_eval_source,
                                     load_eval_digests)
    # --skip-eval / fichier public absent : empreintes commitées.
    source = v5_run.resolve_eval_filter_source(
        str(tmp_path / "absent" / "tasks_public.jsonl"))
    assert source == v5_run.DEFAULT_EVAL_DIGESTS
    assert_pinned_eval_source(source)
    prompt_hashes, _output_hashes, n_eval = load_eval_digests(source)
    assert n_eval == 200 and len(prompt_hashes) == 200
    # Fichier public tronqué (1 tâche) : source choisie mais refusée
    # par le contrôle épinglé, jamais un filtre partiel silencieux.
    truncated = tmp_path / "tasks_public.jsonl"
    truncated.write_text('{"id": "x"}\n', encoding="utf-8")
    assert v5_run.resolve_eval_filter_source(
        str(truncated)) == str(truncated)
    with pytest.raises(ValueError):
        assert_pinned_eval_source(str(truncated))
    # Sidecar copié sans empreintes de traces (revue 6416976194) :
    # déclarations source/commit conservées, contenu refusé quand même
    # (octets canoniques épinglés + compte de traces).
    import json as _json
    data = _json.load(open(source, encoding="utf-8"))
    data["expected_output_sha256"] = []
    stripped = tmp_path / "eval_digests.json"
    stripped.write_text(_json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        assert_pinned_eval_source(str(stripped))
    # Toute autre altération du sidecar est refusée aussi.
    data = _json.load(open(source, encoding="utf-8"))
    data["prompt_sha256"] = data["prompt_sha256"][::-1]
    altered = tmp_path / "eval_digests2.json"
    altered.write_text(_json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        assert_pinned_eval_source(str(altered))


def test_actual_accounting_reconciles_summary():
    plan = v5_run.plan_training(5400, 4, 2, 3.0, 224, 300000)
    actual = v5_run.actual_accounting({
        "jetons_supervises_vus": 900000,
        "jetons_supervises_train": 300000,
        "jetons_vus": 1500000,
        "perte_validation_initiale": 1.5,
        "perte_validation_finale": 0.4,
    }, plan)
    assert actual["supervised_tokens_seen_actual"] == 900000
    assert actual["supervised_tokens_seen_ratio_actual_over_expected"] \
        == 1.0
    assert actual["val_loss_final"] == 0.4


def test_epoch_sampling_covers_every_record_each_epoch():
    # Priorité Axel : époques complètes, tout le pool vu à chaque
    # époque (paires minimales incluses), pas de tirage avec remise.
    import numpy as np
    from shion.train import iter_completion_batches
    n, width = 20, 6
    ids = np.tile(np.arange(n, dtype=np.int64)[:, None], (1, width))
    targets = ids.copy()
    mask = np.ones((n, width), dtype=np.float64)
    mask[:, 0] = 0.0
    rng = np.random.default_rng(0)
    seen = []
    for batch_ids, _t, _m in iter_completion_batches(
            (ids, targets, mask), steps=15, rng=rng, batch_size=4,
            length_bucket=True, epoch_sampling=True):
        seen.extend(int(v) for v in batch_ids[:, 0])
    assert sorted(seen) == sorted(list(range(n)) * 3)


# ---------------------------------------------------------------------------
# Sweep / éval / taxonomie / rendu
# ---------------------------------------------------------------------------

def test_select_sweep_examples_stratified():
    val = []
    for version in ("v4", "v5"):
        for category in ("cat_a", "cat_b"):
            for i in range(20):
                record = _record("%s-%s-%d" % (version, category, i),
                                 version=version, category=category)
                record["dataset_version"] = version
                val.append(record)
    selected = v5_run.select_sweep_examples(val, 32)
    assert len(selected) == 32
    counts = v5_run.counts_by(selected, "dataset_version", "category")
    assert counts == {"v4/cat_a": 8, "v4/cat_b": 8,
                      "v5/cat_a": 8, "v5/cat_b": 8}


def test_stratified_eval_subset_is_40():
    tasks = [{"id": "%s-%d" % (cat, i), "category": cat}
             for cat in ("a", "b", "c", "d", "e") for i in range(20)]
    subset = v5_run.stratified_eval_subset(tasks, 8)
    assert len(subset) == 40
    assert v5_run.counts_by(subset, "category") == {
        cat: 8 for cat in "abcde"}


def test_failure_taxonomy_and_v4_comparison():
    details = [
        {"category": "diagnostics", "repair_attempted": True,
         "raw": {"parse": False, "run": False, "vm_faithful": False},
         "system": {"parse": True, "run": True,
                    "vm_faithful": False}},
        {"category": "diagnostics", "repair_attempted": False,
         "raw": {"parse": True, "run": True, "vm_faithful": True},
         "system": {"parse": True, "run": True,
                    "vm_faithful": True}},
        {"category": "ordered_traces", "repair_attempted": False,
         "raw": {"parse": True, "run": False, "vm_faithful": False},
         "system": {"parse": True, "run": False,
                    "vm_faithful": False}},
    ]
    taxonomy = v5_run.failure_taxonomy(details)
    assert taxonomy["raw"] == {"vm_faithful": 1, "parse_fail": 1,
                               "run_fail_after_parse": 1,
                               "run_ok_not_vm_faithful": 0}
    assert taxonomy["repair"]["attempted"] == 1
    assert taxonomy["repair"]["parse_recovered"] == 1

    report = {
        "raw": {"parse": 37, "run": 26, "vm_faithful": 1,
                "output_match": 1,
                "by_category": {"diagnostics": {
                    "n": 8, "parse": 7, "run": 4,
                    "vm_faithful": 1}}},
        "system_repair": {"parse": 40, "run": 28, "vm_faithful": 1},
        "repair_attempts": 3,
        "taxonomy": {"raw": {"vm_faithful": 1, "parse_fail": 3,
                             "run_fail_after_parse": 11,
                             "run_ok_not_vm_faithful": 25}},
    }
    comparison = v5_run.compare_to_v4(report)
    # Référence v4 PR #9, banc gelé : 36/25/0, output_match 0.
    assert comparison["raw_parse_delta"] == 1
    assert comparison["raw_run_delta"] == 1
    assert comparison["raw_vm_faithful_delta"] == 1
    assert comparison["raw_output_match_delta"] == 1
    assert comparison["system_run_delta"] == 1
    assert comparison["repair_attempts_delta"] == -1
    assert comparison["taxonomy_raw_delta"]["parse_fail"] == -1
    assert comparison["by_category"]["diagnostics"][
        "vm_faithful_delta_vs_v4"] == 1


def test_render_markdown_contains_v5_tables_and_sample():
    report = {
        "config": {"resume_resolved": "/x/training_state.npz",
                   "merges": "merges.json", "out": "/tmp/out",
                   "lr": 3e-4, "warmup_steps": 50,
                   "min_lr_ratio": 0.1},
        "phases": {
            "dataset": {
                "v5": {"generated": 4500, "after_cross_dedup": 4500,
                       "train_records": 4050, "val_records": 450},
                "v4": {"generated": 1500, "after_cross_dedup": 1500,
                       "train_records": 1350, "val_records": 150},
                "combined": {"train_records": 5400,
                             "val_records": 600},
                "eval_overlap_combined": {
                    "prompt_overlap": 0,
                    "expected_output_overlap": 0},
                "cross_dedup": {"dropped_records": 0},
            },
            "accounting": {
                "train_tokens": {"kept": 5380,
                                 "skipped_too_long": 20,
                                 "max_seq_len_needed": 300,
                                 "supervised_tokens_kept": 300000},
                "plan": {"micro_steps": 4035, "batch_size": 4,
                         "grad_accum": 2,
                         "effective_batch_records": 8,
                         "optimizer_steps": 2018,
                         "records_seen": 16140, "epochs_seen": 3.0,
                         "expected_unique_fraction": 1.0},
                "actual": {"supervised_tokens_seen_actual": 900000,
                           "supervised_tokens_seen_expected": 900000,
                           "positions_seen_actual": 1500000,
                           "val_loss_initial": 1.5,
                           "val_loss_final": 0.4},
            },
            "decoding_sweep": {
                "examples": 32, "chosen_label": "T=0.2",
                "results": [{"label": "T=0.2", "faithful": 3,
                             "n": 32, "parse": 32,
                             "mean_repetition": 0.1}],
            },
        },
        "eval": {
            "subset_n": 40, "repair_attempts": 3,
            "raw": {"parse": 37, "run": 26, "vm_faithful": 1,
                    "n": 40,
                    "by_category": {"diagnostics": {
                        "n": 8, "parse": 7, "run": 4,
                        "vm_faithful": 1}}},
            "system_repair": {"parse": 40, "run": 28,
                              "vm_faithful": 1, "n": 40,
                              "by_category": {"diagnostics": {
                                  "n": 8, "parse": 8, "run": 5,
                                  "vm_faithful": 1}}},
            "taxonomy": {"raw": {"parse_fail": 3},
                         "repair": {"attempted": 3,
                                    "parse_recovered": 3,
                                    "still_parse_fail": 0}},
            "v4_comparison": {"raw_parse_delta": 1,
                              "raw_run_delta": 1,
                              "raw_vm_faithful_delta": 1,
                              "raw_output_match_delta": 1,
                              "system_parse_delta": 0,
                              "system_run_delta": 1,
                              "repair_attempts_delta": -1,
                              "caveat": "caveat"},
        },
        "samples": [{"prompt": "prompt témoin",
                     "response": "réponse verbatim"}],
        "total_seconds": 7200,
    }
    text = v5_run.render_markdown(report)
    assert "Track B v5" in text
    assert "diagnostics" in text
    assert "Vs v4 PR #9" in text
    assert "réponse verbatim" in text
    assert "Shion désactivé" in text


def test_checkpoint_merges_sha_real_training_state_format(tmp_path):
    # Complément Ylan (issue #1 7851342779) : vrai training_state.npz
    # BPE écrit par train(), pas une sentinelle plate. Le SHA est sous
    # meta["config"], absent de la racine ; le précontrôle v5 doit le
    # lire là, et toujours refuser un BPE différent.
    import json as _json
    from dataclasses import replace

    import numpy as np

    from shion.bpe import ByteBPE
    from shion.config import NANO
    from shion.train import train
    texts = ["Q: Écris un programme UVI qui affiche les nombres.\n"
             "R: ```uvi\n@UVI\n@SYNTAX INDENT\n! 1\n```\n\n"] * 30
    bpe = ByteBPE.train(texts, vocab_size=340)
    merges = str(tmp_path / "bpe_merges.json")
    bpe.save(merges)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("".join(_json.dumps(r) + "\n"
                               for r in [_record("r%d" % i)
                                         for i in range(20)]),
                       encoding="utf-8")
    cfg = replace(NANO, name="shion-nano-bpe-v5-test", d_model=48,
                  n_layer=2, n_head=4, d_ff=96, window=64,
                  use_rope=True)
    out = str(tmp_path / "ckpt")
    train(cfg, None, out, steps=2, seq_len=32, grad_accum_steps=1,
          log_every=2, val_fraction=0.0, tokenizer_kind="bpe",
          merges_path=merges, dataset_jsonl=str(dataset))
    with np.load(out + "/training_state.npz") as state:
        meta = _json.loads(str(state["meta_json"][0]))
    assert "tokenizer_merges_sha256" not in meta  # pas à la racine
    assert meta["config"]["tokenizer_merges_sha256"] == \
        bpe.merges_sha256()
    assert v5_run.checkpoint_merges_sha256(meta) == \
        bpe.merges_sha256()
    # BPE différent : refusé par la comparaison du précontrôle.
    other = ByteBPE.train(["autre texte sans rapport " * 20],
                          vocab_size=300)
    assert v5_run.checkpoint_merges_sha256(meta) != \
        other.merges_sha256()
    # Désaccord config vs racine : refusé, jamais tranché en silence.
    conflict = dict(meta, tokenizer_merges_sha256="0" * 64)
    with pytest.raises(ValueError):
        v5_run.checkpoint_merges_sha256(conflict)
    assert v5_run.checkpoint_merges_sha256({}) is None
