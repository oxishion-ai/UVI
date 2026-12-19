"""Tests du harnais v6 (shion_data/v6_run.py) sur faux enregistrements.

Couvre, sans modèle ni générateurs réels : défauts CLI (pool curé
v6 4 500 + rejeu v5 1 500, 3 époques complètes, LR 3e-4, seq_len
auto mesuré, reprise checkpoint v5, banc gelé 6df1784, sweep n=32),
combinaison des splits group-aware (namespace v5/v6), dédup croisée
par groupe, comptabilité jetons/époques (couverture complète sans
remise), choix mesuré de seq_len, sélection sweep stratifiée,
sous-ensemble d'éval 40, taxonomie vs v5 et rendu markdown.
Le module testé est stdlib-only à l'import.
"""
import pytest

from shion_data import v6_run


def _record(rid, version="v6", category="cat_a", group=None,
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
    args = v6_run.build_parser().parse_args([])
    assert args.v6_count == 4500 and args.v5_count == 1500
    assert args.v6_count + args.v5_count == 6000
    assert args.epochs == 3.0 and args.steps == 0
    assert args.seq_len == 0  # auto, mesuré sur les longueurs réelles
    assert args.max_skipped_fraction == 0.01
    assert args.batch_size == 4 and args.grad_accum == 2
    assert args.lr == 3e-4 and args.warmup_steps == 50
    assert args.sweep_examples >= 24
    assert args.eval_per_category == 8  # 40 tâches sur 5 catégories
    assert args.merges.endswith(
        "shion_data/data/bpe_merges_synthetic.json")
    assert v6_run.resolve_resume(args) == v6_run.DEFAULT_RESUME
    assert "track-b-v5-micro/training_state.npz" in v6_run.DEFAULT_RESUME
    assert v6_run.DEFAULT_OUT.endswith("track-b-v6-micro")
    assert "UVI-eval-frozen-6df1784" in v6_run.DEFAULT_EVAL_HARNESS_DIR
    assert v6_run.BENCH_COMMIT.startswith("6df1784")
    # Mêmes prompts échantillons que v5, verbatim comparables.
    assert len(v6_run.SAMPLE_PROMPTS) == 5
    assert any("TriplerSignal" in p for p in v6_run.SAMPLE_PROMPTS)
    assert any("Nora" in p for p in v6_run.SAMPLE_PROMPTS)


def test_fresh_and_explicit_resume():
    parser = v6_run.build_parser()
    assert v6_run.resolve_resume(parser.parse_args(["--fresh"])) is None
    assert v6_run.resolve_resume(
        parser.parse_args(["--resume", ""])) is None
    assert v6_run.resolve_resume(parser.parse_args(
        ["--resume", "/tmp/x/training_state.npz"])
    ) == "/tmp/x/training_state.npz"


def test_validate_args_rejects_bad_combinations():
    parser = v6_run.build_parser()
    for argv in (["--v6-count", "0", "--v5-count", "0"],
                 ["--epochs", "0"],
                 ["--seq-len", "-1"],
                 ["--val-fraction", "1.0"],
                 ["--min-lr-ratio", "2"],
                 ["--eval-per-category", "0"]):
        with pytest.raises(ValueError):
            v6_run.validate_args(parser.parse_args(argv))
    # --steps explicite (segment) rend --epochs 0 licite, seq_len 0
    # (auto) est le défaut licite.
    v6_run.validate_args(parser.parse_args(
        ["--epochs", "0", "--steps", "10"]))


# ---------------------------------------------------------------------------
# Combinaison / split / dédup
# ---------------------------------------------------------------------------

def test_combine_splits_namespaces_groups_and_shuffles():
    v5_train = _grouped("v5tr", "v5", n_groups=5)
    v5_val = _grouped("v5va", "v5", n_groups=2, group_offset=100)
    v6_train = _grouped("v6tr", "v6", n_groups=6)
    v6_val = _grouped("v6va", "v6", n_groups=2, group_offset=100)
    train, val = v6_run.combine_splits(
        v5_train, v5_val, v6_train, v6_val, seed=7)
    assert len(train) == 22 and len(val) == 8
    assert {r["dataset_version"] for r in train} == {"v5", "v6"}
    groups = {r["contrast_group"] for r in train + val}
    assert "v5:cg-000001" in groups and "v6:cg-000001" in groups
    v6_run.assert_groups_intact(train, val)
    for records in (train, val):
        seen = {}
        for i, record in enumerate(records):
            seen.setdefault(record["contrast_group"], []).append(i)
        for positions in seen.values():
            assert positions == list(range(positions[0],
                                           positions[0]
                                           + len(positions)))
    train2, val2 = v6_run.combine_splits(
        v5_train, v5_val, v6_train, v6_val, seed=7)
    assert [r["id"] for r in train] == [r["id"] for r in train2]
    assert [r["id"] for r in val] == [r["id"] for r in val2]
    assert v5_train[0]["contrast_group"] == "cg-000001"
    assert "dataset_version" not in v5_train[0]


def test_assert_groups_intact_detects_overlap():
    train = [_record("a", group="v6:cg5-000001")]
    val = [_record("b", group="v6:cg5-000001")]
    with pytest.raises(ValueError):
        v6_run.assert_groups_intact(train, val)


def test_cross_version_dedup_drops_whole_group():
    reference = [_record("v5-1", version="v5", prompt_hash="dup")]
    candidates = [
        _record("v6-1", group="cg5-000001", prompt_hash="dup"),
        _record("v6-2", group="cg5-000001", prompt_hash="other"),
        _record("v6-3", group="cg5-000002", prompt_hash="fine"),
        _record("v6-4", group="cg5-000002", prompt_hash="fine2"),
    ]
    kept, stats = v6_run.drop_cross_version_prompt_duplicates(
        reference, candidates)
    assert [r["id"] for r in kept] == ["v6-3", "v6-4"]
    assert stats["dropped_records"] == 2
    assert stats["dropped_groups"] == 1


# ---------------------------------------------------------------------------
# Comptabilité jetons / seq_len / époques
# ---------------------------------------------------------------------------

def _fake_encode(text):
    return list(range(len(text.split())))


def test_token_accounting_and_lengths_consistent():
    records = [
        _record("a", version="v6", user="un deux trois",
                assistant="quatre cinq"),
        _record("b", version="v5", user="un", assistant="deux"),
    ]
    lengths = v6_run.record_token_lengths(records, _fake_encode)
    accounting = v6_run.token_accounting(records, _fake_encode, 1000)
    assert accounting["kept"] == 2
    assert accounting["max_seq_len_needed"] == max(lengths)
    assert accounting["real_tokens_kept"] == sum(lengths)
    tight = v6_run.token_accounting(records, _fake_encode,
                                    min(lengths))
    assert tight["kept"] == 1 and tight["skipped_too_long"] == 1
    assert tight["by_version"]["v6"]["skipped_too_long"] == 1


def test_choose_seq_len_measured_smallest():
    # 99 enregistrements de 100, un de 300 : à 1 % d'écartés permis,
    # seq_len couvre les 100 (arrondi au multiple de 16) et écarte 1.
    choice = v6_run.choose_seq_len([100] * 99 + [300], 0.01)
    assert choice["seq_len"] == 112
    assert choice["skipped_at_seq_len"] == 1
    assert choice["max_length_needed"] == 300
    # Sans écart permis, seq_len couvre le plus long.
    strict = v6_run.choose_seq_len([100] * 99 + [300], 0.0)
    assert strict["seq_len"] == 304
    assert strict["skipped_at_seq_len"] == 0
    # Plancher minimum respecté.
    small = v6_run.choose_seq_len([10] * 50, 0.01)
    assert small["seq_len"] == 96
    with pytest.raises(ValueError):
        v6_run.choose_seq_len([], 0.01)


def test_plan_training_three_full_epochs():
    plan = v6_run.plan_training(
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
    segment = v6_run.plan_training(
        5400, 4, 2, 3.0, 224, 300000, steps_override=1000)
    assert segment["source"] == "steps_override"
    assert segment["micro_steps"] == 1000
    assert segment["records_seen"] == 4000


def test_actual_accounting_reconciles_summary():
    plan = v6_run.plan_training(5400, 4, 2, 3.0, 224, 300000)
    actual = v6_run.actual_accounting({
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
    for version in ("v5", "v6"):
        for category in ("cat_a", "cat_b"):
            for i in range(20):
                record = _record("%s-%s-%d" % (version, category, i),
                                 version=version, category=category)
                record["dataset_version"] = version
                val.append(record)
    selected = v6_run.select_sweep_examples(val, 32)
    assert len(selected) == 32
    counts = v6_run.counts_by(selected, "dataset_version", "category")
    assert counts == {"v5/cat_a": 8, "v5/cat_b": 8,
                      "v6/cat_a": 8, "v6/cat_b": 8}


def test_stratified_eval_subset_is_40():
    tasks = [{"id": "%s-%d" % (cat, i), "category": cat}
             for cat in ("a", "b", "c", "d", "e") for i in range(20)]
    subset = v6_run.stratified_eval_subset(tasks, 8)
    assert len(subset) == 40
    assert v6_run.counts_by(subset, "category") == {
        cat: 8 for cat in "abcde"}


def test_failure_taxonomy_and_v5_comparison():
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
    taxonomy = v6_run.failure_taxonomy(details)
    assert taxonomy["raw"] == {"vm_faithful": 1, "parse_fail": 1,
                               "run_fail_after_parse": 1,
                               "run_ok_not_vm_faithful": 0}
    assert taxonomy["repair"]["attempted"] == 1
    assert taxonomy["repair"]["parse_recovered"] == 1

    report = {
        "raw": {"parse": 37, "run": 33, "vm_faithful": 1,
                "output_match": 1,
                "by_category": {"diagnostics": {
                    "n": 8, "parse": 7, "run": 4,
                    "vm_faithful": 1}}},
        "system_repair": {"parse": 40, "run": 36, "vm_faithful": 1},
        "repair_attempts": 3,
        "taxonomy": {"raw": {"vm_faithful": 1, "parse_fail": 3,
                             "run_fail_after_parse": 3,
                             "run_ok_not_vm_faithful": 33}},
    }
    comparison = v6_run.compare_to_v5(report)
    # Référence v5 PR #10, banc gelé : 36/32/0, output_match 0.
    assert comparison["raw_parse_delta"] == 1
    assert comparison["raw_run_delta"] == 1
    assert comparison["raw_vm_faithful_delta"] == 1
    assert comparison["raw_output_match_delta"] == 1
    assert comparison["system_run_delta"] == 1
    assert comparison["repair_attempts_delta"] == -1
    assert comparison["taxonomy_raw_delta"]["parse_fail"] == -1
    assert comparison["by_category"]["diagnostics"][
        "vm_faithful_delta_vs_v5"] == 1


def test_render_markdown_contains_v6_tables_and_sample():
    report = {
        "config": {"resume_resolved": "/x/training_state.npz",
                   "merges": "merges.json", "out": "/tmp/out",
                   "lr": 3e-4, "warmup_steps": 50,
                   "min_lr_ratio": 0.1},
        "phases": {
            "dataset": {
                "v6": {"generated": 4500, "after_cross_dedup": 4500,
                       "train_records": 4050, "val_records": 450},
                "v5": {"generated": 1500, "after_cross_dedup": 1500,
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
            "raw": {"parse": 37, "run": 33, "vm_faithful": 1,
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
            "v5_comparison": {"raw_parse_delta": 1,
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
    text = v6_run.render_markdown(report)
    assert "Track B v6" in text
    assert "diagnostics" in text
    assert "Vs v5 PR #10" in text
    assert "réponse verbatim" in text
    assert "Shion désactivé" in text

def test_plan_training_partial_final_lot_per_epoch():
    # Cas Ylan (revue PR #9, porté PR #10 puis #11) : 21 exemples, batch 4, 3 époques.
    # Chaque époque = 6 micro-lots (5 pleins + 1 de 1), donc 18 lots
    # et 63 enregistrements, pas 16 lots / 64 tirages avec remise.
    plan = v6_run.plan_training(21, 4, 3, 3, 112, 400)
    assert plan["micro_steps_per_epoch"] == 6
    assert plan["last_lot_size"] == 1
    assert plan["micro_steps"] == 18
    assert plan["records_seen"] == 63
    assert plan["epochs_seen"] == 3.0
    assert plan["complete_epochs"] == 3
    assert plan["partial_epoch_fraction"] == 0
    # Début d'époque : distingué des passages complets.
    plan2 = v6_run.plan_training(21, 4, 3, 1.5, 112, 400)
    assert plan2["complete_epochs"] == 1
    assert plan2["partial_epoch_fraction"] == pytest.approx(0.5)
    assert plan2["micro_steps"] == 6 + 3  # 11 records -> 3 lots
    # Bucketing : le lot de 1 peut tomber parmi les 3 lots traversés,
    # compte réel borné 21+9 .. 21+12, pas 32 annoncé comme réalisé.
    assert plan2["records_seen_min"] == 21 + 9
    assert plan2["records_seen_max"] == 21 + 12
    assert plan2["records_seen_exact"] is False
    # steps_override : le lot partiel borne les enregistrements vus.
    plan3 = v6_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=6)
    assert plan3["records_seen"] == 21
    assert plan3["complete_epochs"] == 1
    plan4 = v6_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=7)
    assert plan4["records_seen"] == 25  # borne max (compat)
    assert plan4["records_seen_min"] == 22
    assert plan4["records_seen_max"] == 25
    assert plan4["records_seen_exact"] is False
    assert plan4["partial_epoch_fraction"] == pytest.approx(4 / 21)
    # Cas Ylan : 21/4, --steps 5 -> 17 ou 20 selon la graine.
    plan5 = v6_run.plan_training(21, 4, 1, 0, 112, 400,
                                 steps_override=5)
    assert (plan5["records_seen_min"],
            plan5["records_seen_max"]) == (17, 20)
    # Époques complètes : borne exacte.
    assert plan["records_seen_exact"] is True
    assert plan["records_seen_min"] == plan["records_seen_max"] == 63


def test_resume_mode_explicit_phase_by_default():
    parser = v6_run.build_parser()
    # Parcours documenté : reprise checkpoint v5 -> pool v6 = phase.
    args = parser.parse_args([])
    assert args.resume_mode is None
    assert v6_run.resolve_resume_mode(
        args, v6_run.resolve_resume(args)) == "phase"
    # Sans reprise : exact (sans objet), jamais phase implicite.
    fresh = parser.parse_args(["--fresh"])
    assert v6_run.resolve_resume_mode(
        fresh, v6_run.resolve_resume(fresh)) == "exact"
    # Mode explicite honoré tel quel, exact non affaibli.
    for mode in ("exact", "extend", "phase"):
        parsed = parser.parse_args(["--resume-mode", mode])
        v6_run.validate_args(parsed)
        assert v6_run.resolve_resume_mode(parsed, "/tmp/x") == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["--resume-mode", "approx"])
    bad = parser.parse_args([])
    bad.resume_mode = "approx"
    with pytest.raises(ValueError):
        v6_run.validate_args(bad)
    with pytest.raises(ValueError):
        v6_run.resolve_resume_mode(bad, "/tmp/x")


def test_eval_filter_always_pinned_even_skip_eval(tmp_path):
    from shion_data.synthetic import (assert_pinned_eval_source,
                                     load_eval_digests)
    # --skip-eval / fichier public absent : empreintes commitées.
    source = v6_run.resolve_eval_filter_source(
        str(tmp_path / "absent" / "tasks_public.jsonl"))
    assert source == v6_run.DEFAULT_EVAL_DIGESTS
    assert_pinned_eval_source(source)
    prompt_hashes, _output_hashes, n_eval = load_eval_digests(source)
    assert n_eval == 200 and len(prompt_hashes) == 200
    # Fichier public tronqué (1 tâche) : source choisie mais refusée
    # par le contrôle épinglé, jamais un filtre partiel silencieux.
    truncated = tmp_path / "tasks_public.jsonl"
    truncated.write_text('{"id": "x"}\n', encoding="utf-8")
    assert v6_run.resolve_eval_filter_source(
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


def test_checkpoint_merges_sha_real_training_state_format(tmp_path):
    # Complément Ylan (issue #1 7851342779) : vrai training_state.npz
    # BPE écrit par train(), pas une sentinelle plate. Le SHA est sous
    # meta["config"], absent de la racine ; le précontrôle v6 doit le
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
    cfg = replace(NANO, name="shion-nano-bpe-v6-test", d_model=48,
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
    assert v6_run.checkpoint_merges_sha256(meta) == \
        bpe.merges_sha256()
    # BPE différent : refusé par la comparaison du précontrôle.
    other = ByteBPE.train(["autre texte sans rapport " * 20],
                          vocab_size=300)
    assert v6_run.checkpoint_merges_sha256(meta) != \
        other.merges_sha256()
    # Désaccord config vs racine : refusé, jamais tranché en silence.
    conflict = dict(meta, tokenizer_merges_sha256="0" * 64)
    with pytest.raises(ValueError):
        v6_run.checkpoint_merges_sha256(conflict)
    assert v6_run.checkpoint_merges_sha256({}) is None


def _fake_loaded_harness(monkeypatch, root, marker):
    """Charge de faux modules eval_v7.* depuis ``root`` (copie
    modifiée) et les installe dans sys.modules, comme un import
    réel depuis un autre chemin que le checkout annoncé."""
    import hashlib as _hashlib
    import importlib.util
    import sys as _sys
    (root / "eval_v7").mkdir(parents=True, exist_ok=True)
    loaded = {}
    for name in v6_run.EXPECTED_HARNESS_MODULES:
        leaf = name.rsplit(".", 1)[1]
        path = root / "eval_v7" / (leaf + ".py")
        path.write_text("# %s %s\n" % (leaf, marker),
                        encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(_sys.modules, name, module)
        loaded[name] = _hashlib.sha256(
            path.read_bytes()).hexdigest()
    return loaded


def test_harness_identity_binds_imported_modules(tmp_path,
                                                  monkeypatch):
    # Revue Ylan PR #11 : la provenance suit les modules importés,
    # pas le checkout annoncé. Le répertoire déclaré contient un
    # harnais, mais l'import vient d'une copie modifiée ailleurs :
    # l'identité doit rapporter la copie et l'écart, pas le déclaré.
    declared = tmp_path / "declared"
    (declared / "eval_v7").mkdir(parents=True)
    for leaf in ("harness", "constrained", "generator"):
        (declared / "eval_v7" / (leaf + ".py")).write_text(
            "# déclaré\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    expected = _fake_loaded_harness(monkeypatch, elsewhere, "modifié")
    identity = v6_run.harness_identity(str(declared))
    assert identity["bench_tasks_commit"] == v6_run.BENCH_COMMIT
    assert identity["loaded_matches_declared_dir"] is False
    assert identity["missing_modules"] == []
    by_name = {e["name"]: e for e in identity["loaded_modules"]}
    for name, sha in expected.items():
        assert by_name[name]["sha256"] == sha
        assert by_name[name]["file"].startswith(str(elsewhere))
        assert by_name[name]["in_declared_harness_dir"] is False
    assert len(identity["harness_files_sha256"]) == 64
    # Même répertoire déclaré, modules importés depuis lui : accord.
    _fake_loaded_harness(monkeypatch, declared, "déclaré")
    identity2 = v6_run.harness_identity(str(declared))
    assert identity2["loaded_matches_declared_dir"] is True
    assert identity2["harness_files_sha256"] != \
        identity["harness_files_sha256"]


def test_harness_identity_no_loaded_module_invents_nothing(
        tmp_path, monkeypatch):
    # Aucun module harnais chargé : aucune empreinte fabriquée par
    # scan du répertoire, écart explicite.
    import sys as _sys
    for name in v6_run.EXPECTED_HARNESS_MODULES:
        monkeypatch.delitem(_sys.modules, name, raising=False)
    declared = tmp_path / "declared"
    (declared / "eval_v7").mkdir(parents=True)
    (declared / "eval_v7" / "harness.py").write_text(
        "# présent mais non importé\n", encoding="utf-8")
    identity = v6_run.harness_identity(str(declared))
    assert identity["loaded_modules"] == []
    assert identity["harness_files_sha256"] is None
    assert identity["harness_git_head"] is None
    assert identity["loaded_matches_declared_dir"] is False
    assert identity["missing_modules"] == list(
        v6_run.EXPECTED_HARNESS_MODULES)


def test_assert_harness_matches_declared_refuses_elsewhere(
        tmp_path, monkeypatch):
    # Revue Ylan PR #11 (6420248833) : identité vérifiée juste après
    # import, fail-closed. Modules chargés depuis un autre chemin que
    # le checkout demandé -> refus explicite nommant les deux chemins,
    # aucun rapport comparable.
    declared = tmp_path / "declared"
    (declared / "eval_v7").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    _fake_loaded_harness(monkeypatch, elsewhere, "modifié")
    with pytest.raises(RuntimeError) as excinfo:
        v6_run.assert_harness_matches_declared(str(declared))
    message = str(excinfo.value)
    assert str(declared) in message
    assert str(elsewhere) in message
    assert "refus" in message


def test_assert_harness_matches_declared_accepts_conforming(
        tmp_path, monkeypatch):
    # Import conforme au checkout demandé -> accepté, identité
    # vérifiée retournée pour réutilisation dans le rapport.
    declared = tmp_path / "declared"
    _fake_loaded_harness(monkeypatch, declared, "déclaré")
    identity = v6_run.assert_harness_matches_declared(str(declared))
    assert identity["loaded_matches_declared_dir"] is True
    assert identity["missing_modules"] == []
    assert all(e["in_declared_harness_dir"]
               for e in identity["loaded_modules"])


def test_assert_harness_matches_declared_refuses_missing(
        tmp_path, monkeypatch):
    # Aucun module chargé (import contourné/partiel) -> refus aussi :
    # pas d'identité, pas de rapport comparable.
    import sys as _sys
    for name in v6_run.EXPECTED_HARNESS_MODULES:
        monkeypatch.delitem(_sys.modules, name, raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        v6_run.assert_harness_matches_declared(str(tmp_path))
    assert "eval_v7.harness" in str(excinfo.value)
