"""Tests du harnais v4 (shion_data/v4_run.py) sur faux enregistrements.

Couvre, sans modèle ni générateurs réels : défauts CLI (v3 24 000 +
v4 18 000, reprise PR #8 / --fresh), combinaison des splits
group-aware (namespace des groupes v3/v4, mélange déterministe par
groupe entier, aucun chevauchement train/val), dédup croisée par
groupe, comptabilité jetons supervisés / époques, sélection sweep
stratifiée, sous-ensemble d'éval 40, taxonomie d'échecs vs PR #8 et
rendu markdown. Le module testé est stdlib-only à l'import.
"""
import math

import pytest

from shion_data import v4_run


def _record(rid, version="v3", category="cat_a", group=None,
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


def _grouped(prefix, version, n_groups=4, size=2, category="cat_a", group_offset=0):
    records = []
    for g in range(n_groups):
        for v in range(size):
            records.append(_record(
                "%s-%d-%d" % (prefix, g, v), version=version,
                category=category, group="cg-%06d" % (g + 1 + group_offset)))
    return records


# ---------------------------------------------------------------------------
# CLI / reprise
# ---------------------------------------------------------------------------

def test_cli_defaults_combined_v3_v4_and_resume():
    args = v4_run.build_parser().parse_args([])
    assert args.v3_count == 24000
    assert args.v4_count == 18000
    assert args.epochs == 1.0 and args.steps == 0
    assert args.batch_size == 4 and args.grad_accum == 2
    assert args.eval_per_category == 8  # 40 tâches sur 5 catégories
    assert args.merges.endswith(
        "shion_data/data/bpe_merges_synthetic.json")
    assert v4_run.resolve_resume(args) == v4_run.DEFAULT_RESUME
    assert "track-b-conditioning-micro-phase2" in \
        v4_run.DEFAULT_RESUME


def test_fresh_and_explicit_resume():
    parser = v4_run.build_parser()
    assert v4_run.resolve_resume(parser.parse_args(["--fresh"])) is None
    assert v4_run.resolve_resume(
        parser.parse_args(["--resume", ""])) is None
    assert v4_run.resolve_resume(
        parser.parse_args(["--resume", "/tmp/x/training_state.npz"])
    ) == "/tmp/x/training_state.npz"


def test_validate_args_rejects_bad_combinations():
    parser = v4_run.build_parser()
    for argv in (["--v3-count", "0", "--v4-count", "0"],
                 ["--epochs", "0"],
                 ["--val-fraction", "1.0"],
                 ["--min-lr-ratio", "2"],
                 ["--eval-per-category", "0"]):
        with pytest.raises(ValueError):
            v4_run.validate_args(parser.parse_args(argv))
    # --steps explicite rend --epochs 0 licite.
    v4_run.validate_args(parser.parse_args(
        ["--epochs", "0", "--steps", "10"]))


# ---------------------------------------------------------------------------
# Combinaison / split
# ---------------------------------------------------------------------------

def test_combine_splits_namespaces_groups_and_shuffles():
    # Même id de groupe cg-000001 des deux côtés : sans namespace,
    # les deux groupes fusionneraient.
    v3_train = _grouped("v3tr", "v3", n_groups=6)
    v3_val = _grouped("v3va", "v3", n_groups=2, group_offset=100)
    v4_train = _grouped("v4tr", "v4", n_groups=5)
    v4_val = _grouped("v4va", "v4", n_groups=2, group_offset=100)
    train, val = v4_run.combine_splits(
        v3_train, v3_val, v4_train, v4_val, seed=7)
    assert len(train) == 22 and len(val) == 8
    assert {r["dataset_version"] for r in train} == {"v3", "v4"}
    groups = {r["contrast_group"] for r in train + val}
    assert "v3:cg-000001" in groups and "v4:cg-000001" in groups
    assert all(r["contrast_group_original"].startswith("cg-")
               for r in train + val)
    # Aucun groupe ni id à cheval ; variantes voisines après mélange.
    v4_run.assert_groups_intact(train, val)
    for records in (train, val):
        seen = {}
        for i, record in enumerate(records):
            seen.setdefault(record["contrast_group"], []).append(i)
        for positions in seen.values():
            assert positions == list(range(positions[0],
                                           positions[0]
                                           + len(positions)))
    # Déterminisme à graine égale, ordre différent à graine autre.
    train2, val2 = v4_run.combine_splits(
        v3_train, v3_val, v4_train, v4_val, seed=7)
    assert [r["id"] for r in train] == [r["id"] for r in train2]
    assert [r["id"] for r in val] == [r["id"] for r in val2]
    train3, _ = v4_run.combine_splits(
        v3_train, v3_val, v4_train, v4_val, seed=8)
    assert {r["id"] for r in train} == {r["id"] for r in train3}
    assert [r["id"] for r in train] != [r["id"] for r in train3]
    # Les originaux ne sont pas mutés.
    assert v3_train[0]["contrast_group"] == "cg-000001"
    assert "dataset_version" not in v3_train[0]


def test_assert_groups_intact_detects_overlap():
    train = [_record("a", group="v3:cg-000001")]
    val = [_record("b", group="v3:cg-000001")]
    with pytest.raises(ValueError):
        v4_run.assert_groups_intact(train, val)


def test_cross_version_dedup_drops_whole_group():
    v3 = [_record("v3-1", prompt_hash="shared"),
          _record("v3-2", prompt_hash="only-v3")]
    v4_group = [
        _record("v4-1", version="v4", group="cg-000001",
                prompt_hash="shared"),
        _record("v4-2", version="v4", group="cg-000001",
                prompt_hash="unique-but-grouped"),
    ]
    v4 = v4_group + [_record("v4-3", version="v4",
                             prompt_hash="only-v4")]
    kept, stats = v4_run.drop_cross_version_prompt_duplicates(v3, v4)
    # La variante unique du groupe touché part aussi : pas de paire
    # contrastive cassée.
    assert [r["id"] for r in kept] == ["v4-3"]
    assert stats["dropped_records"] == 2
    assert stats["dropped_groups"] == 1
    assert stats["kept_records"] == 1


# ---------------------------------------------------------------------------
# Comptabilité
# ---------------------------------------------------------------------------

def _fake_encode(text):
    # 1 jeton par mot, déterministe : les comptes sont calculables.
    return list(range(len(text.split())))


def test_token_accounting_exact_and_skips_too_long():
    records = [
        # prompt: BOS + "Q: a b\nR:" (3 mots) = 4
        # complétion: " x y\n\n" (2 mots) + EOS = 3 ; needed = 6
        _record("r1", version="v3", user="a b", assistant="x y"),
        # prompt: BOS + 2 = 3 ; complétion: 1 + EOS = 2 ; needed = 4
        _record("r2", version="v4", user="a", assistant="x"),
        # trop long pour seq_len=6
        _record("r3", version="v4", user="a b c d e f g h",
                assistant="x y z"),
    ]
    for record in records:
        record["dataset_version"] = record["generator_version"]
    stats = v4_run.token_accounting(records, _fake_encode, seq_len=7)
    assert stats["records"] == 3
    assert stats["kept"] == 2 and stats["skipped_too_long"] == 1
    assert stats["supervised_tokens_kept"] == 5
    assert stats["prompt_tokens_kept"] == 9
    assert stats["real_tokens_kept"] == 12
    assert stats["max_seq_len_needed"] > 7
    assert stats["by_version"]["v3"]["supervised_tokens_kept"] == 3
    assert stats["by_version"]["v4"]["skipped_too_long"] == 1


def test_plan_training_epochs_and_steps_override():
    plan = v4_run.plan_training(
        kept_train_records=37800, batch_size=4, grad_accum=2,
        epochs=1.0, seq_len=384,
        supervised_tokens_per_epoch=2_700_000)
    assert plan["micro_steps"] == 9450
    assert plan["optimizer_steps"] == 4725
    assert plan["records_seen"] == 37800
    assert plan["epochs_seen"] == 1.0
    assert plan["effective_batch_records"] == 8
    assert plan["supervised_tokens_seen_expected"] == 2_700_000
    assert plan["expected_unique_fraction"] == pytest.approx(
        1.0 - math.exp(-1.0))

    plan2 = v4_run.plan_training(
        kept_train_records=100, batch_size=4, grad_accum=2,
        epochs=1.0, seq_len=128, supervised_tokens_per_epoch=700,
        steps_override=1500)
    assert plan2["source"] == "steps_override"
    assert plan2["records_seen"] == 6000
    assert plan2["epochs_seen"] == 60.0
    with pytest.raises(ValueError):
        v4_run.plan_training(0, 4, 2, 1.0, 128, 0)


def test_actual_accounting_reconciles_summary():
    plan = v4_run.plan_training(100, 4, 2, 1.0, 128, 700)
    actual = v4_run.actual_accounting({
        "jetons_supervises_vus": 735.0,
        "jetons_supervises_train": 700.0,
        "jetons_vus": 5000.0,
        "perte_validation_initiale": 0.74,
        "perte_validation_finale": 0.42,
    }, plan)
    assert actual["supervised_tokens_seen_actual"] == 735.0
    assert actual["supervised_tokens_seen_ratio_actual_over_expected"] \
        == pytest.approx(735.0 / 700.0)
    assert actual["val_loss_final"] == 0.42
    # Clé absente = None, jamais inventée.
    assert actual["records_ignored_train"] is None


# ---------------------------------------------------------------------------
# Sweep / éval / taxonomie
# ---------------------------------------------------------------------------

def test_select_sweep_examples_stratified_by_version_category():
    val = []
    for version in ("v3", "v4"):
        for category in ("cat_a", "cat_b"):
            for i in range(20):
                record = _record("%s-%s-%d" % (version, category, i),
                                 version=version, category=category)
                record["dataset_version"] = version
                val.append(record)
    selected = v4_run.select_sweep_examples(val, 16)
    assert len(selected) == 16
    counts = v4_run.counts_by(selected, "dataset_version", "category")
    assert counts == {"v3/cat_a": 4, "v3/cat_b": 4,
                      "v4/cat_a": 4, "v4/cat_b": 4}
    assert v4_run.select_sweep_examples(val, 0) == []
    assert len(v4_run.select_sweep_examples(val, 1000)) == len(val)


def test_stratified_eval_subset_is_40():
    tasks = [{"id": "%s-%d" % (cat, i), "category": cat}
             for cat in ("a", "b", "c", "d", "e") for i in range(20)]
    subset = v4_run.stratified_eval_subset(tasks, 8)
    assert len(subset) == 40
    assert v4_run.counts_by(subset, "category") == {
        cat: 8 for cat in "abcde"}


def _detail(category, raw, system=None, repair=False):
    return {"id": category, "category": category,
            "repair_attempted": repair, "raw": raw,
            "system": system if system is not None else raw}


def test_failure_taxonomy_and_pr8_comparison():
    ok = {"parse": True, "run": True, "vm_faithful": True,
          "passed": True, "output_match": True,
          "fully_verified": True}
    wrong = {"parse": True, "run": True, "vm_faithful": False}
    run_fail = {"parse": True, "run": False, "vm_faithful": False}
    parse_fail = {"parse": False, "run": False, "vm_faithful": False}
    details = [
        _detail("diagnostics", ok),
        _detail("diagnostics", wrong),
        _detail("diagnostics", run_fail),
        _detail("diagnostics", parse_fail, system=wrong, repair=True),
        _detail("ordered_traces", parse_fail, system=parse_fail,
                repair=True),
    ]
    taxonomy = v4_run.failure_taxonomy(details)
    assert taxonomy["raw"] == {"vm_faithful": 1, "parse_fail": 2,
                               "run_fail_after_parse": 1,
                               "run_ok_not_vm_faithful": 1}
    assert taxonomy["repair"] == {
        "attempted": 2, "parse_recovered": 1, "still_parse_fail": 1,
        "system_vm_faithful_after_repair": 0}
    assert taxonomy["by_category"]["diagnostics"]["n"] == 4

    eval_report = {
        "raw": v4_run.summarize_eval(
            [({"category": d["category"]}, d["raw"]) for d in details]),
        "system_repair": v4_run.summarize_eval(
            [({"category": d["category"]}, d["system"])
             for d in details]),
        "repair_attempts": 2,
    }
    assert eval_report["raw"]["parse"] == 3
    assert eval_report["raw"]["run"] == 2
    assert eval_report["raw"]["vm_faithful"] == 1
    comparison = v4_run.compare_to_pr8(eval_report)
    assert comparison["raw_vm_faithful_delta"] == 1  # PR #8 : 0
    assert comparison["raw_parse_delta"] == 3 - 35
    assert comparison["by_category"]["diagnostics"][
        "vm_faithful_delta_vs_pr8"] == 1
    assert "decoding" in comparison["caveat"]


def test_render_markdown_contains_tables_and_verbatim_sample():
    report = {
        "config": {"resume_resolved": "/x/training_state.npz",
                   "merges": "merges.json", "out": "/out",
                   "lr": 3e-4, "warmup_steps": 100,
                   "min_lr_ratio": 0.1},
        "phases": {
            "dataset": {
                "v3": {"generated": 24000, "after_cross_dedup": 24000,
                       "train_records": 21600, "val_records": 2400},
                "v4": {"generated": 18000, "after_cross_dedup": 17998,
                       "train_records": 16198, "val_records": 1800},
                "combined": {"train_records": 37798,
                             "val_records": 4200},
                "eval_overlap_combined": {
                    "prompt_overlap": 0,
                    "expected_output_overlap": 0},
                "cross_dedup": {"dropped_records": 2},
            },
            "accounting": {
                "train_tokens": {"kept": 37798,
                                 "skipped_too_long": 0,
                                 "max_seq_len_needed": 360,
                                 "supervised_tokens_kept": 2700000},
                "plan": v4_run.plan_training(
                    37798, 4, 2, 1.0, 384, 2700000),
                "actual": {},
            },
            "decoding_sweep": {
                "examples": 48, "chosen_label": "greedy rep=1.1",
                "results": [{"label": "greedy rep=1.1", "faithful": 2,
                             "parse": 47, "n": 48,
                             "mean_repetition": 0.01}],
            },
        },
        "eval": {
            "subset_n": 40,
            "raw": {"n": 40, "parse": 36, "run": 31,
                    "vm_faithful": 1,
                    "by_category": {"diagnostics": {
                        "n": 8, "parse": 7, "run": 6,
                        "vm_faithful": 1}}},
            "system_repair": {"n": 40, "parse": 40, "run": 35,
                              "vm_faithful": 1,
                              "by_category": {"diagnostics": {
                                  "n": 8, "parse": 8, "run": 7,
                                  "vm_faithful": 1}}},
            "taxonomy": {"raw": {"vm_faithful": 1},
                         "repair": {"attempted": 4,
                                    "parse_recovered": 4,
                                    "still_parse_fail": 0}},
            "pr8_comparison": {"raw_parse_delta": 1,
                               "raw_run_delta": 1,
                               "raw_vm_faithful_delta": 1,
                               "system_parse_delta": 0,
                               "repair_attempts_delta": -1,
                               "caveat": "caveat text"},
        },
        "samples": [{"prompt": "affiche 1", "response": "```uvi\n"
                      "@UVI\n```"}],
        "total_seconds": 12.3,
    }
    md = v4_run.render_markdown(report)
    assert "| v3 | 24000 |" in md
    assert "**37798**" in md
    assert "greedy rep=1.1" in md
    assert "| **Total** | **36/40** | **31/40** | **1/40** |" in md
    assert "Vs PR #8" in md and "`vm_faithful` +1" in md
    assert "```uvi\n@UVI\n```" in md  # verbatim, fence externe ````


def test_epoch_sampling_covers_every_record_each_epoch():
    # Priorité Axel : plusieurs époques complètes, tout le dataset vu
    # à chaque époque (contrastifs inclus), pas de tirage avec remise.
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
    # 15 lots de 4 = 60 tirages = 3 époques exactes de 20.
    assert sorted(seen) == sorted(list(range(n)) * 3)
