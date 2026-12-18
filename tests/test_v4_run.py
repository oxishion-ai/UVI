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
    # Échantillonnage par époques sans remise : 1 époque complète =
    # chaque enregistrement vu exactement une fois.
    assert plan["complete_epochs"] == 1
    assert plan["partial_epoch_fraction"] == 0
    assert plan["expected_unique_records"] == 37800
    assert plan["expected_unique_fraction"] == 1.0
    assert "without replacement" in plan["sampling"]

    plan2 = v4_run.plan_training(
        kept_train_records=100, batch_size=4, grad_accum=2,
        epochs=1.0, seq_len=128, supervised_tokens_per_epoch=700,
        steps_override=1500)
    assert plan2["source"] == "steps_override"
    assert plan2["records_seen"] == 6000
    assert plan2["epochs_seen"] == 60.0
    with pytest.raises(ValueError):
        v4_run.plan_training(0, 4, 2, 1.0, 128, 0)


def test_plan_training_partial_final_lot_per_epoch():
    # Cas Ylan (revue PR #9) : 21 exemples, batch 4, 3 époques.
    # Chaque époque = 6 micro-lots (5 pleins + 1 de 1), donc 18 lots
    # et 63 enregistrements, pas 16 lots / 64 tirages avec remise.
    plan = v4_run.plan_training(21, 4, 3, 3, 112, 400)
    assert plan["micro_steps_per_epoch"] == 6
    assert plan["last_lot_size"] == 1
    assert plan["micro_steps"] == 18
    assert plan["records_seen"] == 63
    assert plan["epochs_seen"] == 3.0
    assert plan["complete_epochs"] == 3
    assert plan["partial_epoch_fraction"] == 0
    # Début d'époque : distingué des passages complets.
    plan2 = v4_run.plan_training(21, 4, 3, 1.5, 112, 400)
    assert plan2["complete_epochs"] == 1
    assert plan2["partial_epoch_fraction"] == pytest.approx(0.5)
    assert plan2["micro_steps"] == 6 + 3  # 11 records -> 3 lots
    # Bucketing : le lot de 1 peut tomber parmi les 3 lots traversés,
    # compte réel borné 21+9 .. 21+12, pas 32 annoncé comme réalisé.
    assert plan2["records_seen_min"] == 21 + 9
    assert plan2["records_seen_max"] == 21 + 12
    assert plan2["records_seen_exact"] is False
    # steps_override : le lot partiel borne les enregistrements vus.
    plan3 = v4_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=6)
    assert plan3["records_seen"] == 21
    assert plan3["complete_epochs"] == 1
    plan4 = v4_run.plan_training(21, 4, 3, 0, 112, 400,
                                 steps_override=7)
    assert plan4["records_seen"] == 25  # borne max (compat)
    assert plan4["records_seen_min"] == 22
    assert plan4["records_seen_max"] == 25
    assert plan4["records_seen_exact"] is False
    assert plan4["partial_epoch_fraction"] == pytest.approx(4 / 21)
    # Cas Ylan : 21/4, --steps 5 -> 17 ou 20 selon la graine.
    plan5 = v4_run.plan_training(21, 4, 1, 0, 112, 400,
                                 steps_override=5)
    assert (plan5["records_seen_min"],
            plan5["records_seen_max"]) == (17, 20)
    # Époques complètes : borne exacte.
    assert plan["records_seen_exact"] is True
    assert plan["records_seen_min"] == plan["records_seen_max"] == 63


def test_resume_mode_explicit_phase_by_default():
    parser = v4_run.build_parser()
    # Parcours documenté : reprise PR #8 -> nouveau pool/mode = phase.
    args = parser.parse_args([])
    assert args.resume_mode is None
    assert v4_run.resolve_resume_mode(
        args, v4_run.resolve_resume(args)) == "phase"
    # Sans reprise : exact (sans objet), jamais phase implicite.
    fresh = parser.parse_args(["--fresh"])
    assert v4_run.resolve_resume_mode(
        fresh, v4_run.resolve_resume(fresh)) == "exact"
    # Mode explicite honoré tel quel, exact non affaibli.
    for mode in ("exact", "extend", "phase"):
        parsed = parser.parse_args(["--resume-mode", mode])
        v4_run.validate_args(parsed)
        assert v4_run.resolve_resume_mode(parsed, "/tmp/x") == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["--resume-mode", "approx"])
    bad = parser.parse_args([])
    bad.resume_mode = "approx"
    with pytest.raises(ValueError):
        v4_run.validate_args(bad)
    with pytest.raises(ValueError):
        v4_run.resolve_resume_mode(bad, "/tmp/x")


def test_eval_filter_always_pinned_even_skip_eval(tmp_path):
    from shion_data.synthetic import (assert_pinned_eval_source,
                                     load_eval_digests)
    # --skip-eval / fichier public absent : empreintes commitées.
    source = v4_run.resolve_eval_filter_source(
        str(tmp_path / "absent" / "tasks_public.jsonl"))
    assert source == v4_run.DEFAULT_EVAL_DIGESTS
    assert_pinned_eval_source(source)
    prompt_hashes, _output_hashes, n_eval = load_eval_digests(source)
    assert n_eval == 200 and len(prompt_hashes) == 200
    # Fichier public tronqué (1 tâche) : source choisie mais refusée
    # par le contrôle épinglé, jamais un filtre partiel silencieux.
    truncated = tmp_path / "tasks_public.jsonl"
    truncated.write_text('{"id": "x"}\n', encoding="utf-8")
    assert v4_run.resolve_eval_filter_source(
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


# --- Reprise exacte par époques (revue Ylan PR #9) ---------------------
# Protocole Ylan : 21 exemples, batch 4 avec bucketing (dont un lot
# de 1), accumulation 3, 15 micro-pas, graine 13, warmup + cosinus,
# coupures réelles après sauvegarde aux pas 3, 6 (frontière d'époque)
# et 7 (milieu d'accumulation). Avant correctif, les trois reprises
# repartaient au premier lot de l'époque initiale (30/30 tableaux
# FP32 et moments Adam divergents) : le parcours d'époque n'était
# pas persisté.

def _epoch_dataset_file(tmp_path, n=21):
    import json as _json
    records = []
    for i in range(n):
        lines = "\n".join("! %d" % (i + j) for j in range(1 + i % 7))
        records.append({
            "id": "epoch-%04d" % i,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user",
                 "content": "Écris un programme qui affiche %d." % i},
                {"role": "assistant",
                 "content": "```uvi\n@UVI\n@SYNTAX INDENT\n%s\n```"
                            % lines}]})
    path = tmp_path / "epoch.jsonl"
    path.write_text("".join(_json.dumps(r) + "\n" for r in records),
                    encoding="utf-8")
    return str(path)


def _epoch_tiny_cfg():
    from dataclasses import replace
    from shion.config import NANO
    return replace(NANO, name="shion-nano-epoch-test", d_model=48,
                   n_layer=2, n_head=4, d_ff=96, window=64,
                   use_rope=True)


def _epoch_kw(dataset):
    return dict(seq_len=128, grad_accum_steps=3, batch_size=4, lr=3e-3,
                seed=13, warmup_steps=2, log_every=15, val_fraction=0.0,
                dataset_jsonl=dataset, completion_only=True,
                completion_length_bucket=True,
                completion_epoch_sampling=True)


def _capture_epoch_states(monkeypatch, tmp_path, cuts, tag=""):
    import shutil
    from shion import train as train_mod
    original = train_mod._save_training_state
    captured = {}

    def capture(path, params, opt, step, config, **kwargs):
        original(path, params, opt, step, config, **kwargs)
        if step in cuts:
            dest = str(tmp_path / ("epoch_state%s_at_%d.npz"
                                   % (tag, step)))
            shutil.copyfile(path, dest)
            captured[step] = dest

    monkeypatch.setattr(train_mod, "_save_training_state", capture)
    return captured


def _assert_epoch_states_bit_equal(path_a, path_b):
    import json as _json

    import numpy as np
    with np.load(path_a) as data:
        a = {k: data[k].copy() for k in data.files}
    with np.load(path_b) as data:
        b = {k: data[k].copy() for k in data.files}
    assert set(a) == set(b)
    for key in a:
        if key == "meta_json":
            # Identité complète : mode d'échantillonnage, split,
            # calendrier LR, RNG et parcours d'époque identiques.
            assert _json.loads(str(a[key][0])) == \
                _json.loads(str(b[key][0]))
        else:
            assert np.array_equal(a[key], b[key]), key


def test_epoch_sampling_coverage_per_epoch_with_partial_lot():
    # Couverture vérifiée PAR époque : 21 exemples, batch 4
    # bucketing -> 6 lots par époque (4+4+4+4+4+1), chaque
    # enregistrement exactement une fois par époque.
    import numpy as np
    from shion.train import iter_completion_batches
    n, width = 21, 12
    ids = np.tile(np.arange(n, dtype=np.int64)[:, None], (1, width))
    targets = ids.copy()
    mask = np.zeros((n, width), dtype=np.float64)
    for i in range(n):
        mask[i, :2 + i % 9] = 1.0
    rng = np.random.default_rng(13)
    batches = [batch_ids for batch_ids, _t, _m in
               iter_completion_batches(
                   (ids, targets, mask), steps=12, rng=rng,
                   batch_size=4, length_bucket=True,
                   epoch_sampling=True)]
    for epoch in range(2):
        lots = batches[epoch * 6:(epoch + 1) * 6]
        assert sorted(len(lot) for lot in lots) == [1, 4, 4, 4, 4, 4]
        seen = [int(v) for lot in lots for v in lot[:, 0]]
        assert sorted(seen) == list(range(n))


def test_exact_resume_epoch_sampling_bit_equal(tmp_path, monkeypatch):
    from shion.train import train
    dataset = _epoch_dataset_file(tmp_path)
    kw = _epoch_kw(dataset)
    captured = _capture_epoch_states(monkeypatch, tmp_path,
                                     cuts=(3, 6, 7))
    full = str(tmp_path / "full")
    train(_epoch_tiny_cfg(), None, full, steps=15, save_every=1, **kw)
    assert set(captured) == {3, 6, 7}
    for cut in (3, 6, 7):
        resumed = str(tmp_path / ("resumed%d" % cut))
        train(_epoch_tiny_cfg(), None, resumed, steps=15 - cut,
              resume_from=captured[cut], resume_mode="exact", **kw)
        _assert_epoch_states_bit_equal(
            full + "/training_state.npz",
            resumed + "/training_state.npz")


def test_extend_epoch_sampling_interrupted_bit_equal(tmp_path,
                                                     monkeypatch):
    # Prolongation par époques interrompue puis continuée en exact :
    # même parcours, même calendrier, bit à bit.
    from shion.train import train
    dataset = _epoch_dataset_file(tmp_path)
    kw = _epoch_kw(dataset)
    captured = _capture_epoch_states(monkeypatch, tmp_path, cuts=(6,))
    train(_epoch_tiny_cfg(), None, str(tmp_path / "base"), steps=15,
          save_every=1, **kw)
    ext_kw = dict(kw, lr=1e-3, warmup_steps=1)
    captured_ext = _capture_epoch_states(monkeypatch, tmp_path,
                                         cuts=(10,), tag="_ext")
    extended = str(tmp_path / "extended")
    train(_epoch_tiny_cfg(), None, extended, steps=9, save_every=1,
          resume_from=captured[6], resume_mode="extend", **ext_kw)
    assert set(captured_ext) == {10}
    resumed = str(tmp_path / "extended_resumed")
    train(_epoch_tiny_cfg(), None, resumed, steps=5,
          resume_from=captured_ext[10], resume_mode="exact", **ext_kw)
    _assert_epoch_states_bit_equal(
        extended + "/training_state.npz",
        resumed + "/training_state.npz")


def test_legacy_v4_epoch_state_refused_exact_extend_phase_ok(
        tmp_path, monkeypatch):
    # État v4 historique : échantillonnage par époques sans parcours
    # persisté ni identité de mode. Exact/extend refusés
    # (fail-closed), transition de phase explicite acceptée, et la
    # phase se reprend ensuite exactement.
    import json as _json

    import numpy as np
    from shion.train import train
    dataset = _epoch_dataset_file(tmp_path)
    kw = _epoch_kw(dataset)
    captured = _capture_epoch_states(monkeypatch, tmp_path, cuts=(6,))
    train(_epoch_tiny_cfg(), None, str(tmp_path / "base"), steps=15,
          save_every=1, **kw)
    with np.load(captured[6]) as data:
        arrays = {k: data[k].copy() for k in data.files}
    meta = _json.loads(str(arrays["meta_json"][0]))
    meta["run"].pop("completion_epoch_sampling", None)
    meta.pop("sampler_state", None)
    arrays["meta_json"] = np.array([_json.dumps(meta)])
    legacy = str(tmp_path / "v4_legacy_state.npz")
    np.savez(legacy, **arrays)
    for mode in ("exact", "extend"):
        with pytest.raises(ValueError):
            train(_epoch_tiny_cfg(), None,
                  str(tmp_path / ("bad_" + mode)), steps=4,
                  resume_from=legacy, resume_mode=mode, **kw)
    # Le mode d'échantillonnage fait partie de l'identité : un état
    # par époques repris sans époques est refusé en exact.
    with pytest.raises(ValueError):
        train(_epoch_tiny_cfg(), None, str(tmp_path / "bad_mode"),
              steps=4, resume_from=captured[6], resume_mode="exact",
              **dict(kw, completion_epoch_sampling=False))
    captured_phase = _capture_epoch_states(monkeypatch, tmp_path,
                                           cuts=(9,), tag="_phase")
    summary = train(_epoch_tiny_cfg(), None, str(tmp_path / "phase"),
                    steps=6, save_every=1, resume_from=legacy,
                    resume_mode="phase", **kw)
    assert summary["completion_epoch_sampling"] == 1.0
    assert summary["pas_total"] == 12.0
    train(_epoch_tiny_cfg(), None, str(tmp_path / "phase_resumed"),
          steps=3, resume_from=captured_phase[9],
          resume_mode="exact", **kw)
    _assert_epoch_states_bit_equal(
        str(tmp_path / "phase" / "training_state.npz"),
        str(tmp_path / "phase_resumed" / "training_state.npz"))


def test_epoch_sampler_state_validation_fail_closed():
    import numpy as np
    from shion.train import CompletionBatchSampler
    n, width = 21, 6
    ids = np.tile(np.arange(n, dtype=np.int64)[:, None], (1, width))
    mask = np.ones((n, width), dtype=np.float64)
    sampler = CompletionBatchSampler((ids, ids.copy(), mask), 4,
                                     length_bucket=True,
                                     epoch_sampling=True)
    rng = np.random.default_rng(13)
    list(sampler.batches(3, rng))
    state = sampler.state_dict()
    assert state["mode"] == "epoch" and state["cursor"] == 3
    # Parcours corrompu (doublon, curseur hors bornes) : refusé.
    bad = dict(state, chunks=[list(c) for c in state["chunks"]])
    bad["chunks"][0][0] = bad["chunks"][1][0]
    with pytest.raises(ValueError):
        sampler.load_state(bad)
    with pytest.raises(ValueError):
        sampler.load_state(dict(state, cursor=99))
    with pytest.raises(ValueError):
        sampler.load_state(None)
    with pytest.raises(ValueError):
        sampler.load_state({})
    # État bucketing avec remise : refusé en mode époques.
    with pytest.raises(ValueError):
        sampler.load_state({"pool": list(range(8)),
                            "order": [0, 1], "cursor": 0})


def test_checkpoint_merges_sha_real_training_state_format(tmp_path):
    # Complément Ylan (issue #1 7851342779) : vrai training_state.npz
    # BPE écrit par train(), pas une sentinelle plate. Le SHA est sous
    # meta["config"], absent de la racine ; le précontrôle v4 doit le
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
    cfg = replace(NANO, name="shion-nano-bpe-v4-test", d_model=48,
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
    assert v4_run.checkpoint_merges_sha256(meta) == \
        bpe.merges_sha256()
    # BPE différent : refusé par la comparaison du précontrôle.
    other = ByteBPE.train(["autre texte sans rapport " * 20],
                          vocab_size=300)
    assert v4_run.checkpoint_merges_sha256(meta) != \
        other.merges_sha256()
    # Désaccord config vs racine : refusé, jamais tranché en silence.
    conflict = dict(meta, tokenizer_merges_sha256="0" * 64)
    with pytest.raises(ValueError):
        v4_run.checkpoint_merges_sha256(conflict)
    assert v4_run.checkpoint_merges_sha256({}) is None
