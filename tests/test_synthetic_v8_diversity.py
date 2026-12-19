"""Lot diversité v8 : structures de contrôle, dev réservé, disjonction."""
from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                        resolve_eval_filter_source)
from shion_data.synthetic_v8_diversity import (CATEGORIES, DEV_SEED,
                                               generate_dataset)


def _filter():
    return load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))


def test_diversity_records_verified_and_disjoint():
    ph, oh, _ = _filter()
    records, stats = generate_dataset(
        120, eval_prompt_hashes=ph, eval_output_hashes=oh)
    assert stats["verification_rejects"] == 0
    assert {r["category"] for r in records} == set(CATEGORIES)
    assert not ({r["prompt_sha256"] for r in records} & ph)
    assert not ({r["expected_output_sha256"] for r in records} & oh)
    for r in records:
        code = r["messages"][2]["content"]
        assert any(k in code for k in ("%%", "%", "~"))


def test_dev_registers_reserved_and_disjoint_from_train():
    ph, oh, _ = _filter()
    train, _ = generate_dataset(
        120, eval_prompt_hashes=ph, eval_output_hashes=oh)
    dev, stats = generate_dataset(
        60, seed=DEV_SEED, dev=True, eval_prompt_hashes=ph,
        eval_output_hashes=oh,
        exclude_prompt_hashes={r["prompt_sha256"] for r in train})
    assert {r["subcategory"] for r in dev} <= {"formal_dev",
                                               "story_dev"}
    assert not ({r["subcategory"] for r in train} &
                {"formal_dev", "story_dev"})
    assert not ({r["prompt_sha256"] for r in dev} &
                {r["prompt_sha256"] for r in train})


def test_train_dev_separation_code_group_id():
    """Ylan PR #12 : 0 collision ID/code/groupe train-dev."""
    from shion_data.synthetic_v8_diversity import separation_report
    ph, oh, _ = _filter()
    dev, _ = generate_dataset(60, seed=DEV_SEED, dev=True,
                              eval_prompt_hashes=ph,
                              eval_output_hashes=oh)
    dev120, _ = generate_dataset(120, seed=DEV_SEED, dev=True,
                                 eval_prompt_hashes=ph,
                                 eval_output_hashes=oh)
    guard = dev + dev120
    train, _ = generate_dataset(
        360, eval_prompt_hashes=ph, eval_output_hashes=oh,
        exclude_prompt_hashes={r["prompt_sha256"] for r in guard},
        exclude_code_hashes={r["code_sha256"] for r in guard},
        exclude_groups={r["contrast_group"] for r in guard})
    for report in (separation_report(train, dev),
                   separation_report(train, dev120)):
        assert report["id_collisions"] == 0
        assert report["prompt_collisions"] == 0
        assert report["code_collisions"] == 0
        assert report["group_collisions"] == 0
    assert all(r["id"].startswith("v8dev-") for r in dev)
    assert all(r["id"].startswith("v8div-") for r in train)


def test_ast_structure_not_substring():
    """Un `! "%%"` et un modulo ne sont pas des boucles."""
    from shion_data.synthetic_v8_diversity import (
        ast_constructs, structural_compliance)
    header = "@UVI\n@SYNTAX INDENT\n"
    assert not structural_compliance(
        "while_count", header + '! "%%"\n')
    assert not structural_compliance(
        "repeat_accumulate", header + "x = 7 % 2\n! x\n")
    assert structural_compliance(
        "while_count",
        header + "x = 0\n%% x < 3 ->\n    ! x\n    x = x + 1\n")
    # Condition hors boucle ne suffit pas pour loop_filter.
    assert not structural_compliance(
        "loop_filter",
        header + "x = 2\n~ x % 2 == 0 ->\n    ! x\n")
    assert ast_constructs(header + "x = 1\n")["loop"] is False


def test_generation_attempts_capped():
    import pytest
    ph, oh, _ = _filter()
    with pytest.raises(RuntimeError, match="épuisée"):
        generate_dataset(
            60, eval_prompt_hashes=ph, eval_output_hashes=oh,
            exclude_groups={"v8div-group/%s/x" % c for c in CATEGORIES},
            max_attempts_per_category=5)
