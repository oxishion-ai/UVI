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
