"""Régressions Ylan PR #12 (6422425005) : garde-fous PR #11 portés.

1. Fichier d'éval manquant -> empreintes commitées, jamais de filtre
   vide ; source absente/non épinglée refusée.
2. Mauvais banc importé -> refus fail-closed, pas d'étiquette corrigée.
"""
import json
import os
import sys
import types

import pytest

from shion_data import eval_guardrails as g


def test_missing_eval_file_falls_back_to_committed_digests(tmp_path):
    source = g.resolve_eval_filter_source(
        str(tmp_path / "absent" / "tasks_public.jsonl"))
    assert source == g.DEFAULT_EVAL_DIGESTS
    prompt, output, n = g.load_pinned_eval_filter(source)
    assert n == 200 and len(prompt) == 200 and output


def test_absent_and_unpinned_sources_refused(tmp_path):
    with pytest.raises(ValueError):
        g.load_pinned_eval_filter(str(tmp_path / "nope.json"))
    bad = tmp_path / "tasks_public.jsonl"
    bad.write_text('{"prompt_sha256": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        g.load_pinned_eval_filter(str(bad))
    fake = tmp_path / "eval_digests.json"
    fake.write_text(json.dumps({
        "format": "shion-eval-digests-v1",
        "source_file_sha256": "0" * 64, "eval_task_count": 200,
        "prompt_sha256": ["a"] * 200,
        "expected_output_sha256": ["b"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        g.load_pinned_eval_filter(str(fake))


def _fake_modules(monkeypatch, base):
    for name in g.EXPECTED_HARNESS_MODULES:
        mod = types.ModuleType(name)
        mod.__file__ = os.path.join(
            str(base), "eval_v7", name.split(".")[1] + ".py")
        monkeypatch.setitem(sys.modules, name, mod)


def test_wrong_bench_imported_refused(tmp_path, monkeypatch):
    declared = tmp_path / "corrected"
    elsewhere = tmp_path / "frozen"
    for root in (declared, elsewhere):
        (root / "eval_v7").mkdir(parents=True)
        for name in ("harness", "constrained", "generator"):
            (root / "eval_v7" / (name + ".py")).write_text(
                "# stub\n", encoding="utf-8")
    _fake_modules(monkeypatch, elsewhere)  # mauvais banc en cache
    with pytest.raises(RuntimeError, match="harnais importé"):
        g.assert_harness_matches_declared(str(declared), "1f7957a")
    _fake_modules(monkeypatch, declared)
    identity = g.assert_harness_matches_declared(
        str(declared), "1f7957a")
    assert identity["loaded_matches_declared_dir"]
    assert identity["harness_files_sha256"]


def test_no_module_loaded_invents_nothing(tmp_path, monkeypatch):
    for name in g.EXPECTED_HARNESS_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    identity = g.harness_identity(str(tmp_path), "1f7957a")
    assert identity["harness_files_sha256"] is None
    assert not identity["loaded_matches_declared_dir"]
    with pytest.raises(RuntimeError):
        g.assert_harness_matches_declared(str(tmp_path))


def test_amputated_sidecar_refused(tmp_path):
    """Ylan PR #12 : 200 consignes mais 1/178 traces -> refus."""
    data = json.loads(open(g.DEFAULT_EVAL_DIGESTS,
                           encoding="utf-8").read())
    assert len(data["expected_output_sha256"]) == 178
    data["expected_output_sha256"] = \
        data["expected_output_sha256"][:1]
    fake = tmp_path / "eval_digests.json"
    fake.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="non canonique"):
        g.load_pinned_eval_filter(str(fake))
    prompt, output, n = g.load_pinned_eval_filter(
        g.DEFAULT_EVAL_DIGESTS)
    assert (len(prompt), len(output), n) == (200, 178, 200)


def test_plan_partial_lots_bounded():
    """21 exemples, lot 4, 3 époques = 18 lots / 63, pas 16/64."""
    from shion_data.v7_run import plan_training
    plan = plan_training(21, 4, 2, 3, 256, 100)
    assert plan["micro_steps"] == 18
    assert plan["records_seen_min"] == plan["records_seen_max"] == 63
    assert plan["records_seen_exact"]
