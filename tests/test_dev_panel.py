import json
import os
import statistics

from shion_data.dev_gate import manifest_sha256, validate_manifest
from shion_data.dev_panel import (CATEGORIES, generate_panel,
                                  panel_manifest)
from shion_data.eval_guardrails import (load_pinned_eval_filter,
                                        resolve_eval_filter_source)

HERE = os.path.dirname(os.path.abspath(__file__))


def _panel():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return generate_panel(eval_prompt_hashes=ph,
                          eval_output_hashes=oh)


def test_panel_matches_committed_anchor():
    records, stats = _panel()
    manifest = panel_manifest(records)
    validate_manifest(manifest)
    anchor = json.load(open(os.path.join(
        HERE, "..", "shion_data", "data",
        "dev_panel_v10_manifest.json"), encoding="utf-8"))
    assert manifest == anchor["manifest"]
    assert manifest_sha256(manifest) == anchor["manifest_sha256"]
    assert stats["verification_rejects"] == 0
    assert len(records) == 90


def test_panel_long_composed_no_frozen_families():
    records, _ = _panel()
    lens = [len(r["messages"][1]["content"]) for r in records]
    assert statistics.median(lens) >= 300
    families = {r["generator_family"] for r in records}
    assert families == {"dev-v10/%s" % c for c in CATEGORIES}
    assert sum(1 for r in records
               if r["imposed_name_applicable"]) >= 10
    assert len({r["contrast_group"] for r in records}) == 90
