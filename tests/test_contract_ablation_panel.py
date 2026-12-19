import json
import os

from shion_data.contract_ablation_panel import (
    generate_panel, manifest_sha256, normalized_signature,
    panel_manifest)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.instruction_scaffold import extract_scaffold

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "contract_ablation_panel_manifest.json")


def _panel():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return generate_panel(ph, oh), (ph, oh)


def test_panel_shape_and_name_only_pairs():
    records, _ = _panel()
    assert len(records) == 48
    pairs = {}
    for r in records:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], []).append(r)
    assert len(pairs) == 12
    for pair in pairs.values():
        assert len(pair) == 2
        a, b = (p["messages"][1]["content"] for p in pair)
        na = extract_scaffold(a)["defs"][0]["name"]
        nb = extract_scaffold(b)["defs"][0]["name"]
        assert na != nb
        assert a.replace(na, "X") == b.replace(nb, "X")
        assert pair[0]["expected_output"] == \
            pair[1]["expected_output"]


def test_disjoint_v10_normalized():
    records, (ph, oh) = _panel()
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in v10}
    # Les paires nom-seul partagent une signature entre elles,
    # mais aucune avec le panel v10.
    assert not (mine & theirs)


def test_manifest_anchor_committed():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
