"""Tests du rescorage v6 (protocole Ylan 7853782208)."""
from shion_data.v6_rescore import aggregate, coverage_tasks


def _result(**kw):
    base = {"category": "composed_instructions", "parse": True,
            "run": True, "output_match": False, "vm_faithful": False,
            "passed": False, "structural_compliance": None,
            "variant_output_match": None, "final_state_checked": 0,
            "final_state_match": None, "state_preserved": None,
            "vm_state_preserved": None}
    base.update(kw)
    return base


def test_aggregate_structural_and_discrepancies():
    results = [
        _result(structural_compliance=False),
        _result(structural_compliance=True, output_match=True,
                vm_faithful=True, passed=True),
        _result(category="state_conservation",
                structural_compliance=False,
                final_state_checked=3, final_state_match=False,
                variant_output_match=False),
        _result(parse=False, run=False),
        _result(run=False),
    ]
    agg = aggregate(results)
    assert agg["totals"]["n"] == 5
    assert agg["totals"]["vm_faithful"] == 1
    assert agg["totals"]["structural_required"] == 3
    assert agg["totals"]["structural_compliant"] == 1
    d = agg["discrepancies"]
    assert d["construct_missing"] == 2
    assert d["output_mismatch_run_ok"] == 2
    assert d["variant_output_mismatch"] == 1
    assert d["state_checked"] == 1
    assert d["state_mismatch"] == 1
    assert d["parse_fail"] == 1
    assert d["run_fail_after_parse"] == 1


def test_coverage_tasks_apart_from_used_ids():
    tasks = [{"id": "%s-%d" % (cat, i), "category": cat}
             for cat in ("a_cat", "b_cat", "c_cat")
             for i in range(4)]
    used = {"a_cat-0", "b_cat-0", "c_cat-0"}
    extra = coverage_tasks(tasks, used, 6)
    assert len(extra) == 6
    assert not {t["id"] for t in extra} & used
    assert [t["id"] for t in extra] == [
        "a_cat-1", "b_cat-1", "c_cat-1",
        "a_cat-2", "b_cat-2", "c_cat-2"]


def _fake_harness_checkout(root):
    """Faux checkout harnais complet : eval_v7.harness importe ses
    dépendances constrained/generator, read_jsonl/score_response
    minimaux, tasks_public.jsonl vide."""
    pkg = root / "eval_v7"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "constrained.py").write_text("# constrained\n",
                                        encoding="utf-8")
    (pkg / "generator.py").write_text("# generator\n",
                                      encoding="utf-8")
    (pkg / "harness.py").write_text(
        "import json\n"
        "from eval_v7 import constrained, generator  # noqa: F401\n"
        "def read_jsonl(path):\n"
        "    with open(path, encoding='utf-8') as h:\n"
        "        return [json.loads(l) for l in h if l.strip()]\n"
        "def score_response(task, response, answer):\n"
        "    return {'parse': True, 'run': True}\n",
        encoding="utf-8")
    (pkg / "tasks_public.jsonl").write_text("", encoding="utf-8")
    return root


def _fake_run_dir(root):
    import json as _json
    root.mkdir(parents=True)
    (root / "v6_report.json").write_text(
        _json.dumps({"eval": {"details": []}}), encoding="utf-8")
    answers = root / "answers.jsonl"
    answers.write_text("", encoding="utf-8")
    return root, answers


def _isolate_import_state(monkeypatch):
    import sys as _sys
    monkeypatch.setattr(_sys, "path", list(_sys.path))
    for name in list(_sys.modules):
        if name == "eval_v7" or name.startswith("eval_v7."):
            monkeypatch.delitem(_sys.modules, name, raising=False)


def test_rescore_harness_dir_primes_over_repo_root(tmp_path,
                                                   monkeypatch):
    # Revue Ylan PR #11 (6420248833) : le checkout demandé prime sur
    # REPO_ROOT dans sys.path, l'identité vérifiée vient des modules
    # importés, et bench_structural_commit n'est plus qu'un libellé
    # historique explicite, pas une preuve.
    import json as _json
    import sys as _sys

    from shion_data import v6_rescore

    _isolate_import_state(monkeypatch)
    harness = _fake_harness_checkout(tmp_path / "harness")
    run_dir, answers = _fake_run_dir(tmp_path / "run")
    rc = v6_rescore.main([
        "--run-dir", str(run_dir), "--harness-dir", str(harness),
        "--eval-answers", str(answers)])
    assert rc == 0
    assert _sys.path[0] == str(harness)
    assert _sys.path.index(str(harness)) < _sys.path.index(
        v6_rescore.REPO_ROOT)
    out = _json.loads((run_dir / "v6_rescore.json").read_text(
        encoding="utf-8"))
    assert "bench_structural_commit" not in out
    assert out["bench_structural_commit_historical_label"] == \
        v6_rescore.BENCH_STRUCTURAL_COMMIT
    assert "not evidence" in out["bench_structural_commit_note"]
    identity = out["harness_identity"]
    assert identity["loaded_matches_declared_dir"] is True
    assert all(e["file"].startswith(str(harness))
               for e in identity["loaded_modules"])


def test_rescore_refuses_cached_harness_from_elsewhere(
        tmp_path, monkeypatch):
    # Module eval_v7 déjà en cache venu d'ailleurs (ex. REPO_ROOT) :
    # refus fail-closed avant scoring, aucun v6_rescore.json produit,
    # malgré l'insertion du checkout demandé en tête de sys.path.
    import importlib.util
    import sys as _sys

    import pytest

    from shion_data import v6_rescore

    _isolate_import_state(monkeypatch)
    elsewhere = _fake_harness_checkout(tmp_path / "elsewhere")
    for leaf in ("harness", "constrained", "generator"):
        name = "eval_v7." + leaf
        path = elsewhere / "eval_v7" / (leaf + ".py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        if leaf == "harness":
            module.read_jsonl = lambda p: []
            module.score_response = lambda t, r, a: {}
        monkeypatch.setitem(_sys.modules, name, module)
    harness = _fake_harness_checkout(tmp_path / "harness")
    run_dir, answers = _fake_run_dir(tmp_path / "run")
    with pytest.raises(RuntimeError) as excinfo:
        v6_rescore.main([
            "--run-dir", str(run_dir),
            "--harness-dir", str(harness),
            "--eval-answers", str(answers)])
    assert str(harness) in str(excinfo.value)
    assert str(elsewhere) in str(excinfo.value)
    assert not (run_dir / "v6_rescore.json").exists()
