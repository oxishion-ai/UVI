"""Tests du jeu d'évaluation UVI v7 (eval_v7/) — EVAL-ONLY.

Vérifie le protocole sans dépendre de la graine du jeu publié :
génération déterministe à petite échelle avec une graine de test,
vérification par exécution, séparation public/privé (aucune réponse
attendue en clair dans les tâches publiques), notation oracle/stub,
et cohérence du manifeste publié.
"""
import json
import os

from eval_v7.generator import QUOTAS, generate_eval_set, read_jsonl
from eval_v7.harness import StubBackend, run_eval, score_response

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _small_quotas():
    return {category: 3 for category in QUOTAS}


def test_generation_is_deterministic_and_verified():
    public_a, private_a, stats_a = generate_eval_set(
        seed=1234, quotas=_small_quotas(), reference_commit="test")
    public_b, _private_b, _stats_b = generate_eval_set(
        seed=1234, quotas=_small_quotas(), reference_commit="test")
    assert public_a == public_b
    assert stats_a["accepted"] == 15
    assert stats_a["rejected_verification"] == 0
    assert len({t["prompt_sha256"] for t in public_a}) == 15
    for task in public_a:
        assert task["eval_only"] is True
        assert task["not_for_training"] is True
        assert task["grammar"] == "uvi-v7-indent"
        # Aucune réponse attendue en clair côté public.
        assert "expected_output" not in task
        assert "reference_code" not in task
    assert len(private_a) == 15


def test_oracle_passes_and_stub_fails():
    public, private, _stats = generate_eval_set(
        seed=99, quotas=_small_quotas(), reference_commit="test")
    answers = {a["id"]: a for a in private}
    for task in public:
        answer = answers[task["id"]]
        response = "```uvi\n%s```" % answer["reference_code"]
        if answer["diagnostic"]:
            response = ("Diagnostic %s ligne %d.\n%s"
                        % (answer["diagnostic"]["kind"],
                           answer["diagnostic"]["line"], response))
        scored = score_response(task, response, answer)
        assert scored["passed"], (task["id"], scored)
    report = run_eval(StubBackend(), public, answers)
    assert report["passed"] == 0
    assert report["total"] == 15


def test_legacy_grammar_response_is_rejected():
    public, private, _stats = generate_eval_set(
        seed=7, quotas={"write_fix_complete": 1},
        reference_commit="test")
    legacy = "```uvi\nx = 1\n! x\n```"
    scored = score_response(public[0], legacy, private[0])
    assert scored["passed"] is False
    assert scored["has_code"] is False


def test_published_manifest_matches_tasks():
    with open(os.path.join(_ROOT, "eval_v7", "manifest.json"),
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    tasks = read_jsonl(os.path.join(_ROOT, "eval_v7",
                                    "tasks_public.jsonl"))
    assert manifest["eval_only"] is True
    assert manifest["not_for_training"] is True
    assert manifest["task_count"] == len(tasks) == 200
    assert manifest["by_category"] == QUOTAS
    counts = {}
    for task in tasks:
        counts[task["category"]] = counts.get(task["category"], 0) + 1
        assert "expected_output" not in task
        assert "reference_code" not in task
    assert counts == QUOTAS
