"""Harnais de notation du jeu d'évaluation UVI v7 (EVAL-ONLY).

Notation par exécution, pas par ressemblance textuelle : le code extrait
de la réponse du backend doit être en grammaire indentée v7 (en-tête
`@UVI` / `@SYNTAX INDENT`), parser sans nœud inconnu, s'exécuter dans
le tree-walker et la VM avec la même sortie, et produire exactement la
trace attendue (comparée par empreinte SHA-256, les réponses attendues
n'ont pas besoin d'être publiées). Critères supplémentaires :

- conservation d'état : les lignes d'état d'entrée à préserver doivent
  apparaître telles quelles dans le programme proposé ;
- diagnostics : si le fichier privé des réponses est fourni, la réponse
  doit nommer le type de diagnostic et sa ligne ; sans lui, ce critère
  est rapporté comme non vérifié (`diagnostic_check: null`) et seul le
  code corrigé est noté.

Backend attendu : tout objet exposant `complete(prompt, remember=False)
-> str`. Backends intégrés : `stub` (réponse vide, sanity check) et
`shion-nano` (modèle local livré dans le dépôt, si NumPy est présent).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from typing import Dict, List, Optional

from eval_v7.generator import (
    diagnostic_digest, output_digest, read_jsonl, verify_code)

_CODE_BLOCK = re.compile(
    r"```(?:uvi)?[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_code(response: str) -> Optional[str]:
    blocks = _CODE_BLOCK.findall(response or "")
    for block in blocks:
        if "@SYNTAX INDENT" in block:
            return block.strip("\n") + "\n"
    return None


def score_response(task: dict, response: str,
                   answer: Optional[dict] = None) -> dict:
    result = {
        "id": task["id"], "category": task["category"],
        "subcategory": task.get("subcategory", ""),
        "has_code": False, "v7_header": False, "parse": False,
        "run": False, "vm_agree": False, "output_match": False,
        "state_preserved": None, "diagnostic_check": None,
        "passed": False, "error": "",
    }
    code = extract_code(response or "")
    if code is None:
        result["error"] = "aucun bloc ```uvi en grammaire indentée v7"
        return result
    result["has_code"] = True
    result["v7_header"] = code.startswith("@UVI\n@SYNTAX INDENT")
    # La trace attendue n'est connue que par empreinte côté public :
    # on exécute, puis on compare l'empreinte de la sortie réelle.
    from eval_v7.generator import parse_ok, run_tree_walker, run_vm
    ok, msg = parse_ok(code)
    result["parse"] = ok
    if not ok:
        result["error"] = msg[:200]
        return result
    sortie, diagnostics = run_tree_walker(code)
    vm_sortie, trapped = run_vm(code)
    result["run"] = not diagnostics
    result["vm_agree"] = trapped is None and vm_sortie == sortie
    result["output_match"] = (
        output_digest(sortie) == task["expected_output_sha256"])
    if diagnostics:
        result["error"] = diagnostics[0]["message"][:200]
    preserve = task.get("must_preserve_lines") or []
    if preserve:
        result["state_preserved"] = all(line in code for line in preserve)
    if task["category"] == "diagnostics" and answer is not None \
            and answer.get("diagnostic"):
        diag = answer["diagnostic"]
        text = response or ""
        result["diagnostic_check"] = bool(
            diag["kind"] in text
            and re.search(r"ligne\s*%d\b" % diag["line"], text,
                          re.IGNORECASE))
    checks = [result["v7_header"], result["parse"], result["run"],
              result["vm_agree"], result["output_match"]]
    if result["state_preserved"] is not None:
        checks.append(result["state_preserved"])
    if result["diagnostic_check"] is not None:
        checks.append(result["diagnostic_check"])
    result["passed"] = all(checks)
    return result


class StubBackend:
    nom_affichage = "stub"

    def complete(self, prompt, remember=False):
        return ""


class ShionNanoBackend:
    nom_affichage = "shion-nano"

    def __init__(self):
        from pathlib import Path
        from shion.engine import ShionEngine
        weights = (Path(__file__).resolve().parent.parent
                   / "shion" / "weights" / "shion-nano")
        self._engine = ShionEngine.from_preset(str(weights),
                                               "shion-nano")

    def complete(self, prompt, remember=False):
        return self._engine.chat([], prompt, max_new_tokens=200)


def run_eval(backend, tasks: List[dict],
             answers: Optional[Dict[str, dict]] = None) -> dict:
    answers = answers or {}
    started = time.time()
    results = []
    for task in tasks:
        try:
            response = backend.complete(task["instruction"],
                                        remember=False)
        except Exception as exc:
            scored = score_response(task, "", answers.get(task["id"]))
            scored["error"] = "backend: %s" % exc
            results.append(scored)
            continue
        results.append(score_response(task, response,
                                      answers.get(task["id"])))
    by_category: Dict[str, dict] = {}
    for r in results:
        bucket = by_category.setdefault(
            r["category"], {"total": 0, "passed": 0, "parse": 0,
                            "run": 0, "output_match": 0})
        bucket["total"] += 1
        for key in ("passed", "parse", "run", "output_match"):
            bucket[key] += 1 if r[key] else 0
    for bucket in by_category.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["total"]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    return {
        "backend": getattr(backend, "nom_affichage",
                           type(backend).__name__),
        "total": total, "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "by_category": by_category,
        "duration_s": round(time.time() - started, 2),
        "results": results,
    }


def format_report(report: dict) -> str:
    lines = ["Éval UVI v7 — backend : %s" % report["backend"],
             "Global : %d/%d réussies (%.1f %%) en %.2f s"
             % (report["passed"], report["total"],
                100 * report["pass_rate"], report["duration_s"])]
    for cat in sorted(report["by_category"]):
        b = report["by_category"][cat]
        lines.append("  %-24s %3d/%3d  (%.1f %%)  parse=%d run=%d "
                     "sortie=%d"
                     % (cat, b["passed"], b["total"],
                        100 * b["pass_rate"], b["parse"], b["run"],
                        b["output_match"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Note un backend sur le jeu d'évaluation UVI v7.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--answers", default="",
                        help="fichier privé des réponses (optionnel)")
    parser.add_argument("--backend", choices=["stub", "shion-nano"],
                        default="stub")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    tasks = read_jsonl(args.tasks)
    if args.limit:
        tasks = tasks[:args.limit]
    answers = {}
    if args.answers:
        answers = {a["id"]: a for a in read_jsonl(args.answers)}
    backend = StubBackend() if args.backend == "stub" \
        else ShionNanoBackend()
    report = run_eval(backend, tasks, answers)
    print(format_report(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
