"""One bounded Shion pilot from C6. Benchmarks never select a checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from . import cycle2, cycle4, cycle6, cycle8, intent_eval
from .cycle8_grounding import encode_target
from .layout import LAYOUT_MODE
from .plan import PLAN_MODE

C6_SHA = "831b97664039ef8829d348b45d7ac5e71517d718108f20aac715a5fcd9166bb8"
BASE_SUITE_SHA = "f1fbcc24ed200f1460624f88b8a33c8d0cd5ba2f1f0f860acc7e5f4826db2211"
CONFIRMATION_SUITE_SHA = "d52fc5eb9e551cd0a0d872cf75f49cda31cbe1c27a9fc74a6405a64ba28b8fd8"
PILOT_DATA_SHA = "178cb817d8bc76928e549b66862947e0dda3d69a89bc5d5a220c3310cc43dc8a"
MIX = {"generate": 50, "chat": 50}
STEPS = 520
SEED = 16523


def _digest(text):
    return hashlib.sha256(("shion-pilot-intent-v1:" + text).encode("utf-8")).hexdigest()


def benchmarks():
    from .pilot_holdout import suites

    return {"reference": intent_eval.suites(), "confirmation": suites()}


def _reference_report(fixtures):
    refs = {intent_eval.fixture_prompt(f): f["reference"] for f in fixtures}
    if len(refs) != len(fixtures):
        raise ValueError("Consignes dupliquées dans un banc.")
    result = intent_eval.evaluate_contracts(refs.__getitem__, fixtures)
    if not all(row.get("intent", row.get("passes", False)) for row in result["records"]):
        raise ValueError("Un corrigé ne satisfait pas le banc.")
    return result


def dataset():
    from .pilot_pairs import composed_rows, contrastive_rows

    old, historical, _ = cycle6.datasets()
    novel = contrastive_rows() + composed_rows()
    banks = benchmarks()
    reference = {key: _reference_report(fixtures) for key, fixtures in banks.items()}
    if reference["reference"]["suite_sha256"] != BASE_SUITE_SHA:
        raise ValueError("Le banc de référence a changé.")
    if reference["confirmation"]["suite_sha256"] != CONFIRMATION_SUITE_SHA:
        raise ValueError("Le banc de confirmation a changé.")
    raw_holdout = {intent_eval.fixture_prompt(f) for bank in banks.values() for f in bank}
    held_programs = {f["reference"].strip() for bank in banks.values()
                     for f in bank if f["task"] == "generate"}
    if len(raw_holdout) != sum(map(len, banks.values())):
        raise ValueError("Chevauchement des deux jeux d’évaluation.")
    archived = [*old["test"], *(row for rows in historical.values() for row in rows)]
    if {r["prompt"] for r in archived} & {r["prompt"] for r in novel}:
        raise ValueError("Un exemple pilote recopie un test historique.")
    combined = [*old["train"], *old["validation"], *novel]
    if raw_holdout & {r["prompt"] for r in combined}:
        raise ValueError("Un exemple d’entraînement recopie un énoncé de test.")
    if held_programs & {r["answer"].strip() for r in combined if r["task"] == "generate"}:
        raise ValueError("Un programme tenu à part est présent dans le corpus.")
    # Quarantine complete pairs by group; never split two sides of a contrast.
    groups = sorted({r["group"] for r in novel}, key=_digest)
    val_groups = {g for g in groups if int(_digest(g)[:2], 16) < 44}
    fresh_val = [r for r in novel if r["group"] in val_groups]
    fresh_train = [r for r in novel if r["group"] not in val_groups]
    if any({r["task"] for r in k} != set(MIX) for k in (fresh_train, fresh_val)):
        raise ValueError("Génération ou dialogue absents d’un split contrastif.")
    train, val = fresh_train[:], fresh_val[:]
    for task in MIX:
        for name, target, limit in (("train", train, 420), ("validation", val, 32)):
            replay = sorted((r for r in old[name] if r["task"] == task),
                            key=lambda r: _digest(r["prompt"]))[:limit]
            target.extend(replay)
    if {r["group"] for r in train} & {r["group"] for r in val}:
        raise ValueError("Famille partagée entre entraînement et validation.")
    return {"train": train, "validation": val, "test": []}, reference, fresh_train


def _prepare(row, *, use_slots=True):
    if row["task"] == "chat":
        facts = cycle8._ground(row["prompt"])
        return {**row, "prompt": facts.prompt, "answer": encode_target(row["answer"], facts)}
    return cycle4.prepare(row, use_slots=use_slots)


def _train(checkpoint, out, *, threads):
    data, refs, fresh_train = dataset()
    if cycle2.dataset_signature(data) != PILOT_DATA_SHA:
        raise ValueError("Le corpus du pilote ne correspond pas au manifeste.")
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    # Reuse C6 native weights; the slot vocabulary is an internal codec only.
    start = cycle8.warm_start(checkpoint, C6_SHA)
    context = []
    def load(path, seed, device):
        model, tokenizer = start(path, seed, device)
        context[:] = tokenizer, model.cfg.context
        return model, tokenizer

    fresh = {row["prompt"] for row in fresh_train}
    def prepare(row, use_slots=True):
        from .train import pack
        result = _prepare(row, use_slots=use_slots)
        if row["task"] == "chat" and row["prompt"] not in fresh and pack(result, *context) is None:
            return row
        return result

    args = SimpleNamespace(init=checkpoint, out=out, device="cpu", threads=threads, steps=STEPS,
                           interval=130, batch=8, seed=SEED, lr=0.00023, resume_every=52)
    cycle2.train(args, data, [], warm_start=load, prepare=prepare, mixture=MIX,
                 replay_weight=lambda row: 20 if row["prompt"] in fresh else 1,
                 extra_meta={"parent_sha256": C6_SHA, "experimental_search_dialect": 2,
                             "layout_mode": LAYOUT_MODE, "plan_mode": PLAN_MODE,
                             "constrained_plans": True, "pilot_intent": True,
                             "benchmarks_sha256": {k: v["suite_sha256"] for k, v in refs.items()},
                             "contrastive_train_tasks": dict(Counter(r["task"] for r in fresh_train)),
                             "contrastive_train_dimensions": dict(Counter(r.get("contrast") for r in fresh_train))})


def _checkpoint_provenance(path):
    if cycle2.digest_file(path) == C6_SHA:
        return None
    import torch
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    meta = artifact.get("meta", {})
    provenance = {key: meta.get(key) for key in
                  ("pilot_intent", "parent_sha256", "data_sha256", "seed", "steps", "step")}
    if not _is_pilot(provenance):
        raise ValueError("Poids hors du protocole de ce pilote.")
    return provenance


def _is_pilot(value):
    return (isinstance(value, dict) and value.get("pilot_intent") is True
            and value.get("parent_sha256") == C6_SHA and value.get("data_sha256") == PILOT_DATA_SHA
            and value.get("seed") == SEED and value.get("steps") == STEPS
            and value.get("step") in {1, 130, 260, 390, 520})


def decision(control, pilot):
    if set(control) != {"reference", "confirmation"} or set(control) != set(pilot):
        raise ValueError("Les deux jeux gelés sont obligatoires.")
    candidate_shas = {item["checkpoint_sha256"] for item in pilot.values()}
    if len(candidate_shas) != 1 or C6_SHA in candidate_shas:
        raise ValueError("Un seul checkpoint pilote distinct du contrôle est accepté.")
    scores = {}
    fixed = {"reference": BASE_SUITE_SHA, "confirmation": CONFIRMATION_SUITE_SHA}
    for key in control:
        c6, candidate = control[key], pilot[key]
        if (c6["checkpoint_sha256"] != C6_SHA or c6["suite_sha256"] != fixed[key]
                or candidate["suite_sha256"] != fixed[key]
                or c6["decode_budget"] != candidate["decode_budget"]
                or c6["version"] != candidate["version"]
                or c6["version"] != "shion-intent-contract-v1"):
            raise ValueError("Comparaison non appariée.")
        if not _is_pilot(candidate.get("provenance")):
            raise ValueError("Rapport pilote sans provenance valide.")
        b, p = c6["totals"], candidate["totals"]
        for totals in (b, p):
            for score, count in (("intent_programs", "code_programs"),
                                 ("dialogue_passes", "dialogue"), ("executed_cases", "cases")):
                if type(totals[score]) is not int or not 0 <= totals[score] <= totals[count]:
                    raise ValueError("Score hors limites.")
        if any(b[field] != p[field] or not b[field] for field in ("code_programs", "cases", "dialogue")):
            raise ValueError("Dénominateurs incompatibles.")
        scores[key] = {"full_code_gain": p["intent_programs"] > b["intent_programs"],
                       "dialogue_gain": p["dialogue_passes"] > b["dialogue_passes"],
                       "vm_no_regression": p["executed_cases"] >= b["executed_cases"]}
    return {"requirements_met": all(all(value.values()) for value in scores.values()),
            "checks": scores, "auto_resume": False}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Valide les corpus et les deux bancs sans charger de modèle.")
    training = commands.add_parser("train")
    training.add_argument("--init", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--threads", type=int, default=7)
    eval_mode = commands.add_parser("evaluate")
    eval_mode.add_argument("--checkpoint", type=Path, required=True)
    eval_mode.add_argument("--threads", type=int, default=2)
    compare = commands.add_parser("compare")
    compare.add_argument("control", type=Path)
    compare.add_argument("pilot", type=Path)
    args = cli.parse_args(argv)
    if sys.platform != "linux" or not 1 <= getattr(args, "threads", 1) <= 16:
        cli.error("Linux et un budget CPU de 1 à 16 threads sont requis.")
    if args.command == "train":
        _train(args.init, args.out, threads=args.threads)
        return
    if args.command == "verify":
        data, references, fresh_train = dataset()
        result = {"data_sha256": cycle2.dataset_signature(data),
                  "counts": {k: dict(Counter(r["task"] for r in v)) for k, v in data.items()},
                  "fresh_train": len(fresh_train), "references": references}
    elif args.command == "evaluate":
        provenance = _checkpoint_provenance(args.checkpoint)
        result = {k: intent_eval.checkpoint_report(args.checkpoint, v, threads=args.threads)
                  for k, v in benchmarks().items()}
        if provenance is not None:
            for report in result.values():
                report["provenance"] = provenance
    else:
        result = decision(json.loads(args.control.read_text()), json.loads(args.pilot.read_text()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
