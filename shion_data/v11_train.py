"""Lanceur essai borné v11 (revue Ylan 6424635006).

Le dry-run du plan ne suffit pas : ce lanceur vérifie, AVANT toute
écriture et avant l'unique essai, avec le tokenizer réellement
chargé depuis le checkpoint v5 :
- identité exacte du checkpoint v5 (poids + meta) et de son
  tokenizer vs la référence baseline du panel (identité calculée
  sur le dossier, fichier de fusions du dossier lui-même) ;
- empreinte du panel dev v10 (ancre commitée, manifeste régénéré,
  baseline liée au même manifeste) ;
- empreintes des deux splits (train 2 700 / val 300, groupes
  disjoints, hashes combinés = manifeste du plan commité) ;
- prévol à seq_len=384 : zéro écarté train ET val avec le BPE v5
  réel, budget réellement planifié 1 350 micro-pas / 675 mises à
  jour / 5 400 enregistrements vus (plan_training, pas l'arithmétique
  du plan seul).
Tout écart = refus fail-closed, aucun entraînement. ``--preflight-only``
exécute tous les contrôles sans rien écrire ni entraîner.
Corpus historique jamais lu, panel/éval jamais entraînés, CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

SEQ_LEN = 384
BATCH_SIZE = 4
ACCUMULATION = 2
EPOCHS = 2.0
LR_PEAK = 2e-4
PANEL_MANIFEST_SHA256 = (
    "71f368960a7937d980850b0172f2156851ff7a9c01d5a70fe6771c6dc666233a")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_hashes(rows):
    def digest(field):
        return hashlib.sha256("".join(sorted(
            r[field] for r in rows)).encode()).hexdigest()
    return {field: digest(field) for field in
            ("prompt_sha256", "code_sha256",
             "expected_output_sha256", "normalized_code_sha256",
             "normalized_prompt_sha256")}


def _fail(msg):
    raise ValueError("v11 prévol: " + msg + " (fail-closed)")


def preflight(args) -> dict:
    """Tous les contrôles avant écriture ; lève si un seul échoue."""
    from shion.bpe import ByteBPE
    from shion.train import _raw_encoder, build_completion_examples
    from shion_data.dev_evaluator import load_anchor
    from shion_data.dev_gate import (EXPECTED_EFFECTIVE_SETTINGS,
                                     PREREGISTRATION,
                                     checkpoint_identity,
                                     manifest_sha256)
    from shion_data.dev_panel import generate_panel, panel_manifest
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.synthetic_v11_trial import (
        TRIAL_PLAN, generate_trial_pool, group_split, trial_manifest)
    from shion_data.v7_run import plan_training
    from shion_data.v8_train import checkpoint_merges_sha256

    if args.resume_mode not in ("phase", "exact"):
        _fail("resume_mode doit être phase ou exact")
    checkpoint_dir = os.path.realpath(args.checkpoint_dir)
    resume = os.path.realpath(args.resume)
    merges = os.path.realpath(args.merges)
    for label, path in (("dossier checkpoint v5", checkpoint_dir),
                        ("état de reprise", resume),
                        ("fusions BPE", merges),
                        ("baseline panel", args.baseline)):
        if not os.path.exists(path):
            _fail("%s introuvable : %s" % (label, path))

    # 1. Tokenizer réellement chargé depuis v5 : le fichier de
    # fusions doit être celui du dossier checkpoint, pas une copie
    # commitée ou un autre artefact.
    expected_merges = os.path.join(checkpoint_dir, "bpe_merges.json")
    if merges != expected_merges:
        _fail("fusions BPE %s != tokenizer du checkpoint v5 %s"
              % (merges, expected_merges))
    if os.path.dirname(resume) != checkpoint_dir \
            and args.resume_mode == "phase":
        _fail("état de reprise hors du dossier checkpoint v5")

    # 2. Identité exacte v5 + tokenizer vs référence baseline.
    with open(args.baseline, encoding="utf-8") as handle:
        baseline = json.load(handle)
    if baseline.get("produced_by") != \
            "shion_data.dev_evaluator (pinned)":
        _fail("baseline non produite par l'évaluateur épinglé")
    identity = baseline.get("identity") or {}
    for key, expected in EXPECTED_EFFECTIVE_SETTINGS.items():
        if identity.get(key) != expected:
            _fail("baseline %s != réglages épinglés" % key)
    if identity.get("preregistration_version") != \
            PREREGISTRATION["version"]:
        _fail("baseline version de préenregistrement divergente")
    if identity.get("manifest_sha256") != PANEL_MANIFEST_SHA256:
        _fail("baseline manifeste panel != ancre 71f36896…")
    if len(baseline.get("rows") or []) != 90:
        _fail("baseline sans les 90 lignes du panel")
    real_identity = checkpoint_identity(checkpoint_dir)
    if real_identity != identity.get("checkpoint_identity"):
        _fail("identité checkpoint v5 réelle %r != référence "
              "baseline %r" % (real_identity,
                               identity.get("checkpoint_identity")))
    if _sha256_file(merges) != real_identity["tokenizer_sha256"]:
        _fail("empreinte fichier tokenizer != identité baseline")
    bpe = ByteBPE.load(merges)
    merges_sha = bpe.merges_sha256()
    declared = checkpoint_merges_sha256(resume)
    if not declared or declared != merges_sha:
        _fail("fusions BPE chargées %s != déclarées par l'état "
              "v5 %s" % (merges_sha, declared))
    with open(os.path.join(checkpoint_dir, "meta.json"),
              encoding="utf-8") as handle:
        meta = json.load(handle)
    if meta.get("tokenizer") != "bpe" or \
            meta.get("tokenizer_merges_sha256") != merges_sha:
        _fail("meta.json du checkpoint incohérent avec le "
              "tokenizer chargé")

    # 3. Empreinte du panel : ancre commitée + régénération.
    anchor = load_anchor()
    if anchor.get("manifest_sha256") != PANEL_MANIFEST_SHA256:
        _fail("ancre panel commitée != 71f36896…")
    if manifest_sha256(anchor["manifest"]) != PANEL_MANIFEST_SHA256:
        _fail("empreinte recalculée du manifeste panel != ancre")
    prompt_hashes, output_hashes, n_eval = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    if n_eval != 200:
        _fail("filtre éval épinglé != 200 tâches")
    panel, _ = generate_panel(eval_prompt_hashes=prompt_hashes,
                              eval_output_hashes=output_hashes)
    if panel_manifest(panel) != anchor["manifest"]:
        _fail("panel régénéré != manifeste ancré")

    # 4. Pool + deux splits : comptes, groupes, empreintes.
    records, stats = generate_trial_pool(prompt_hashes,
                                         output_hashes, panel)
    train_records, val = group_split(records)
    if (len(records), len(train_records), len(val)) != (3000, 2700, 300):
        _fail("comptes pool/train/val != 3000/2700/300")
    train_groups = {r["contrast_group"] for r in train_records}
    val_groups = {r["contrast_group"] for r in val}
    if train_groups & val_groups:
        _fail("groupes présents dans les deux splits")
    if (len(train_groups), len(val_groups)) != (2160, 240):
        _fail("groupes train/val != 2160/240")
    for rows, total in ((train_records, 2700), (val, 300)):
        by_cat = {}
        for r in rows:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        expected = {c: round(total * q / 3000)
                    for c, q in TRIAL_PLAN["categories"].items()}
        if by_cat != expected:
            _fail("proportions par catégorie du split %r != %r"
                  % (by_cat, expected))
    split_hashes = {"train": _split_hashes(train_records),
                    "val": _split_hashes(val)}
    manifest = trial_manifest(records, train_records, val, stats)
    plan_manifest_path = os.path.join(
        HERE, "data", "v11_trial_plan_manifest.json")
    with open(plan_manifest_path, encoding="utf-8") as handle:
        committed = json.load(handle)
    if manifest["hashes"] != committed["hashes"] or \
            manifest["counts"] != committed["counts"]:
        _fail("pool régénéré != manifeste du plan commité "
              "(comptes/empreintes)")
    if stats["verification_rejects"] or \
            stats["panel_exact_rejects"] or \
            stats["normalized_collision_rejects"] or \
            stats["eval_overlap_rejects"]:
        _fail("rejets de séparation/vérification non nuls: %r"
              % stats)

    # 5. Prévol longueur avec le BPE v5 réel : zéro écarté exigé.
    encode_raw = _raw_encoder(bpe)
    _, train_len = build_completion_examples(
        train_records, encode_raw, SEQ_LEN)
    _, val_len = build_completion_examples(val, encode_raw, SEQ_LEN)
    if train_len["skipped_too_long"] or val_len["skipped_too_long"]:
        _fail("écartés à seq_len=%d avec le tokenizer v5 réel : "
              "train %d, val %d (max requis %d)"
              % (SEQ_LEN, train_len["skipped_too_long"],
                 val_len["skipped_too_long"],
                 max(train_len["max_seq_len_needed"],
                     val_len["max_seq_len_needed"])))
    if train_len["kept"] != 2700 or val_len["kept"] != 300:
        _fail("enregistrements gardés != 2700/300")

    # 6. Budget réellement planifié par le lanceur.
    plan = plan_training(len(train_records), BATCH_SIZE,
                         ACCUMULATION, EPOCHS, SEQ_LEN,
                         train_len.get("completion_tokens", 0))
    expected_budget = {"micro_steps": 1350, "optimizer_steps": 675,
                       "records_seen": 5400,
                       "records_seen_exact": True,
                       "complete_epochs": 2}
    for key, expected in expected_budget.items():
        if plan.get(key) != expected:
            _fail("budget planifié %s=%r != plan %r"
                  % (key, plan.get(key), expected))
    if SEQ_LEN != TRIAL_PLAN["seq_len"] or \
            BATCH_SIZE != TRIAL_PLAN["batch_size"] or \
            ACCUMULATION != TRIAL_PLAN["accumulation"] or \
            LR_PEAK != TRIAL_PLAN["lr_peak"]:
        _fail("constantes du lanceur divergentes du plan figé")

    # 7. Reprise exact : pool/manifeste d'origine inchangés.
    if args.resume_mode == "exact":
        for name in ("v11_train.jsonl", "v11_val.jsonl",
                     "v11_manifest.json"):
            if not os.path.isfile(os.path.join(args.out, name)):
                _fail("reprise exact sans %s d'origine" % name)
        for name, rows in (("v11_train.jsonl", train_records),
                           ("v11_val.jsonl", val)):
            origin = set()
            with open(os.path.join(args.out, name),
                      encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        origin.add(json.loads(line)["prompt_sha256"])
            if origin != {r["prompt_sha256"] for r in rows}:
                _fail("reprise exact : %s d'origine != split "
                      "régénéré" % name)
        with open(os.path.join(args.out, "v11_manifest.json"),
                  encoding="utf-8") as handle:
            prior = json.load(handle)
        if prior.get("split_hashes") != split_hashes or \
                prior.get("checkpoint_identity") != real_identity or \
                prior.get("panel_manifest_sha256") != \
                PANEL_MANIFEST_SHA256:
            _fail("reprise exact : manifeste d'origine incohérent "
                  "(splits/identité/panel)")

    return {"records": records, "stats": stats, "n_eval": n_eval,
            "train_records": train_records, "val": val,
            "lengths": {"train": train_len, "val": val_len},
            "plan": plan, "split_hashes": split_hashes,
            "checkpoint_identity": real_identity,
            "merges_sha256": merges_sha,
            "panel_manifest_sha256": PANEL_MANIFEST_SHA256,
            "baseline_rows": len(baseline["rows"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v11_train")
    parser.add_argument("--out", default=os.path.expanduser(
        "~/workspace/runs/track-b-v11-trial"))
    parser.add_argument("--checkpoint-dir", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro"))
    parser.add_argument("--resume", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/training_state.npz"))
    parser.add_argument("--resume-mode", default="phase",
                        choices=("phase", "exact"))
    parser.add_argument("--merges", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/bpe_merges.json"))
    parser.add_argument("--baseline", default=os.path.expanduser(
        "~/workspace/runs/track-b-v10-dev/"
        "baseline_v5_manifest71f36896.json"))
    parser.add_argument("--preflight-only", action="store_true",
                        help="contrôles seuls, aucune écriture, "
                             "aucun entraînement")
    args = parser.parse_args(argv)

    checked = preflight(args)
    report = {k: checked[k] for k in
              ("lengths", "plan", "split_hashes",
               "checkpoint_identity", "merges_sha256",
               "panel_manifest_sha256", "baseline_rows", "n_eval")}
    print("Prévol v11 OK:", json.dumps(report, ensure_ascii=False),
          flush=True)
    if args.preflight_only:
        print("Prévol seul : aucun entraînement lancé.", flush=True)
        return 0

    from dataclasses import replace

    from shion.config import MICRO
    from shion.train import train
    from shion_data.v8_train import (exact_remainder,
                                     migrate_legacy_state)

    train_records, val = checked["train_records"], checked["val"]
    paths = {name: os.path.join(args.out, "v11_%s.jsonl" % name)
             for name in ("train", "val")}
    if args.resume_mode == "phase":
        os.makedirs(args.out, exist_ok=True)
        for name, rows in (("train", train_records), ("val", val)):
            with open(paths[name], "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(
                        row, ensure_ascii=False) + "\n")
        manifest = {"plan": "v11-single-bounded-trial",
                    "stats": checked["stats"],
                    "train": len(train_records), "val": len(val),
                    "split_hashes": checked["split_hashes"],
                    "checkpoint_identity":
                        checked["checkpoint_identity"],
                    "panel_manifest_sha256":
                        checked["panel_manifest_sha256"],
                    "merges_sha256": checked["merges_sha256"],
                    "seq_len": SEQ_LEN, "lr": LR_PEAK,
                    "budget": checked["plan"],
                    "lengths": checked["lengths"],
                    "resume_from": args.resume,
                    "resume_mode": args.resume_mode,
                    "eval_filter_tasks": checked["n_eval"]}
        migration = migrate_legacy_state(
            args.resume,
            os.path.join(args.out, "v5_legacy_state_migrated.npz"),
            args.merges)
        manifest["legacy_migration"] = migration
        with open(os.path.join(args.out, "v11_manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        resume_from = migration["path"]
        steps = checked["plan"]["micro_steps"]
    else:
        with open(os.path.join(args.out, "v11_manifest.json"),
                  encoding="utf-8") as handle:
            manifest = json.load(handle)
        resume_from = args.resume
        steps = exact_remainder(args.resume)
        print("Reprise exact v11 : reliquat %d micro-lots" % steps,
              flush=True)
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    summary = train(
        cfg, None, args.out, steps=steps, seq_len=SEQ_LEN,
        grad_accum_steps=ACCUMULATION, batch_size=BATCH_SIZE,
        lr=LR_PEAK, seed=0, log_every=50, save_every=100,
        warmup_steps=25, min_lr_ratio=0.1, max_grad_norm=1.0,
        val_fraction=0.0, val_every=250, val_batches=4,
        resume_from=resume_from, resume_mode=args.resume_mode,
        tokenizer_kind="bpe", merges_path=args.merges,
        dataset_jsonl=paths["train"],
        val_dataset_jsonl=paths["val"], completion_only=True,
        completion_length_bucket=True,
        completion_epoch_sampling=True)
    print("Train v11 terminé:", summary, flush=True)
    with open(os.path.join(args.out, "v11_train_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"summary": summary, "manifest": manifest},
                  handle, ensure_ascii=False, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
