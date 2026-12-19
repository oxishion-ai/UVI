"""Entraînement lot diversité v8, continuation du checkpoint v5.

Pool distinct (structures de contrôle, voir DIVERSITY_V8_DESIGN.md),
2 époques complètes sans remise, completion-only, CPU uniquement.

Garde-fous (revues Ylan PR #12, 6422458067 + 6422481057), tous
vérifiés AVANT toute écriture :
- filtre éval canonique épinglé (sidecar 200 consignes/178 traces) ;
- mesure dev de référence v5 présente (AST) avant entraînement ;
- séparation train/dev prouvée : 0 collision d'ID, consigne, code
  de référence et groupe de variantes contre le dev 60 mesuré ET
  le dev 120 de garde, formes dev inédites jamais entraînées ;
- découpage train/val par groupe entier, jamais par index ;
- reprise déclarée : ``phase`` pour v5 -> v8 (nouveau corpus),
  ``exact`` pour reprendre la même phase (empreinte dataset) ;
- fusions BPE vérifiées contre le checkpoint avant écriture ;
- plan de lots borné (lots partiels comptés) et exemples écartés à
  seq_len vérifiés avant de parler d'époques complètes.
Corpus historique jamais lu, éval jamais entraînée, dev jamais
entraîné. Le run diagnostic du 19 déc. 08:09 UTC (interrompu au
pas 12 640, avant ces correctifs) est hors preuve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

SEQ_LEN = 256
BATCH_SIZE = 4


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_merges_sha256(state_path: str):
    """SHA BPE déclaré par le training_state (config, sinon racine)."""
    import numpy as np
    with np.load(state_path) as data:
        meta = json.loads(str(data["meta_json"][0]))
    config = meta.get("config") if isinstance(meta, dict) else None
    from_config = (config.get("tokenizer_merges_sha256")
                   if isinstance(config, dict) else None)
    from_root = meta.get("tokenizer_merges_sha256") \
        if isinstance(meta, dict) else None
    if from_config and from_root and from_config != from_root:
        raise ValueError(
            "checkpoint incohérent : fusions config %s != racine %s"
            % (from_config, from_root))
    return from_config or from_root


def migrate_legacy_state(state_path: str, out_path: str,
                         merges_path: str) -> dict:
    """Migration déclarée d'un état hérité plat (v5 historique).

    Le chargeur validé PR #11 exige ``meta['config']`` complète,
    état RNG et gradients partiels ; l'état v5 historique (meta
    plate, aucun de ces champs) est refusé tel quel, même en
    ``phase``. La migration, dans le lanceur uniquement (cœur
    intact), transporte poids FP32 + moments Adam + pas/opt_t
    tels quels, et DÉCLARE ce qui n'existait pas : RNG frais
    (graine 0), gradients partiels nuls (accum_count=0), nouveau
    calendrier. Ce n'est pas une reprise exacte et ne la promet
    pas : c'est l'initialisation de phase v5 -> v8.
    """
    import numpy as np
    from dataclasses import asdict, replace

    from shion.config import MICRO
    from shion.train import resolve_tokenizer

    with np.load(state_path) as data:
        meta = json.loads(str(data["meta_json"][0]))
        if isinstance(meta.get("config"), dict):
            return {"migrated": False, "path": state_path}
        arrays = {name: data[name] for name in data.files
                  if name != "meta_json"}
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    cfg, _, _ = resolve_tokenizer(cfg, "bpe", merges_path)
    for key in ("name", "vocab_size", "d_model", "n_layer",
                "use_rope", "tokenizer", "tokenizer_merges_sha256"):
        if meta.get(key) != getattr(cfg, key):
            raise ValueError(
                "état hérité incompatible : %s=%r != config %r"
                % (key, meta.get(key), getattr(cfg, key)))
    step = int(arrays["step"][0])
    opt_t = int(arrays["opt_t"][0])
    for name in list(arrays):
        if name.startswith("param::"):
            arrays["grad::" + name[len("param::"):]] = np.zeros_like(
                arrays[name], dtype=np.float32)
    arrays["accum_count"] = np.array([0])
    new_meta = {
        "config": asdict(cfg),
        "run": {"backend": "cpu",
                "completion_only": bool(meta.get("completion_only")),
                "completion_length_bucket": False,
                "completion_epoch_sampling": False,
                "batch_size": int(meta.get("batch_size") or 1),
                "planned_total_steps": step,
                "grad_accum_steps": 2,
                "schedule_start_opt_t": opt_t,
                "legacy_migration": {
                    "source": state_path,
                    "source_sha256": _sha256_file(state_path),
                    "flat_meta": meta,
                    "declared_resets": ["rng_state (graine 0)",
                                        "gradients partiels nuls",
                                        "nouveau calendrier LR"]}},
        "sampler_state": None,
        "rng_state": np.random.default_rng(0).bit_generator.state,
    }
    arrays["meta_json"] = np.array([json.dumps(new_meta)])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out_path)
    return {"migrated": True, "path": out_path, "step": step,
            "opt_t": opt_t,
            "source_sha256": _sha256_file(state_path)}


def exact_remainder(state_path: str) -> int:
    """Reliquat exact : planned_total_steps - pas enregistré.

    Revue Ylan 6422584573 : transmettre le reliquat, jamais la
    phase entière, jamais basculer en extend. Reliquat nul ou
    négatif = refus propre (phase déjà terminée)."""
    import numpy as np
    with np.load(state_path) as data:
        meta = json.loads(str(data["meta_json"][0]))
        step = int(data["step"][0])
    planned = (meta.get("run") or {}).get("planned_total_steps")
    if planned is None:
        raise ValueError("reprise exact : planned_total_steps absent")
    remainder = int(planned) - step
    if remainder <= 0:
        raise ValueError(
            "reprise exact : reliquat %d (pas %d, planifié %d), "
            "phase terminée, rien à reprendre"
            % (remainder, step, int(planned)))
    return remainder


EXPECTED_BASELINE_SETTINGS = {
    "v5_reference_T0.2": {
        "temperature": 0.2, "top_p": 0.9,
        "repetition_penalty": 1.0, "frequency_penalty": 0.0,
        "no_repeat_ngram_size": 0, "max_new_tokens": 160},
    "greedy": {
        "temperature": 0.0, "top_p": 0.9,
        "repetition_penalty": 1.0, "frequency_penalty": 0.0,
        "no_repeat_ngram_size": 0, "max_new_tokens": 160},
}


def validate_bound_baseline(baseline, baseline_path, dev_records,
                            resume_path, resume_mode,
                            manifest_path, expected_dev_seed):
    """Baseline dev liée au checkpoint d'origine (Ylan 6422957154).

    Contre-exemple fermé : une baseline liée à un autre état que
    ``--resume`` (ou avec ``n=1``/réglages absurdes) était acceptée.
    Vérifie 60 vrais cas, réglages/graines exacts, compteurs
    cohérents avec les lignes, empreintes des fichiers réellement
    chargés pour l'inférence ; en ``phase`` le SHA d'état et les
    fichiers d'inférence doivent désigner ``--resume`` ; en
    ``exact`` l'empreinte de baseline et d'état d'origine
    conservées au manifeste sont contrôlées, jamais le checkpoint
    courant. Aucune écriture : lève avant toute réécriture.
    Retourne le résumé de liaison à conserver au manifeste.
    """
    results = baseline.get("results") or {}
    if baseline.get("dev_n") != 60 or len(dev_records) != 60:
        raise ValueError(
            "baseline dev : 60 cas attendus (dev_n=%r, régénérés "
            "%d) : remesurer" % (baseline.get("dev_n"),
                                 len(dev_records)))
    dev_ids = {r["id"] for r in dev_records}
    for label, expected in EXPECTED_BASELINE_SETTINGS.items():
        row = results.get(label) or {}
        if row.get("settings") != expected:
            raise ValueError(
                "baseline sans les réglages attendus (%s : %r) : "
                "remesurer" % (label, row.get("settings")))
        rows = row.get("rows") or []
        if row.get("n") != 60 or len(rows) != 60 or \
                {r.get("id") for r in rows} != dev_ids:
            raise ValueError(
                "baseline %s : 60 lignes aux IDs du dev régénéré "
                "attendues (n=%r, lignes %d) : remesurer"
                % (label, row.get("n"), len(rows)))
        counters = {
            "parse": sum(bool(r.get("parse")) for r in rows),
            "run": sum(bool(r.get("run")) for r in rows),
            "exact_trace": sum(bool(r.get("output_match"))
                               for r in rows),
            "vm_faithful_dev": sum(bool(r.get("vm_faithful_dev"))
                                   for r in rows),
            "structural_compliance": sum(
                bool(r.get("structural_compliance"))
                for r in rows),
            "imposed_name_compliance": sum(
                1 for r in rows if r.get("imposed_name_compliance")),
            "imposed_name_n": sum(
                1 for r in rows
                if r.get("imposed_name_compliance") is not None)}
        if counters["imposed_name_n"] == 0:
            raise ValueError(
                "baseline %s sans cas à nom imposé mesuré : "
                "remesurer avec v8_dev_measure à jour" % label)
        for key, value in counters.items():
            if row.get(key) != value:
                raise ValueError(
                    "baseline %s : compteur %s=%r != lignes %d : "
                    "remesurer" % (label, key, row.get(key), value))
    binding = baseline.get("binding") or {}
    if binding.get("dev_seed") != expected_dev_seed or \
            binding.get("generation_seed") != 1234:
        raise ValueError(
            "baseline : graines dev/génération inattendues "
            "(%r/%r) : remesurer" % (binding.get("dev_seed"),
                                     binding.get("generation_seed")))
    dev_hash = hashlib.sha256("\n".join(sorted(
        r["prompt_sha256"] for r in dev_records)).encode()).hexdigest()
    if binding.get("dev_prompt_hashes_sha256") != dev_hash:
        raise ValueError(
            "baseline non liée aux tâches dev régénérées "
            "(empreintes absentes ou différentes) : remesurer")
    state_sha = binding.get("checkpoint_state_sha256")
    # Bundle d'inférence complet (format PR #12 @4c659a2) :
    # inference_files_sha256 = {chemin relatif: SHA} de tous les
    # fichiers du checkpoint, poids quantifiés compris.
    inference = binding.get("inference_files_sha256") or {}
    if not state_sha or not isinstance(inference, dict) or \
            not inference or "meta.json" not in inference or \
            "bpe_merges.json" not in inference:
        raise ValueError(
            "baseline sans bundle d'inférence complet : "
            "remesurer avec v8_dev_measure à jour")
    inference_digest = hashlib.sha256("\n".join(
        "%s %s" % (rel, inference[rel])
        for rel in sorted(inference)).encode()).hexdigest()
    summary = {
        "baseline_file_sha256": _sha256_file(baseline_path),
        "checkpoint_state_sha256": state_sha,
        "inference_files_sha256": inference_digest,
        "dev_prompt_hashes_sha256": dev_hash,
        "origin_state_sha256": state_sha}
    if resume_mode == "phase":
        if _sha256_file(resume_path) != state_sha:
            raise ValueError(
                "baseline liée à un autre état que --resume "
                "(phase) : remesurer sur le checkpoint de départ")
        origin_dir = os.path.dirname(os.path.abspath(resume_path))
        current = {
            os.path.relpath(os.path.join(dirpath, name), origin_dir)
            for dirpath, _dirs, files in os.walk(origin_dir)
            for name in files}
        if set(inference) != current:
            raise ValueError(
                "baseline : bundle d'inférence différent du "
                "répertoire de --resume : remesurer")
        for rel, digest in sorted(inference.items()):
            if _sha256_file(os.path.join(origin_dir, rel)) != digest:
                raise ValueError(
                    "baseline : fichier d'inférence %s différent "
                    "du répertoire de --resume : remesurer" % rel)
    elif resume_mode == "exact":
        if not os.path.isfile(manifest_path):
            raise ValueError(
                "reprise exact sans manifeste d'origine (%s) : "
                "empreinte de baseline invérifiable, refus"
                % manifest_path)
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        stored = manifest.get("baseline_binding") or {}
        if not stored:
            # Manifeste d'une phase lancée avant baseline_binding :
            # l'appelant doit contrôler baseline_fingerprint.
            if not manifest.get("baseline_fingerprint"):
                raise ValueError(
                    "reprise exact : manifeste sans empreinte de "
                    "baseline, refus avant réécriture")
            return summary
        for key in ("baseline_file_sha256",
                    "checkpoint_state_sha256",
                    "inference_files_sha256",
                    "dev_prompt_hashes_sha256",
                    "origin_state_sha256"):
            if stored.get(key) != summary[key]:
                raise ValueError(
                    "reprise exact : %s du manifeste (%r) != "
                    "baseline fournie (%r), refus avant réécriture"
                    % (key, stored.get(key), summary[key]))
    else:
        raise ValueError("resume_mode doit être phase ou exact")
    return summary


def group_split(records, val_fraction=0.1, seed=0):
    """Découpage train/val par groupe entier (jamais par index)."""
    groups = {}
    for record in records:
        groups.setdefault(record["contrast_group"], []).append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, int(round(len(records) * val_fraction)))
    val, train_records = [], []
    for key in keys:
        if len(val) < target:
            val.extend(groups[key])
        else:
            train_records.extend(groups[key])
    if not val or not train_records:
        raise ValueError("découpage par groupe dégénéré")
    shared = ({r["contrast_group"] for r in val}
              & {r["contrast_group"] for r in train_records})
    if shared:
        raise ValueError("groupes partagés train/val : %s" % shared)
    return train_records, val


def preflight(args) -> dict:
    """Tous les contrôles avant écriture ; lève si un seul échoue."""
    from shion.bpe import ByteBPE
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    from shion_data.synthetic_v8_diversity import (
        DEV_SEED, generate_dataset, separation_report)

    if args.resume_mode not in ("phase", "exact"):
        raise ValueError("resume_mode doit être phase ou exact")
    for label, path in (("checkpoint de reprise", args.resume),
                        ("fusions BPE", args.merges),
                        ("mesure dev de référence", args.dev_baseline)):
        if not os.path.isfile(path):
            raise ValueError("%s introuvable : %s (refus avant "
                             "écriture)" % (label, path))
    with open(args.dev_baseline, encoding="utf-8") as handle:
        baseline = json.load(handle)
    results = baseline.get("results") or {}
    for label in ("v5_reference_T0.2", "greedy"):
        row = results.get(label) or {}
        if "structural_compliance" not in row or \
                "vm_faithful_dev" not in row:
            raise ValueError(
                "mesure dev de référence sans score AST/fidélité "
                "VM séparés (%s) : remesurer v5 avant entraînement"
                % label)
    if args.resume_mode == "exact":
        import numpy as _np
        with _np.load(args.resume) as _data:
            _meta = json.loads(str(_data["meta_json"][0]))
        if not isinstance(_meta.get("config"), dict):
            raise ValueError(
                "reprise exact impossible depuis un état hérité "
                "plat (meta sans config complète) : déclarer "
                "phase pour la transition v5 -> v8")
    merges_sha = ByteBPE.load(args.merges).merges_sha256()
    declared = checkpoint_merges_sha256(args.resume)
    if declared and declared != merges_sha:
        raise ValueError(
            "fusions BPE %s != checkpoint %s (refus avant écriture)"
            % (merges_sha, declared))

    prompt_hashes, output_hashes, n_eval = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    dev60, _ = generate_dataset(
        60, seed=DEV_SEED, dev=True,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    dev120, _ = generate_dataset(
        120, seed=DEV_SEED, dev=True,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    # Baseline liée renforcée (Ylan 6422957154 + 6422974184) :
    # 60 cas/lignes/compteurs, réglages exacts budget compris,
    # bundle d'inférence complet désignant --resume en phase,
    # manifeste original adjacent à l'état repris en exact.
    manifest_path = os.path.join(
        os.path.dirname(os.path.abspath(args.resume)),
        "v8_manifest.json") if args.resume_mode == "exact" else \
        os.path.join(args.out, "v8_manifest.json")
    baseline_binding = validate_bound_baseline(
        baseline, args.dev_baseline, dev60, args.resume,
        args.resume_mode, manifest_path, DEV_SEED)
    baseline_fingerprint = hashlib.sha256(
        open(args.dev_baseline, "rb").read()
        + baseline_binding["checkpoint_state_sha256"].encode()
        + baseline_binding["dev_prompt_hashes_sha256"].encode()
    ).hexdigest()
    if args.resume_mode == "exact":
        with open(manifest_path, encoding="utf-8") as handle:
            prior = json.load(handle)
        if prior.get("baseline_fingerprint") != baseline_fingerprint:
            raise ValueError(
                "exact : empreinte baseline/origine différente "
                "du manifeste original")
    guard = dev60 + dev120
    records, stats = generate_dataset(
        args.count, eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes,
        exclude_prompt_hashes={r["prompt_sha256"] for r in guard},
        exclude_code_hashes={r["code_sha256"] for r in guard},
        exclude_groups={r["contrast_group"] for r in guard})
    separation = separation_report(records, dev60)
    separation120 = separation_report(records, dev120)
    for report in (separation, separation120):
        for key in ("id_collisions", "prompt_collisions",
                    "code_collisions", "group_collisions"):
            if report[key]:
                raise ValueError(
                    "séparation train/dev rompue : %s=%d"
                    % (key, report[key]))
    train_records, val = group_split(records)
    # Écartés à seq_len mesurés AVANT entraînement : des époques
    # « complètes » exigent 0 écarté, sinon refus explicite.
    from shion.train import _raw_encoder, build_completion_examples
    encode_raw = _raw_encoder(ByteBPE.load(args.merges))
    _, train_len = build_completion_examples(
        train_records, encode_raw, SEQ_LEN)
    _, val_len = build_completion_examples(val, encode_raw, SEQ_LEN)
    if train_len["skipped_too_long"] or val_len["skipped_too_long"]:
        raise ValueError(
            "exemples écartés à seq_len=%d : train %d, val %d "
            "(max requis %d) ; époques complètes impossibles, "
            "augmenter seq_len" % (
                SEQ_LEN, train_len["skipped_too_long"],
                val_len["skipped_too_long"],
                max(train_len["max_seq_len_needed"],
                    val_len["max_seq_len_needed"])))
    return {"records": records, "stats": stats, "n_eval": n_eval,
            "lengths": {"train": train_len, "val": val_len},
            "train_records": train_records, "val": val,
            "separation_dev60": separation,
            "separation_dev120": separation120,
            "merges_sha256": merges_sha,
            "baseline_fingerprint": baseline_fingerprint,
            "baseline_binding": baseline_binding,
            "baseline": {k: {x: v[x] for x in
                             ("parse", "run", "exact_trace",
                              "vm_faithful_dev",
                              "structural_compliance", "n")}
                         for k, v in results.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shion_data.v8_train")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", default=os.path.expanduser(
        "~/workspace/runs/track-b-v8-diversity"))
    parser.add_argument("--resume", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/training_state.npz"))
    parser.add_argument("--resume-mode", default="phase",
                        choices=("phase", "exact"),
                        help="phase : v5 -> v8 (nouveau corpus) ; "
                             "exact : reprise de la même phase v8")
    parser.add_argument("--merges", default=os.path.expanduser(
        "~/workspace/runs/track-b-v5-micro/bpe_merges.json"))
    parser.add_argument("--dev-baseline", default=os.path.expanduser(
        "~/workspace/runs/track-b-v8-diversity/dev_baseline.json"))
    args = parser.parse_args(argv)

    from dataclasses import replace

    from shion.config import MICRO
    from shion.train import train
    from shion_data.v7_run import plan_training

    checked = preflight(args)
    train_records, val = checked["train_records"], checked["val"]
    plan = plan_training(len(train_records), BATCH_SIZE, 2,
                         args.epochs, SEQ_LEN, 0)
    os.makedirs(args.out, exist_ok=True)
    paths = {}
    for name, rows in (("train", train_records), ("val", val)):
        path = os.path.join(args.out, "v8_%s.jsonl" % name)
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[name] = path
    manifest = {"stats": checked["stats"],
                "train": len(train_records), "val": len(val),
                "split": "group-aware (groupes entiers)",
                "epochs": args.epochs, "resume_from": args.resume,
                "resume_mode": args.resume_mode, "lr": args.lr,
                "seq_len": SEQ_LEN, "plan": plan,
                "lengths": checked["lengths"],
                "separation_dev60": checked["separation_dev60"],
                "separation_dev120": checked["separation_dev120"],
                "dev_baseline_v5": checked["baseline"],
                "baseline_fingerprint":
                    checked["baseline_fingerprint"],
                "baseline_binding": checked["baseline_binding"],
                "merges_sha256": checked["merges_sha256"],
                "eval_filter_tasks": checked["n_eval"]}
    with open(os.path.join(args.out, "v8_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("Pool v8:", json.dumps(manifest, ensure_ascii=False),
          flush=True)

    migration = migrate_legacy_state(
        args.resume,
        os.path.join(args.out, "v5_legacy_state_migrated.npz"),
        args.merges)
    manifest["legacy_migration"] = migration
    with open(os.path.join(args.out, "v8_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("Migration état hérité:", migration, flush=True)
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    steps = (exact_remainder(args.resume)
             if args.resume_mode == "exact"
             else plan["micro_steps"])
    summary = train(
        cfg, None, args.out, steps=steps,
        seq_len=SEQ_LEN, grad_accum_steps=2, batch_size=BATCH_SIZE,
        lr=args.lr, seed=0, log_every=50, save_every=100,
        warmup_steps=25, min_lr_ratio=0.1, max_grad_norm=1.0,
        val_fraction=0.0, val_every=250, val_batches=4,
        resume_from=migration["path"],
        resume_mode=args.resume_mode,
        tokenizer_kind="bpe", merges_path=args.merges,
        dataset_jsonl=paths["train"], val_dataset_jsonl=paths["val"],
        completion_only=True, completion_length_bucket=True,
        completion_epoch_sampling=True)
    skipped = summary.get("enregistrements_ignores_train")
    print("Train v8 terminé:", summary, flush=True)
    print("Écartés à seq_len=%d : %s (époques complètes seulement "
          "si 0)" % (SEQ_LEN, skipped), flush=True)
    with open(os.path.join(args.out, "v8_train_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"summary": summary, "manifest": manifest},
                  handle, ensure_ascii=False, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
