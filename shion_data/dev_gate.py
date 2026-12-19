"""Porte dev stricte préenregistrée, fail-closed (Ylan 6424085705).

La v1 acceptait des panneaux non appariés, des lignes dupliquées,
des non-booléens (``"false"`` comptait vrai) et la disparition de
cas du dénominateur nom imposé, et aucun lanceur ne l'appelait.

v2 exige, avant tout seuil :
- un manifeste dev figé : IDs uniques, famille, empreintes
  SHA-256 consigne/code, applicabilité structure/nom par cas,
  plan d'échantillonnage figé ;
- exactement ces IDs des deux côtés (baseline = candidat),
  aucun doublon, applicabilité identique au manifeste ;
- types stricts : booléens réels (``type(x) is bool``), ``None``
  uniquement là où le manifeste déclare non applicable ;
- implications parse -> run -> fidélité VM (et structure/nom
  vrais seulement si parse) ;
- identités de rapports comparées : réglages de décodage,
  graine, versions, empreinte du manifeste, version de
  préenregistrement identiques des deux côtés.
Le lanceur qui ouvre le banc figé appelle
``require_frozen_opening`` : refus par défaut sans rapport de
porte valide et passé. Intersection rapportée par famille.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

PREREGISTRATION = {
    "version": "dev-gate-v3-2026-12-19",
    "min_dev_n": 60,
    "min_imposed_name_n": 10,
    "min_intersection": 4,
    "intersection_strictly_above_baseline": True,
    "vm_not_below_baseline": True,
    "structural_not_below_baseline": True,
    "imposed_name_full": True,
    "parse_not_below_baseline": True,
    "run_not_below_baseline": True,
    "decoding": "identical to baseline (T=0.2 reference row)",
    "per_case_rows_required": True,
    "paired_manifest_required": True,
    "strict_bool_types": True,
    "report_identity_match_required": True,
    "manifest_anchor_required": True,
    "effective_settings_anchor_required": True,
    "candidate_checkpoint_identity_required": True,
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_BOOL_FIELDS = ("parse", "run", "vm_faithful_dev")
_APPLICABLE = (("structural_compliance", "structural_applicable"),
               ("imposed_name_compliance", "imposed_name_applicable"))
_IDENTITY_KEYS = ("decoding_settings", "seed", "versions",
                  "manifest_sha256", "preregistration_version",
                  "checkpoint_identity")

# Réglages effectifs du lanceur figé, épinglés (Ylan 6424085705) :
# un rapport auto-déclaré à température 99 / budget 1 / graine 42 /
# version arbitraire est refusé, même si baseline et candidat
# concordent entre eux.
EXPECTED_EFFECTIVE_SETTINGS = {
    "decoding_settings": {"temperature": 0.2, "top_p": 0.9,
                          "repetition_penalty": 1.0,
                          "frequency_penalty": 0.0,
                          "no_repeat_ngram_size": 0,
                          "max_new_tokens": 160},
    "seed": 1234,
    "versions": {"harness": "1f7957a"},
}


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(checkpoint_dir):
    """Identité complète calculée sur le dossier évalué.

    Poids (tous les .npy + meta.json, chemins relatifs triés) et
    tokenizer (bpe_merges.json) empreintés séparément. Refus si le
    dossier n'est pas un checkpoint BPE complet.
    """
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        _fail("dossier checkpoint candidat absent: %r"
              % (checkpoint_dir,))
    meta = os.path.join(checkpoint_dir, "meta.json")
    merges = os.path.join(checkpoint_dir, "bpe_merges.json")
    if not os.path.isfile(meta):
        _fail("meta.json absent du checkpoint candidat")
    if not os.path.isfile(merges):
        _fail("bpe_merges.json absent du checkpoint candidat")
    entries = []
    for root, dirs, files in os.walk(checkpoint_dir):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".npy") or name == "meta.json":
                path = os.path.join(root, name)
                rel = os.path.relpath(path, checkpoint_dir)
                entries.append("%s:%s" % (rel, _file_sha256(path)))
    if not any(e.endswith(".npy:" + e.rsplit(":", 1)[1])
               or ".npy:" in e for e in entries):
        _fail("aucun poids .npy dans le checkpoint candidat")
    return {
        "weights_sha256": hashlib.sha256(
            "\n".join(entries).encode("utf-8")).hexdigest(),
        "tokenizer_sha256": _file_sha256(merges),
        "weight_files": len(entries),
    }


def _validate_checkpoint_identity(identity, label):
    if not isinstance(identity, dict):
        _fail("identité checkpoint absente (%s)" % label)
    for key in ("weights_sha256", "tokenizer_sha256"):
        if not isinstance(identity.get(key), str) \
                or not _HEX64.match(identity[key]):
            _fail("identité checkpoint %s: %s invalide"
                  % (label, key))
    if type(identity.get("weight_files")) is not int \
            or identity["weight_files"] <= 0:
        _fail("identité checkpoint %s: weight_files invalide"
              % label)


def _fail(msg):
    raise ValueError("dev_gate: " + msg + " (fail-closed)")


def manifest_sha256(manifest):
    canonical = json.dumps(manifest, sort_keys=True,
                           ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        _fail("manifeste dev absent ou non-objet")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        _fail("manifeste dev sans cas")
    if not isinstance(manifest.get("sampling_plan"), dict) \
            or not manifest["sampling_plan"]:
        _fail("plan d'échantillonnage figé absent du manifeste")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            _fail("cas de manifeste non-objet")
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            _fail("ID de cas absent/non-chaîne")
        if cid in seen:
            _fail("ID de cas dupliqué dans le manifeste: %s" % cid)
        seen.add(cid)
        if not isinstance(case.get("family"), str) \
                or not case["family"]:
            _fail("famille absente pour %s" % cid)
        for key in ("prompt_sha256", "code_sha256"):
            if not isinstance(case.get(key), str) \
                    or not _HEX64.match(case[key]):
                _fail("empreinte %s invalide pour %s" % (key, cid))
        for _, app_key in _APPLICABLE:
            if type(case.get(app_key)) is not bool:
                _fail("%s non-booléen strict pour %s" % (app_key, cid))
    return {c["id"]: c for c in cases}


def _validate_rows(rows, label, cases):
    if not isinstance(rows, list) or not rows:
        _fail("lignes par cas absentes (%s) : agrégats seuls "
              "refusés" % label)
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            _fail("ligne non-objet (%s)" % label)
        rid = row.get("id")
        if not isinstance(rid, str) or rid not in cases:
            _fail("ID hors manifeste (%s): %r" % (label, rid))
        if rid in seen:
            _fail("ID dupliqué (%s): %s" % (label, rid))
        seen.add(rid)
        case = cases[rid]
        for key in _BOOL_FIELDS:
            if type(row.get(key)) is not bool:
                _fail("champ %s non-booléen strict (%s, %s): %r"
                      % (key, label, rid, row.get(key)))
        for key, app_key in _APPLICABLE:
            if key not in row:
                _fail("champ %s absent (%s, %s)" % (key, label, rid))
            if case[app_key]:
                if type(row[key]) is not bool:
                    _fail("%s applicable mais non-booléen strict "
                          "(%s, %s): %r" % (key, label, rid, row[key]))
            elif row[key] is not None:
                _fail("%s non applicable mais renseigné (%s, %s)"
                      % (key, label, rid))
        if row["run"] and not row["parse"]:
            _fail("implication violée run sans parse (%s, %s)"
                  % (label, rid))
        if row["vm_faithful_dev"] and not row["run"]:
            _fail("implication violée fidélité sans run (%s, %s)"
                  % (label, rid))
        for key, _ in _APPLICABLE:
            if row[key] is True and not row["parse"]:
                _fail("implication violée %s sans parse (%s, %s)"
                      % (key, label, rid))
    if seen != set(cases):
        _fail("panneau %s != manifeste (manquants %s, en trop %s)"
              % (label, sorted(set(cases) - seen),
                 sorted(seen - set(cases))))
    return {r["id"]: r for r in rows}


def _validate_identity(identity, label, expected_manifest_sha):
    if not isinstance(identity, dict):
        _fail("identité de rapport absente (%s)" % label)
    for key in _IDENTITY_KEYS:
        if key not in identity:
            _fail("identité %s sans %s" % (label, key))
    if identity["manifest_sha256"] != expected_manifest_sha:
        _fail("identité %s: empreinte manifeste != manifeste fourni"
              % label)
    if identity["preregistration_version"] != \
            PREREGISTRATION["version"]:
        _fail("identité %s: version de préenregistrement %r != %r"
              % (label, identity["preregistration_version"],
                 PREREGISTRATION["version"]))
    if type(identity["seed"]) is not int:
        _fail("identité %s: graine non-entière" % label)
    if not isinstance(identity["decoding_settings"], dict) \
            or not identity["decoding_settings"]:
        _fail("identité %s: réglages de décodage absents" % label)
    if not isinstance(identity["versions"], dict) \
            or not identity["versions"]:
        _fail("identité %s: versions absentes" % label)
    for key, expected in EXPECTED_EFFECTIVE_SETTINGS.items():
        if identity[key] != expected:
            _fail("identité %s: %s %r != réglages effectifs "
                  "épinglés %r" % (label, key, identity[key],
                                   expected))
    _validate_checkpoint_identity(identity["checkpoint_identity"],
                                  label)


def _summarize(by_id, cases):
    rows = list(by_id.values())
    imposed = [r for r in rows
               if r["imposed_name_compliance"] is not None]
    structural = [r for r in rows
                  if r["structural_compliance"] is not None]
    by_family = {}
    for rid, row in by_id.items():
        fam = cases[rid]["family"]
        slot = by_family.setdefault(
            fam, {"n": 0, "intersection_vm_structural": 0})
        slot["n"] += 1
        if row["vm_faithful_dev"] \
                and row["structural_compliance"] is True:
            slot["intersection_vm_structural"] += 1
    return {
        "n": len(rows),
        "parse": sum(1 for r in rows if r["parse"]),
        "run": sum(1 for r in rows if r["run"]),
        "vm_faithful_dev": sum(1 for r in rows
                               if r["vm_faithful_dev"]),
        "structural_compliance": sum(
            1 for r in structural if r["structural_compliance"]),
        "structural_n": len(structural),
        "intersection_vm_structural": sum(
            1 for r in rows if r["vm_faithful_dev"]
            and r["structural_compliance"] is True),
        "imposed_name_compliance": sum(
            1 for r in imposed if r["imposed_name_compliance"]),
        "imposed_name_n": len(imposed),
        "intersection_by_family": by_family,
    }


def strict_dev_gate(baseline_rows, after_rows, manifest=None,
                    baseline_identity=None, after_identity=None,
                    preregistration=PREREGISTRATION):
    """Porte préenregistrée v2 ; lève sur toute entrée invalide."""
    if preregistration != PREREGISTRATION:
        _fail("préenregistrement différent de celui figé")
    cases = validate_manifest(manifest)
    sha = manifest_sha256(manifest)
    _validate_identity(baseline_identity, "baseline", sha)
    _validate_identity(after_identity, "after", sha)
    for key in _IDENTITY_KEYS:
        if key == "checkpoint_identity":
            continue  # baseline != candidat par construction
        if baseline_identity[key] != after_identity[key]:
            _fail("identités baseline/candidat différentes sur %s"
                  % key)
    base = _summarize(_validate_rows(baseline_rows, "baseline",
                                     cases), cases)
    after = _summarize(_validate_rows(after_rows, "after", cases),
                       cases)
    checks = {
        "dev_n_sufficient":
            after["n"] >= preregistration["min_dev_n"],
        "intersection_strictly_up":
            after["intersection_vm_structural"]
            > base["intersection_vm_structural"],
        "intersection_at_least_min":
            after["intersection_vm_structural"]
            >= preregistration["min_intersection"],
        "vm_not_below":
            after["vm_faithful_dev"] >= base["vm_faithful_dev"],
        "structural_not_below":
            after["structural_compliance"]
            >= base["structural_compliance"],
        "imposed_name_full":
            after["imposed_name_n"]
            >= preregistration["min_imposed_name_n"]
            and after["imposed_name_compliance"]
            == after["imposed_name_n"],
        "parse_not_below": after["parse"] >= base["parse"],
        "run_not_below": after["run"] >= base["run"],
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "baseline": base,
        "after": after,
        "manifest_sha256": sha,
        "preregistration": dict(preregistration),
        "frozen_opening_allowed": passed,
    }


def require_frozen_opening(gate_report, *,
                           expected_manifest_sha256=None,
                           effective_settings=None,
                           candidate_checkpoint_identity=None):
    """Point d'entrée du lanceur figé : refus par défaut, ancré.

    Ancrages obligatoires, indépendants du rapport (Ylan
    6424085705) : empreinte du manifeste enregistrée avant le run,
    réglages effectifs du lanceur, identité du checkpoint candidat
    calculée par le lanceur sur le dossier évalué. Sans l'un des
    trois, ou en cas de désaccord, le banc reste fermé.
    """
    if not isinstance(gate_report, dict):
        _fail("rapport de porte absent : banc figé fermé par défaut")
    if not isinstance(expected_manifest_sha256, str) \
            or not _HEX64.match(expected_manifest_sha256):
        _fail("ancre manifeste absente/invalide : empreinte "
              "enregistrée indépendamment requise")
    if effective_settings != EXPECTED_EFFECTIVE_SETTINGS:
        _fail("réglages effectifs du lanceur != réglages épinglés")
    _validate_checkpoint_identity(candidate_checkpoint_identity,
                                  "candidate-anchor")
    gate = strict_dev_gate(
        gate_report.get("baseline_rows"),
        gate_report.get("after_rows"),
        manifest=gate_report.get("manifest"),
        baseline_identity=gate_report.get("baseline_identity"),
        after_identity=gate_report.get("after_identity"))
    if gate["manifest_sha256"] != expected_manifest_sha256:
        _fail("manifeste du rapport != ancre enregistrée avant "
              "le run (auto-déclaré refusé)")
    after_id = gate_report.get("after_identity") or {}
    if after_id.get("checkpoint_identity") != \
            candidate_checkpoint_identity:
        _fail("checkpoint candidat du rapport != identité "
              "calculée par le lanceur sur le dossier évalué")
    if not gate["passed"]:
        _fail("porte dev non passée %s : banc figé fermé"
              % {k: v for k, v in gate["checks"].items() if not v})
    return gate


def load_gate_report(path):
    if not path:
        _fail("aucun rapport de porte fourni : banc figé fermé "
              "par défaut")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
