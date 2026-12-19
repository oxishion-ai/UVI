"""Porte dev stricte préenregistrée, fail-closed (Ylan 6424057408).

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
import re

PREREGISTRATION = {
    "version": "dev-gate-v2-2026-12-19",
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
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_BOOL_FIELDS = ("parse", "run", "vm_faithful_dev")
_APPLICABLE = (("structural_compliance", "structural_applicable"),
               ("imposed_name_compliance", "imposed_name_applicable"))
_IDENTITY_KEYS = ("decoding_settings", "seed", "versions",
                  "manifest_sha256", "preregistration_version")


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


def require_frozen_opening(gate_report):
    """Point d'entrée du lanceur figé : refus par défaut.

    ``gate_report`` doit contenir manifest, baseline_rows,
    after_rows, baseline_identity, after_identity ; la porte est
    recalculée ici (aucun booléen « passed » précalculé n'est cru).
    """
    if not isinstance(gate_report, dict):
        _fail("rapport de porte absent : banc figé fermé par défaut")
    gate = strict_dev_gate(
        gate_report.get("baseline_rows"),
        gate_report.get("after_rows"),
        manifest=gate_report.get("manifest"),
        baseline_identity=gate_report.get("baseline_identity"),
        after_identity=gate_report.get("after_identity"))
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
