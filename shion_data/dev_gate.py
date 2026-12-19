"""Porte dev stricte préenregistrée (revue Ylan 6423671788).

Remplace, pour tout lot ultérieur, l'ancienne porte v9 qui pouvait
laisser passer un recul de fidélité VM si la structure montait.
Seuils figés dans DEV_GATE_PREREGISTRATION.md AVANT tout
entraînement du prochain lot ; les modifier après avoir vu le dev
« après » invalide la porte (nouveau préenregistrement requis).

La porte exige SIMULTANÉMENT, à décodage identique, sur un dev de
familles distinctes jamais entraîné, lignes par cas obligatoires
(les seuls compteurs agrégés sont refusés, fail-closed) :
- intersection VM fidèle + structure imposée strictement
  supérieure à la baseline ET >= 4 cas ;
- fidélité VM au moins égale à la baseline ;
- structure au moins égale à la baseline (aucun échange
  structure contre fidélité, ni l'inverse) ;
- nom imposé copié sur tous les cas à fonction (n >= 10) ;
- exécution non dégradée : parse et run au moins égaux à la
  baseline.
Le banc figé ne s'ouvre que si tout passe.
"""
from __future__ import annotations

PREREGISTRATION = {
    "version": "dev-gate-v1-2026-12-19",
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
}


def _summarize(rows, label):
    if not rows:
        raise ValueError(
            "dev_gate: lignes par cas absentes (%s) : compteurs "
            "agrégés seuls refusés, fail-closed" % label)
    required = ("parse", "run", "vm_faithful_dev",
                "structural_compliance", "imposed_name_compliance")
    for row in rows:
        for key in required:
            if key not in row:
                raise ValueError(
                    "dev_gate: champ %s absent d'une ligne %s"
                    % (key, label))
    imposed = [r for r in rows
               if r["imposed_name_compliance"] is not None]
    return {
        "n": len(rows),
        "parse": sum(1 for r in rows if r["parse"]),
        "run": sum(1 for r in rows if r["run"]),
        "vm_faithful_dev": sum(1 for r in rows
                               if r["vm_faithful_dev"]),
        "structural_compliance": sum(
            1 for r in rows if r["structural_compliance"]),
        "intersection_vm_structural": sum(
            1 for r in rows if r["vm_faithful_dev"]
            and r["structural_compliance"]),
        "imposed_name_compliance": sum(
            1 for r in imposed if r["imposed_name_compliance"]),
        "imposed_name_n": len(imposed),
    }


def strict_dev_gate(baseline_rows, after_rows,
                    preregistration=PREREGISTRATION):
    """Évalue la porte préenregistrée ; ne lève que sur entrée
    invalide, sinon retourne passé/échoué avec chaque contrôle."""
    base = _summarize(baseline_rows, "baseline")
    after = _summarize(after_rows, "after")
    if base["n"] != after["n"]:
        raise ValueError(
            "dev_gate: dev baseline n=%d != after n=%d"
            % (base["n"], after["n"]))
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
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "baseline": base,
        "after": after,
        "preregistration": dict(preregistration),
        "frozen_opening_allowed": all(checks.values()),
    }
