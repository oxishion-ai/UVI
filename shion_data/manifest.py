"""shion_data/manifest.py — schéma + validateur du manifeste de corpus Shion.

Le manifeste (``corpus_manifest.json``) est la source de vérité sur la
provenance et la licence de chaque source de données envisagée pour
entraîner Shion (Track B). Règle de base, volontairement conservatrice :
une source n'est entraînable que si sa licence est explicitement dans
l'allowlist compatible GPLv3 ci-dessous. Tout le reste — licence
inconnue, absente, NC, ND, ou « par fichier » non filtrée — est bloqué
pour l'entraînement jusqu'à décision explicite d'Axel.

Politique d'Axel (18 déc. 2026) — sources autorisées UNIQUEMENT :
synthétique vérifié, fichiers d'Axel lui-même, licences permissives
(domaine public / CC0 / MIT / Apache-2.0 / BSD) ou GPLv3.
  - domaine public / CC0 / MIT / Apache-2.0 / BSD / GPL-3.0 (licence du
    projet) : ``allowed``.
  - CC-BY-SA : EXCLUE par Axel (contraintes share-alike sur les poids
    de Shion) : ``blocked``, jamais entraînable.
  - CC-BY, Licence Ouverte (Etalab), PSF et toute autre licence à
    attribution hors liste ci-dessus : ``blocked`` également.
  - NC / ND (toute variante CC), licence inconnue ou absente, licences
    « par fichier » non filtrées : bloquées pour l'entraînement
    (``blocked`` ou ``unknown`` ; jamais ``allowed*``).

Provenance du corpus historique (déclaration d'Axel, 18 déc. 2026) :
``shion/corpus/*.txt`` = textes et exemples écrits par Axel pour UVI /
générés lors des premiers tests, donc son matériel, sous GPLv3 du
dépôt. MAIS Axel interdit de l'entraîner (modèle ET tokenizer) : il
contient les anciennes faiblesses et motifs dépassés d'UVI et
réapprendrait ces erreurs à Shion. Statut d'usage :
``deprecated_do_not_train`` — jamais entraînable malgré la licence.

Schéma d'une entrée (voir REQUIRED_FIELDS) :
  id, title, source_type (synthetic|in_repo|external_candidate), url
  (null pour les sources locales), license, license_status
  (allowed|allowed_with_attribution|blocked|unknown),
  attribution_required (bool), language, approx_size (octets int pour
  les sources locales, chaîne d'estimation pour les candidates),
  sha256 (optionnel, absent/null pour les candidates non récupérées),
  retrieved (bool), notes, usage_status (optionnel :
  trainable|deprecated_do_not_train|blocked ; absent = déduit de la
  licence).

Usage CLI :
  python -m shion_data.manifest validate shion_data/corpus_manifest.json
Code de sortie non nul si erreurs (les avertissements ne bloquent pas).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

SOURCE_TYPES = {"synthetic", "in_repo", "external_candidate"}
LICENSE_STATUSES = {"allowed", "allowed_with_attribution", "blocked", "unknown"}
USAGE_STATUSES = {"trainable", "deprecated_do_not_train", "blocked"}
REQUIRED_FIELDS = (
    "id", "title", "source_type", "url", "license", "license_status",
    "attribution_required", "language", "approx_size", "retrieved", "notes",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _norm_license(license_str: str) -> str:
    return re.sub(r"[\s_]+", "-", license_str.strip().lower())


def classify_license(license_str: Any) -> str:
    """Classe une licence : allowed / blocked / unknown (politique Axel).

    L'ordre des tests compte : CC-BY-SA avant CC-BY, NC/ND avant tout
    le reste des variantes CC.
    """
    if not isinstance(license_str, str) or not license_str.strip():
        return "unknown"
    lic = _norm_license(license_str)
    if lic in {"unknown", "none", "no-license", "unlicensed", "proprietary",
               "all-rights-reserved"} or "per-file" in lic or "per-source" in lic \
            or lic.startswith("various"):
        return "unknown"
    # NC / ND : jamais entraînables, quelle que soit la variante.
    if re.search(r"(^|-)nc(-|$)|noncommercial|non-commercial", lic) or \
            re.search(r"(^|-)nd(-|$)|noderivatives|no-derivatives", lic):
        return "blocked"
    # CC-BY-SA exclue par Axel (share-alike sur les poids) ; CC-BY,
    # Licence Ouverte et PSF sont hors de sa liste de sources
    # autorisées : bloquées aussi, pas seulement signalées.
    if "cc-by-sa" in lic or "cc-by-sharealike" in lic or "share-alike" in lic:
        return "blocked"
    if lic.startswith("cc-by"):
        return "blocked"
    if "licence-ouverte" in lic or "open-licence" in lic or "etalab" in lic:
        return "blocked"
    if lic.startswith("psf") or "python-software-foundation" in lic:
        return "blocked"
    if "public-domain" in lic or lic.startswith("cc0") or lic == "mit" \
            or lic.startswith("mit-") or lic.startswith("apache-2") \
            or lic.startswith("bsd") or lic.startswith("gpl-3") \
            or lic.startswith("gplv3") or lic.startswith("lgpl-3"):
        return "allowed"
    return "unknown"


def is_trainable(entry: Dict[str, Any]) -> bool:
    """Vrai seulement si licence autorisée, source récupérée, et usage
    non déprécié/bloqué (le corpus historique d'Axel est GPLv3 mais
    deprecated_do_not_train : jamais entraînable)."""
    if entry.get("usage_status") in {"deprecated_do_not_train", "blocked"}:
        return False
    return bool(entry.get("retrieved")) and \
        entry.get("license_status") == "allowed" and \
        classify_license(entry.get("license")) == "allowed"


def validate_manifest(data: Any) -> Tuple[List[str], List[str]]:
    """Valide un manifeste. Retourne (erreurs, avertissements).

    ``data`` : dict avec une liste ``entries``, ou directement la liste.
    """
    errors: List[str] = []
    warnings: List[str] = []
    if isinstance(data, dict):
        entries = data.get("entries")
        if not isinstance(entries, list):
            return (["manifeste: clé 'entries' absente ou non-liste"], warnings)
    elif isinstance(data, list):
        entries = data
    else:
        return (["manifeste: type inattendu %r (dict ou liste attendu)"
                 % type(data).__name__], warnings)

    seen_ids: Counter = Counter()
    for idx, entry in enumerate(entries):
        where = "entries[%d]" % idx
        if not isinstance(entry, dict):
            errors.append("%s: entrée non-dict" % where)
            continue
        eid = entry.get("id")
        if isinstance(eid, str) and eid:
            where = "entrée %r" % eid
            seen_ids[eid] += 1
        for field in REQUIRED_FIELDS:
            if field not in entry:
                errors.append("%s: champ requis manquant %r" % (where, field))
        if not isinstance(eid, str) or not eid.strip():
            errors.append("%s: 'id' doit être une chaîne non vide" % where)
        for field in ("title", "license", "language", "notes"):
            if field in entry and (not isinstance(entry[field], str)
                                   or not entry[field].strip()):
                errors.append("%s: %r doit être une chaîne non vide" % (where, field))
        if entry.get("source_type") not in SOURCE_TYPES:
            errors.append("%s: source_type %r hors %s"
                          % (where, entry.get("source_type"), sorted(SOURCE_TYPES)))
        usage = entry.get("usage_status")
        if usage is not None and usage not in USAGE_STATUSES:
            errors.append("%s: usage_status %r hors %s"
                          % (where, usage, sorted(USAGE_STATUSES)))
        status = entry.get("license_status")
        if status not in LICENSE_STATUSES:
            errors.append("%s: license_status %r hors %s"
                          % (where, status, sorted(LICENSE_STATUSES)))
        for field in ("attribution_required", "retrieved"):
            if field in entry and not isinstance(entry[field], bool):
                errors.append("%s: %r doit être un booléen" % (where, field))
        url = entry.get("url")
        if url is not None and (not isinstance(url, str)
                                or not url.startswith(("http://", "https://"))):
            errors.append("%s: url %r invalide (null ou http(s)://…)" % (where, url))
        if entry.get("source_type") == "external_candidate" and not url:
            warnings.append("%s: candidate externe sans URL (TODO-verify)"
                            % where)
        size = entry.get("approx_size")
        if not ((isinstance(size, int) and not isinstance(size, bool) and size > 0)
                or (isinstance(size, str) and size.strip())):
            errors.append("%s: approx_size %r invalide (int > 0 ou chaîne "
                          "d'estimation)" % (where, size))
        sha = entry.get("sha256")
        if sha is not None:
            if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                errors.append("%s: sha256 %r invalide (64 hex minuscules)"
                              % (where, sha))
            elif not entry.get("retrieved"):
                warnings.append("%s: sha256 présent mais retrieved=false" % where)
        elif entry.get("retrieved") and entry.get("source_type") != "external_candidate":
            warnings.append("%s: source locale récupérée sans sha256" % where)

        # Cohérence licence <-> statut (cœur de l'allowlist).
        cls = classify_license(entry.get("license"))
        if cls == "blocked":
            if status != "blocked":
                errors.append("%s: licence %r exclue par la politique "
                              "d'Axel (CC-BY-SA/CC-BY/NC/ND/…) : doit être "
                              "'blocked', pas %r"
                              % (where, entry.get("license"), status))
        elif cls == "unknown":
            if status in {"allowed", "allowed_with_attribution"}:
                errors.append("%s: licence %r inconnue/non filtrée : statut "
                              "%r interdit, bloquée pour l'entraînement "
                              "jusqu'à confirmation" % (where, entry.get("license"), status))
            else:
                warnings.append("%s: licence %r inconnue/non filtrée : "
                                "bloquée pour l'entraînement jusqu'à "
                                "confirmation d'origine/licence"
                                % (where, entry.get("license")))
        elif cls == "allowed":
            if status != "allowed":
                errors.append("%s: licence allowlistée %r : statut attendu "
                              "'allowed', pas %r"
                              % (where, entry.get("license"), status))
        if entry.get("attribution_required") is True and status == "allowed":
            warnings.append("%s: attribution_required=true mais statut "
                            "'allowed' (attendu 'allowed_with_attribution')"
                            % where)

    for eid, count in seen_ids.items():
        if count > 1:
            errors.append("id dupliqué %r (%d occurrences)" % (eid, count))
    return errors, warnings


def load_manifest(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shion_data.manifest",
        description="Valide un manifeste de corpus Shion (licences/provenance).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_validate = sub.add_parser("validate", help="valider un manifeste JSON")
    p_validate.add_argument("path", help="chemin du manifeste JSON")
    args = parser.parse_args(argv)

    if args.command == "validate":
        try:
            data = load_manifest(args.path)
        except (OSError, json.JSONDecodeError) as exc:
            print("ERREUR: impossible de lire %s : %s" % (args.path, exc),
                  file=sys.stderr)
            return 2
        entries = data.get("entries", []) if isinstance(data, dict) else data
        errors, warnings = validate_manifest(data)
        for warning in warnings:
            print("AVERTISSEMENT: %s" % warning)
        for error in errors:
            print("ERREUR: %s" % error)
        by_status = Counter(e.get("license_status") for e in entries
                            if isinstance(e, dict))
        by_type = Counter(e.get("source_type") for e in entries
                          if isinstance(e, dict))
        trainable = sum(1 for e in entries if isinstance(e, dict) and is_trainable(e))
        print("%d entrées | par statut: %s | par type: %s | entraînables "
              "(récupérées + allowlist): %d"
              % (len(entries), dict(sorted(by_status.items(), key=lambda kv: str(kv[0]))),
                 dict(sorted(by_type.items(), key=lambda kv: str(kv[0]))), trainable))
        if errors:
            print("INVALIDE: %d erreur(s), %d avertissement(s)"
                  % (len(errors), len(warnings)))
            return 1
        print("VALIDE: 0 erreur, %d avertissement(s)" % len(warnings))
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
