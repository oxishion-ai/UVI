"""Audit local de score_triplet. Sortie agrégée, sans modèle ni écriture."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import uvi_engine as engine
from shion_data.dev_evaluator import extract_code
from shion_data.triplet_diagnostic_panel import (
    generate_panel, manifest_sha256, panel_manifest, score_triplet,
)

MANIFEST = (Path(__file__).with_name("data")
            / "triplet_diagnostic_panel_manifest.json")
RENAME = ("autre", "total_test", "premier_seul")
SCOPE = {"call_only", "triplet_combined"}


def destination_ok(text):
    """Filtre expérimental pour ce lot, appliqué après full_compliance."""
    parser = engine.UVIParser(engine.UVILexer())
    nodes = parser.parse_program(extract_code(text).splitlines())
    calls = [node for node in nodes if isinstance(node, engine.CallNode)]
    return len(calls) >= 2 and all(node.dest == "aire" for node in calls)


def variants(record):
    text = record["messages"][2]["content"]
    if "dans `aire`" not in record["messages"][1]["content"]:
        raise ValueError("Revoir le contrat de destination du lot")
    yield "reference", text
    if record["category"] not in SCOPE:
        return

    # Les deux autres familles fournissent déjà les appels dans le squelette.
    call = re.compile(r"^(CALL \w+\()(\d+), (\d+)(\) -> aire)$", re.M)
    matches = list(call.finditer(text))
    if (len(matches) != 2 or text.count("! aire") != 2
            or len(re.findall(r"\baire\b", text)) != 4
            or any(m[2] == m[3] for m in matches)):
        raise ValueError("Forme des appels modifiée, revoir les mutations")

    yield "espaces", text.replace("! aire", "!   aire")
    for name in ("autre", "total_test"):
        yield name, re.sub(r"\baire\b", name, text)
    yield "premier_seul", re.sub(r"\baire\b", "autre", text, count=2)
    yield "affichage_incoherent", text.replace("! aire", "! autre")
    yield "arguments_inverses", call.sub(r"\1\3, \2\4", text)
    first = matches[0]
    yield "appel_en_plus", (text[:first.start()] + first[0] + "\n"
                            + text[first.start():])


def audit():
    records = generate_panel()
    anchor = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest = panel_manifest(records)
    digest = manifest_sha256(manifest)
    if manifest != anchor["manifest"] or digest != anchor["manifest_sha256"]:
        raise ValueError("Le lot régénéré diffère du manifeste versionné")
    sizes = Counter(r["category"] for r in records)
    if len(records) != 12 or any(sizes[c] != 3 for c in SCOPE):
        raise ValueError("Périmètre du lot inattendu")

    counts = {}
    for record in records:
        seen = set()
        for label, candidate in variants(record):
            if candidate in seen:
                raise ValueError("Mutation sans effet ou dupliquée")
            seen.add(candidate)
            row = score_triplet(record, candidate)
            full = row["full_compliance"]
            filtered = full and destination_ok(candidate)
            totals = counts.setdefault(label, Counter())
            totals.update(n=1, vm=int(row["vm_faithful_dev"]),
                          full=int(full), full_avec_aire=int(filtered))
    return {"manifest_sha256": digest, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Échouer si un renommage interdit est accepté")
    args = parser.parse_args()
    result = audit()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    counts = result["counts"]
    for key in ("reference", "espaces"):
        if counts[key]["full_avec_aire"] != counts[key]["n"]:
            raise RuntimeError("Référence ou variante de mise en forme rejetée")
    if counts["affichage_incoherent"]["full"]:
        raise RuntimeError("Le témoin à affichage erroné a été accepté")
    for key in RENAME:
        if counts[key]["full_avec_aire"]:
            raise RuntimeError("Le filtre laisse passer un renommage")
    return int(args.check and any(counts[key]["full"] for key in RENAME))


if __name__ == "__main__":
    raise SystemExit(main())
