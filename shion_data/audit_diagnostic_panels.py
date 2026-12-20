"""Audit indépendant de deux lots de développement. Aucune inférence."""
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import uvi_engine as engine
from shion_data import loop_failure_diagnostic_dry_run as dry
from shion_data import triplet_diagnostic_panel as triplet
from shion_data.dev_evaluator import extract_code
from shion_data.qwen_micro_comparison_evaluator import imposed_signature, score
from shion_data.synthetic import verify_code


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(record):
    return record["messages"][2]["content"]


def edited(text, old, new):
    require(text.count(old) == 1 and old != new, "Mutation ambiguë")
    return text.replace(old, new)


def loop_expected(args):
    """Calcul indépendant des résultats pour des entiers strictement positifs."""
    if len(args) == 2:
        stock, step = args
        return (stock + step - 1) // step
    total, rounds, limit = args
    for _ in range(rounds):
        total += 3 if total < limit else -2
    return total


def probe(record, text, args):
    name, _ = imposed_signature(record)
    code = extract_code(text).rstrip() + "\n"
    code += "CALL {}({}) -> audit_val\n! audit_val\n".format(
        name, ", ".join(map(str, args)))
    expected = record["expected_output"] + [str(loop_expected(args))]
    result = verify_code(code, expected)
    require(result["parse"] and result["run"] and result["vm_agree"],
            "Sonde inexécutable ou désaccord interpréteur / VM")
    require(result["actual_output"][:-1] == record["expected_output"],
            "Les sorties initiales ont changé")
    return result["output_match"]


def audit_parameters(loops):
    totals = {}
    for record in loops:
        text = reference(record)
        _, params = imposed_signature(record)
        original = record["semantic_check"]["args"]
        require(probe(record, text, original), "Contrôle initial incorrect")
        for index in range(1, len(params)):
            parameter = params[index]
            # Conserver la signature et les appels. Seul le corps varie.
            header, sep, body = text.partition(" ->\n")
            args_seen = re.findall(r"^CALL \w+\(([^)]+)\)", text, re.M)
            require(len(args_seen) == 2 and all(
                int(pair.split(",")[index]) == original[index] for pair in args_seen
            ), "Le paramètre testé varie déjà dans les appels")
            body, n = re.subn(r"\b" + re.escape(parameter) + r"\b",
                              str(original[index]), body)
            require(sep and n == 1, "Structure de référence inattendue")
            mutant = header + sep + body
            row = score(record, mutant)
            counts = totals.setdefault(parameter, Counter())
            counts.update(variants=1, accepted=int(row["full_compliance"]))
            errors = 0
            by_delta = {}
            for delta in range(1, 6):
                args = list(original)
                args[index] += delta
                require(probe(record, text, args), "Référence invalide")
                failed = int(not probe(record, mutant, args))
                errors += failed
                by_delta[f"wrong_plus_{delta}"] = failed
            counts.update(by_delta)
            counts.update(probes=5, reference_ok=5, wrong=errors,
                          caught=int(errors > 0),
                          accepted_and_wrong=int(row["full_compliance"]
                                                 and errors > 0))
    return totals


def direct_prints(text):
    """Témoin strict pour les deux appels directs de ce lot uniquement."""
    parser = engine.UVIParser(engine.UVILexer())
    nodes = parser.parse_program(extract_code(text).splitlines())
    top = [node for node in nodes if not isinstance(node, engine.DefNode)]
    return len(top) == 4 and all(
        isinstance(call, engine.CallNode) and call.dest == "aire"
        and isinstance(out, engine.PrintNode) and out.expr.strip() == call.dest
        for call, out in zip(top[::2], top[1::2]))


def triplet_variants(record):
    text = reference(record)
    category = record["category"]
    if category in ("triplet_combined", "call_only"):
        literal = "! " + record["expected_output"][0]
        yield "affichage_litteral", text.replace("! aire", literal, 1)
        wrong, n = re.subn(r"CALL (\w+)\(.+?\) -> aire", r"CALL \1(1, 1) -> aire",
                           text, count=1)
        require(n == 1 and wrong != text, "Premier appel inchangé")
        yield "mauvais_appel", wrong
        yield "mauvais_appel_masque", wrong.replace("! aire", literal, 1)
        yield "espaces", text.replace("! aire", "!   aire")
    if category == "triplet_combined":
        unused, n = re.subn(
            r"    surface = largeur \* hauteur\n    surface = surface \+ (\d+)\n"
            r"    _retour = surface", r"    inutile = largeur\n"
            r"    _retour = largeur * hauteur + \1", text)
        require(n == 1, "Corps de référence inattendu")
        yield "intermediaire_inutilise", unused
    if category == "retour_only":
        yield "recalcul_dans_retour", edited(
            text, "_retour = surface",
            "surface = surface + 1\n    _retour = surface - 1")
    if category == "assignment_only":
        yield "retour_dans_assignation", edited(
            text, "_retour = surface", "_retour = 0\n    _retour = surface")


def audit_triplet(records):
    counts = {}
    for record in records:
        text = reference(record)
        require(direct_prints(text), "Le filtre a perdu une référence")
        for label, candidate in triplet_variants(record):
            require(candidate != text, "Mutation sans effet")
            row = triplet.score_triplet(record, candidate)
            if label == "mauvais_appel":
                require(not row["vm_faithful_dev"], "Témoin non discriminant")
            filtered = row["full_compliance"] and direct_prints(candidate)
            counts.setdefault(label, Counter()).update(
                n=1, full=int(row["full_compliance"]),
                component=int(row["component_diagnostic"]),
                preserved=int(row["provided_parts_preserved"]),
                full_and_direct=int(filtered))
    return counts


def audit_extraction(loops, records):
    result = {}
    panels = (("boucles", loops, score),
              ("triplet", records, triplet.score_triplet))
    for panel, items, scorer in panels:
        counts = result[panel] = {}
        for record in items:
            text = reference(record)
            code = extract_code(text)
            require(code != text, "Bloc de référence introuvable")
            cases = {
                "reference": text, "vide": "",
                "bloc_crlf": text.replace("\n", "\r\n"),
                "code_nu_crlf": code.replace("\n", "\r\n"),
                "balise_majuscule": text.replace("uvi\n", "UVI\n", 1),
                "deux_blocs": text + "\n" + text,
            }
            for label, candidate in cases.items():
                row = scorer(record, candidate)
                counts.setdefault(label, Counter()).update(
                    n=1, parse=int(row["parse"]), full=int(row["full_compliance"]))
            normalized = cases["bloc_crlf"].replace("\r\n", "\n")
            require(scorer(record, normalized)["full_compliance"],
                    "Référence normalisée rejetée")
    return result


def audit_journal(loops, anchor):
    # Le chemin normal relit le manifeste avant d'appeler run_dry_run.
    normal = dry.run_dry_run(loops, anchor)
    schedule = anchor["manifest"]["condition_schedule"]
    require(len(normal["journal"]) == len(schedule) == 12, "Journal incomplet")
    for number, (row, entry) in enumerate(zip(normal["journal"], schedule), 1):
        require(row["fake"] and not row["scored"] and row["sequence"] == number
                and all(row[k] == entry[k] for k in entry), "Journal divergent")

    cases = {}
    for label in ("manifest_sha256", "protocol_sha256", "case", "schedule"):
        copy = deepcopy(anchor)
        manifest = copy["manifest"]
        if label == "case":
            manifest["cases"][0]["code_sha256"] = "0" * 64
        elif label == "schedule":
            manifest["condition_schedule"][0]["prompt_sha256"] = "0" * 64
        elif label == "protocol_sha256":
            manifest[label] = "0" * 64
        else:
            copy[label] = "0" * 64
        require(copy != anchor, "Copie inchangée")

        # Même entrée incohérente, via le chargeur puis en appel direct.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(json.dumps(copy), encoding="utf-8")
            try:
                dry.load_loop_panel(str(path))
            except ValueError as exc:
                if "ancre" not in str(exc):
                    raise
                refused = True
            else:
                refused = False

        calls = 0

        def fake(request):
            nonlocal calls
            calls += 1
            return dry.fake_backend(request)

        try:
            dry.run_dry_run(loops, copy, backend=fake)
        except ValueError:
            rejected = True
        else:
            rejected = False
        cases[label] = dict(loader_refused=refused, direct_refused=rejected,
                            fake_calls=calls)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "journal.json"
        dry.write_journal(normal, str(path))
        try:
            dry.write_journal({}, str(path))
        except FileExistsError:
            require(json.loads(path.read_text(encoding="utf-8")) == normal,
                    "Journal réécrit")
        else:
            raise ValueError("Écrasement du journal accepté")
    return {"verified_fake_rows": len(schedule), "overwrite_refused": True,
            "inconsistent_inputs": cases}


def audit():
    loops, loop_anchor = dry.load_loop_panel()
    path = (Path(__file__).with_name("data")
            / "triplet_diagnostic_panel_manifest.json")
    anchor = json.loads(path.read_text(encoding="utf-8"))
    records = triplet.generate_panel()
    manifest = triplet.panel_manifest(records)
    require(manifest == anchor["manifest"]
            and triplet.manifest_sha256(manifest) == anchor["manifest_sha256"],
            "Ancre triplet différente")
    require(len(loops) == 6 and len(records) == 12, "Taille des lots inattendue")
    return {
        "manifests": {"boucles": loop_anchor["manifest_sha256"],
                      "triplet": anchor["manifest_sha256"]},
        "loop_parameters": audit_parameters(loops),
        "triplet": audit_triplet(records),
        "extraction": audit_extraction(loops, records),
        "journal": audit_journal(loops, loop_anchor),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True))
