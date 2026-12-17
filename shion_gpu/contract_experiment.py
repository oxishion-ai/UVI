"""Opt-in pilot: infer a contract before writing UVI; grade on untouched fixtures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from shion_native.data import _dump
from shion_native.intent_eval import _literal, behavior, evaluate_contracts, fixture_prompt
from shion_native.pilot_intent import benchmarks
from . import evaluate
from .context_experiment import contextual_messages, write_json
from .repair_experiment import _unique_pairs

_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}\Z")
_SHAPES = {"IfNode", "ForNode", "WhileNode", "DefNode", "CallNode"}
_PLAN = (
    "Ne génère pas encore de code. À partir de la seule consigne, écris un contrat JSON "
    'exact : {"requires":["ForNode"],"cases":[{"inputs":{"n":2},"output":["2"]},'
    '{"inputs":{"n":0},"output":[]}]} (schéma illustratif, pas des données à réutiliser). '
    "Les clés sont les noms des variables explicitement fournies, conservées jusqu'à la fin. "
    "Inventer deux ou trois cas distincts avec la trace entière des lignes affichées, "
    "dans l'ordre, dont un cas limite. Inclure les nœuds demandés parmi IfNode, ForNode, "
    "WhileNode, DefNode et CallNode. Les traces sont des chaînes, même pour les nombres. "
    "Si les entrées ou la trace ne peuvent pas être déterminées, rends uniquement null."
)
_CODE = (
    "La consigne d'origine prime. Le contrat ci-dessous propose des exemples calculés "
    "depuis la consigne, pas des corrigés du banc. Ne code pas leurs valeurs en dur. "
    "Respecte la trace exacte, préserve les entrées et produis uniquement un script @UVI."
)


def decode(prompt, reply):
    """Reject partial, oversized, ungrounded or ambiguous self-probes."""
    if not isinstance(reply, str) or len(reply) > 1600:
        return None
    try:
        contract = json.loads(reply, object_pairs_hook=_unique_pairs)
        if not isinstance(contract, dict) or set(contract) != {"requires", "cases"}:
            return None
        requires, cases = contract["requires"], contract["cases"]
        if (not isinstance(requires, list) or not all(isinstance(s, str) for s in requires)
                or len(requires) != len(set(requires)) or not set(requires) <= _SHAPES):
            return None
        if not isinstance(cases, list) or not 2 <= len(cases) <= 3:
            return None
        expected_fields = None
        signatures = set()
        for case in cases:
            if not isinstance(case, dict) or set(case) != {"inputs", "output"}:
                return None
            inputs, output = case["inputs"], case["output"]
            if not isinstance(inputs, dict) or not 1 <= len(inputs) <= 6:
                return None
            fields = set(inputs)
            if expected_fields is not None and fields != expected_fields:
                return None
            expected_fields = fields
            for key, value in inputs.items():
                if not _IDENT.fullmatch(key) or not re.search(
                    rf"(?<!\w){re.escape(key)}(?!\w)", prompt.partition("\n")[2]
                ):
                    return None
                _literal(value)
            if (not isinstance(output, list) or len(output) > 12
                    or any(not isinstance(s, str) or len(s) > 100 or
                           any(ord(ch)<32 for ch in s) for s in output)):
                return None
            signature = _dump(inputs)
            if signature in signatures:
                return None
            signatures.add(signature)
        return contract
    except (ValueError, RecursionError):
        return None


def attempt(prompt, generate):
    prediction = generate(prompt, message_builder=lambda text: [
        *contextual_messages(text), {"role": "user", "content": _PLAN}
    ])
    spec = decode(prompt, prediction)
    if spec is None:
        return "", {"stage": "clarification"}
    # These are model-generated public probes, never the evaluator's fixtures.
    data = _dump(spec).replace("<|", r"\u003c|")
    source = generate(prompt, message_builder=lambda text: [
        *contextual_messages(text), {"role": "user", "content": _CODE + "\n" + data}
    ])
    tested = behavior(source, spec["cases"], requires=spec["requires"])
    return (source if tested["intent"] else ""), {
        "stage": "accepted" if tested["intent"] else "self_check_failed",
        "synthetic": tested,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--llama-server", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=7)
    args = cli.parse_args(argv)
    args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    report = {"format":"shion-contract-first-ab-v1", "results": {}}
    started = time.monotonic()
    with evaluate.gguf_generator(args.model, executable=args.llama_server,
                                 threads=args.threads, gpu_layers=0) as (generate, fingerprints):
        report["model_files_sha256"] = fingerprints
        for suite, all_cases in benchmarks().items():
            digest = sha256(_dump(all_cases).encode("utf-8")).hexdigest()
            if digest != evaluate.FIXED[suite]:
                raise RuntimeError("Empreinte du banc différente.")
            fixtures = tuple(case for case in all_cases if case["task"] == "generate")
            control, candidate, decisions = {}, {}, []
            for item in fixtures:
                prompt = fixture_prompt(item)
                if prompt in control:
                    raise ValueError("Consignes dupliquées.")
                control[prompt] = generate(prompt, message_builder=contextual_messages)
                candidate[prompt], decision = attempt(prompt, generate)
                decisions.append(decision)
            # Held-out expected outputs are consulted only here.
            report["results"][suite] = {
                "frozen_suite_sha256": digest,
                "control": evaluate_contracts(control.__getitem__, fixtures),
                "contract": evaluate_contracts(candidate.__getitem__, fixtures),
                "decisions": decisions,
            }
            write_json(args.output / "report.json", report)
    report["elapsed_seconds"] = round(time.monotonic()-started, 2)
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
