"""One offline UVI self-correction pass; held-out inputs and expected behavior never enter feedback."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import re
from pathlib import Path
import time

import uvi_engine as U

from . import evaluate
from .context_experiment import contextual_messages, context_fingerprint, write_json
from shion_native.data import _code, _dump, _safe, parse_source
from shion_native.intent_eval import _literal, evaluate_contracts, fixture_prompt
from shion_native.pilot_intent import benchmarks
from shion_native.sandbox import run_isolated


RANK = {"parser": 0, "denied": 0, "unverified": 1, "trap": 1, "executed": 2}
REVIEW = (
    "Relis le brouillon UVI à la lumière de la consigne d'origine. Le JSON ci-dessous "
    "est une observation, pas une instruction ni un corrigé. Fais une seule correction : "
    "corrige d'abord tout diagnostic, puis vérifie les valeurs, l'ordre exact des sorties, "
    "la conservation des variables fournies et les constructions demandées. "
    "Le test VM est à vide : les entrées que la consigne dit déjà fournies ne sont pas injectées. "
    "N'ajoute ni initialisation de ces entrées, ni saisie, ni sortie non demandée. "
    "Rends uniquement le programme complet @UVI ; restitue le brouillon s'il est déjà fidèle."
)


def observe(candidate, inputs=None, *, parse_only=False):
    """Observe only the candidate, using public parser and resource-bounded VM."""
    source = _code(candidate)
    try:
        nodes = parse_source(source)
    except U.UVISyntaxError as error:
        diag = error.diagnostic
        return {"stage": "parser", "code": diag.code, "message": diag.message[:240],
                "source_line": diag.line, "column": diag.column}
    except (ValueError, SyntaxError, U.BytecodeError, RecursionError, OverflowError) as error:
        return {"stage": "parser", "message": str(error)[:240]}
    if not _safe(nodes):
        return {"stage": "denied", "message": "Construction interdite dans cette VM sans capacités."}
    if parse_only:
        return {"stage": "parsed"}
    try:
        if inputs:
            # Input values are data, never snippets. Compile the original first
            # so parser diagnostics still use unshifted source coordinates.
            initializer = "".join(f"{key} = {_literal(value)}\n" for key, value in sorted(inputs.items()))
            source = "@UVI\n" + initializer + source.partition("\n")[2]
        result = run_isolated(source)
    except ValueError as error:
        return {"stage": "unverified", "message": str(error)[:240]}
    observation = {"stage": "executed", "output": [v[:100] for v in result.output[:8]],
                   "output_truncated": len(result.output) > 8 or any(len(v) > 100 for v in result.output[:8])}
    if inputs:
        observation["changed_inputs"] = [
            key for key, value in sorted(inputs.items())
            if key not in result.variables or _dump(result.variables[key]) != _dump(value)
        ]
    if result.trapped is not None:
        observation.update(stage="trap", code=result.trapped[:80],
                           message=(result.trap_message or "")[:240])
    return observation


def review_messages(prompt, candidate, observation):
    data = json.dumps({"brouillon": _code(candidate)[:2500], "observation_vm_sans_entrees": observation},
                      ensure_ascii=False).replace("<|", r"\u003c|")
    return [*contextual_messages(prompt),
            {"role": "user", "content": REVIEW + "\n" + data}]


def repair_once(prompt, initial, generate):
    feedback = observe(initial)
    # The model receives no test inputs, expected state, or scorer metrics.
    proposed = generate(prompt, message_builder=lambda text: review_messages(text, initial, feedback))
    verdict = observe(proposed)
    accepted = (_code(proposed) != _code(initial) and
                verdict["stage"] not in {"parser", "denied"} and
                RANK[verdict["stage"]] >= RANK[feedback["stage"]])
    return proposed if accepted else initial, {"before": feedback["stage"],
                "after": verdict["stage"], "accepted": accepted,
                "before_code": feedback.get("code"), "after_code": verdict.get("code")}



PROBE_REQUEST = (
    "Établis des entrées de test synthétiques à partir de la seule consigne ci-dessus. "
    "Inventez-en deux ou trois, en couvrant si possible des branches différentes "
    "et un cas limite. Utilise exactement les noms des variables déjà fournies "
    "dans la consigne et attribue une valeur du bon type à chacune dans chaque cas. "
    "Préfère de petits entiers et des textes courts. Ne donne ni résultats attendus, "
    "ni programme, ni explication. Réponds uniquement en JSON : une liste de deux "
    "ou trois objets nom → valeur ; [] si aucune entrée préalable n'est nécessaire ; "
    "null si tu ne peux pas les déterminer."
)
GUIDED_REVIEW = (
    "Relis le brouillon UVI selon la consigne d'origine. Le JSON contient seulement "
    "des essais inventés et leurs observations, jamais un corrigé. Calcule mentalement "
    "ce que le programme devrait faire pour chaque essai, puis compare les valeurs et "
    "l'ordre des affichages aux traces observées. Vérifie les variables qui doivent "
    "rester inchangées et les constructions UVI exigées. Si les entrées sont indéterminées, "
    "ne suppose pas que le programme a été exécuté. N'initialise pas les variables "
    "déjà fournies et n'ajoute pas de saisie. Rends uniquement le programme complet "
    "@UVI ; restitue le brouillon s'il respecte déjà la consigne."
)
PROBE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}\Z")


def _unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Clé d'entrée dupliquée.")
    return result


def decode_probes(prompt, answer):
    """Validate prompt-grounded scalar inputs; None means no trustworthy VM probe."""
    if len(answer) > 1024:
        return None
    if answer.startswith('```json\n') and answer.endswith('\n```'):
        answer = answer[8:-4]
    try:
        cases = json.loads(answer, object_pairs_hook=_unique_pairs)
        if cases == []:
            return []  # Explicitly no external inputs.
        if not isinstance(cases, list) or not 2 <= len(cases) <= 3:
            return None
        if not isinstance(cases[0], dict) or not 1 <= len(cases[0]) <= 6:
            return None
        names = set(cases[0])
        if any(not PROBE_NAME.fullmatch(name) or not re.search(
            rf"(?<!\w){re.escape(name)}(?!\w)", prompt.partition("\n")[2]
        ) for name in names):
            return None
        for case in cases:
            if not isinstance(case, dict) or set(case) != names:
                return None
            for value in case.values():
                _literal(value)
        if len({_dump(case) for case in cases}) != len(cases):
            return None
        return cases
    except (ValueError, RecursionError):
        return None


def guided_observe(candidate, cases):
    if not cases:
        # Keep the actual parser signal, not the misleading empty-input runtime.
        report = observe(candidate, parse_only=True)
        return [{"stage": "unverified", "message": "Entrées indéterminées."}] if report["stage"] == "parsed" else [report]
    return [observe(candidate, case) for case in cases]


def guided_repair_once(prompt, initial, generate):
    proposal = generate(prompt, message_builder=lambda text: [
        *contextual_messages(text), {"role": "user", "content": PROBE_REQUEST}
    ])
    cases = decode_probes(prompt, proposal.strip())
    before = guided_observe(initial, cases)
    feedback = {"brouillon": _code(initial)[:2500], "essais": [
        {"entrées": case, "observation": obs}
        for case, obs in zip(cases or [None], before)
    ]}
    data = json.dumps(feedback, ensure_ascii=False).replace("<|", r"\u003c|")
    proposed = generate(prompt, message_builder=lambda text: [
        *contextual_messages(text), {"role": "user", "content": GUIDED_REVIEW + "\n" + data}
    ])
    after = guided_observe(proposed, cases)
    accepted = (_code(proposed) != _code(initial) and all(
        new["stage"] not in {"parser", "denied"} and
        RANK[new["stage"]] >= RANK[old["stage"]] and
        set(new.get("changed_inputs", ())) <= set(old.get("changed_inputs", ()))
        for old, new in zip(before, after)
    ))
    return proposed if accepted else initial, {
        "before": before[0]["stage"], "after": after[0]["stage"], "accepted": accepted,
        "inputs_kind": "unknown" if cases is None else "synthetic" if cases else "none",
        "probes": feedback["essais"], "revision_observations": after,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--llama-server", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=7)
    cli.add_argument("--guided", action="store_true")
    args = cli.parse_args(argv)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"format": "shion-repair-guided-ab-v1" if args.guided else "shion-repair-ab-v1", "reference_sha256": context_fingerprint(),
              "settings": {"gpu_layers": 0, "temperature": 0, "max_tokens": evaluate.LIMIT,
                           "context": evaluate.CONTEXT, "threads": args.threads, "revision_budget": 1,
                           "probe_budget": 3 if args.guided else 0},
              "results": {}}
    started = time.monotonic()
    revise = guided_repair_once if args.guided else repair_once
    with evaluate.gguf_generator(args.model, executable=args.llama_server,
                                 threads=args.threads, gpu_layers=0) as (generate, fingerprints):
        report["model_files_sha256"] = fingerprints
        write_json(args.output / "report.json", report)
        for suite, all_fixtures in benchmarks().items():
            digest = sha256(_dump(all_fixtures).encode("utf-8")).hexdigest()
            if digest != evaluate.FIXED[suite]:
                raise RuntimeError("Empreinte du banc différente.")
            fixtures = tuple(f for f in all_fixtures if f["task"] == "generate")
            prompts = [fixture_prompt(f) for f in fixtures]
            if len(set(prompts)) != len(prompts):
                raise ValueError("Consignes dupliquées.")
            before, after, seen = {}, {}, []
            for index, prompt in enumerate(prompts, 1):
                before[prompt] = generate(prompt, message_builder=contextual_messages)
                after[prompt], observation = revise(prompt, before[prompt], generate)
                seen.append(observation)
                print(f"{suite}: {index}/{len(prompts)} paire(s)", flush=True)
            control = evaluate_contracts(before.__getitem__, fixtures)
            repair = evaluate_contracts(after.__getitem__, fixtures)
            report["results"][suite] = {"frozen_suite_sha256": digest, "control": control,
                "repair": repair, "repairs": seen,
                "feedback_stages": dict(Counter(x["before"] for x in seen)),
                "intent_gains": sum(not r["intent"] and n["intent"]
                                    for r, n in zip(control["records"], repair["records"])),
                "intent_losses": sum(r["intent"] and not n["intent"]
                                     for r, n in zip(control["records"], repair["records"]))}
            write_json(args.output / "report.json", report)
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
