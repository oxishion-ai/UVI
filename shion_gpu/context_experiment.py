"""Reproducible, offline comparison of a base GGUF with and without UVI reference text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from . import evaluate
from shion_native.intent_eval import evaluate_contracts
from shion_native.pilot_intent import benchmarks


# Independent reference: summarize public docs, not benchmark answers or traces.
# Sources: docs/MANUEL_UVI7.md, MIGRATION_INDENT.md, ADMIN_MEMORY_V1.md.
ESSENTIALS = """Référence UVI.7 (pas des données du problème) :
Un programme complet commence par @UVI seul. L'indentation est le dialecte par défaut.
L'en-tête ne compte pas dans les numéros de ligne logiques. Une instruction par ligne.
Pour ouvrir un bloc, termine son en-tête par -> puis indente son corps de quatre espaces.
Revenir à l'indentation précédente ferme le bloc ; pas de END, de deux-points ni d'accolades de bloc.
Affectation : nom = expression. Comparaison : ==, !=, <, <=, >, >=. Logique : AND, OR, NOT.
Écris ! expression pour afficher. Une chaîne entre guillemets peut interpoler {variable}.
La condition ~ expression -> accepte une alternative || -> alignée avec le ~ correspondant.
% nombre -> répète un nombre fixé de fois. %% condition -> teste avant chaque tour.
@STOP arrête le script. N'ajoute ni affichage, ni saisie, ni effet non demandé."""
FUNCTIONS = """Une routine *nom -> a un corps indenté ; *nom l'appelle dans l'état courant.
Une fonction DEF nom(parametre) -> a des affectations locales ; affecter _retour donne sa valeur.
CALL nom(argument) -> destination récupère le résultat. _retour ne termine pas le corps sur-le-champ."""
ARRAYS = """TAB nom crée un tableau vide ; TAB nom = expression, expression le remplit.
Les indices sont à partir de zéro. TAB.PUSH nom -> valeur ajoute un élément.
TAB.GET nom -> indice -> destination lit ; TAB.SET nom -> indice -> valeur écrit.
TAB.LEN nom -> destination donne la longueur."""
CAPABILITIES = """@admin manipule uniquement des tampons bornés, dans la VM, avec autorisation explicite de l'hôte.
Les tampons sont libérés en sortie de bloc ; ce n'est pas un accès à des adresses natives."""
EXAMPLE_FLOW = '''@UVI
encre = 2
% 3 ->
    encre = encre + 4
~ encre >= 12 ->
    ! encre
|| ->
    ! "sec"
'''
EXAMPLE_CALL = '''@UVI
DEF triple(mesure) ->
    _retour = mesure * 3
CALL triple(6) -> volume
! volume
'''
EXAMPLE_ARRAY = '''@UVI
TAB decor = "bleu", "gris"
TAB.PUSH decor -> "ambre"
TAB.GET decor -> 1 -> couleur
! couleur
'''


def contextual_messages(prompt):
    base = evaluate.messages(prompt)
    sections = [ESSENTIALS, FUNCTIONS, ARRAYS, CAPABILITIES]
    # Code syntax examples are deliberately absent from dialogue requests.
    if not prompt.startswith("Conversation"):
        sections.append("Exemples de syntaxe indépendants :\n" +
                        "\n".join("```uvi\n" + ex + "```" for ex in
                                  (EXAMPLE_FLOW, EXAMPLE_CALL, EXAMPLE_ARRAY)))
    return [{**base[0], "content": base[0]["content"] + "\n\n" + "\n\n".join(sections)},
            *base[1:]]


def context_fingerprint():
    payload = (ESSENTIALS, FUNCTIONS, ARRAYS, CAPABILITIES, EXAMPLE_FLOW,
               EXAMPLE_CALL, EXAMPLE_ARRAY)
    return sha256("\n\0\n".join(payload).encode()).hexdigest()


def write_json(path, obj):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    stage.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    suites = benchmarks()
    started = time.monotonic()
    report = {"format": "shion-context-ab-v1", "reference_sha256": context_fingerprint(),
              "settings": {"gpu_layers": 0, "temperature": 0, "max_tokens": evaluate.LIMIT,
                           "context": evaluate.CONTEXT, "threads": args.threads},
              "results": {}}
    with evaluate.gguf_generator(args.model, executable=args.llama_server,
                                 threads=args.threads, gpu_layers=0) as (generate, fingerprints):
        report["model_files_sha256"] = fingerprints
        write_json(args.output / "report.json", report)
        for suite, fixtures in suites.items():
            report["results"][suite] = {}
            for variant, builder in (("baseline", evaluate.messages), ("context", contextual_messages)):
                count = 0

                def measured(prompt):
                    nonlocal count
                    then = time.monotonic()
                    reply = generate(prompt, message_builder=builder)
                    count += 1
                    print(f"{suite}/{variant}: {count}/{len(fixtures)} "
                          f"({time.monotonic()-then:.1f} s)", flush=True)
                    return reply

                result = evaluate_contracts(measured, fixtures)
                if result["suite_sha256"] != evaluate.FIXED[suite]:
                    raise RuntimeError("Empreinte du banc différente.")
                report["results"][suite][variant] = result
                write_json(args.output / "report.json", report)
    report["elapsed_seconds"] = round(time.monotonic()-started, 2)
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
