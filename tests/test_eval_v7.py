"""Tests du jeu d'évaluation UVI v7 (eval_v7/) — EVAL-ONLY.

Vérifie le protocole sans dépendre de la graine du jeu publié :
génération déterministe à petite échelle avec une graine de test,
vérification par exécution, séparation public/privé (aucune réponse
attendue en clair dans les tâches publiques), notation oracle/stub,
et cohérence du manifeste publié.
"""
import json
import os

from eval_v7.constrained import encode_value, run_constrained
from eval_v7.generator import (QUOTAS, generate_eval_set, output_digest,
                               read_jsonl, state_digest)
from eval_v7.harness import (StubBackend, extract_code, format_report,
                             run_eval, score_response)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _small_quotas():
    return {category: 3 for category in QUOTAS}


def test_generation_is_deterministic_and_verified():
    public_a, private_a, stats_a = generate_eval_set(
        seed=1234, quotas=_small_quotas(), reference_commit="test")
    public_b, _private_b, _stats_b = generate_eval_set(
        seed=1234, quotas=_small_quotas(), reference_commit="test")
    assert public_a == public_b
    assert stats_a["accepted"] == 15
    assert stats_a["rejected_verification"] == 0
    assert len({t["prompt_sha256"] for t in public_a}) == 15
    for task in public_a:
        assert task["eval_only"] is True
        assert task["not_for_training"] is True
        assert task["grammar"] == "uvi-v7-indent"
        # Mode d'entrée dans le contrat : état = entrées du banc,
        # autres catégories = script autonome.
        assert task["input_mode"] == (
            "bench_provided" if task["category"] == "state_conservation"
            else "standalone")
        # Aucune réponse attendue en clair côté public.
        assert "expected_output" not in task
        assert "reference_code" not in task
        assert "expected_final_state_variants" not in task
        # État final complet engagé par variante (3 empreintes)
        # pour les tâches d'état bench_provided, absent sinon.
        if task["category"] == "state_conservation":
            assert len(
                task["expected_final_state_variant_sha256"]) == 3
        else:
            assert "expected_final_state_variant_sha256" not in task
    assert len(private_a) == 15
    for task, answer in zip(public_a, private_a):
        if task["category"] == "state_conservation":
            states = answer["expected_final_state_variants"]
            assert [state_digest(s) for s in states] == \
                task["expected_final_state_variant_sha256"]
            if task["subcategory"] == "append_preserve_existing":
                # Préfixe (perturbé aux variantes) + exactement la
                # valeur demandée : longueur 4, témoin engagé aussi.
                for state in states:
                    assert state["relevés"]["type"] == "list"
                    assert len(state["relevés"]["value"]) == 4
                    assert "témoin" in state


def test_oracle_passes_and_stub_fails():
    public, private, _stats = generate_eval_set(
        seed=99, quotas=_small_quotas(), reference_commit="test")
    answers = {a["id"]: a for a in private}
    for task in public:
        answer = answers[task["id"]]
        response = "```uvi\n%s```" % answer["reference_code"]
        if answer["diagnostic"]:
            response = ("Diagnostic %s ligne %d.\n%s"
                        % (answer["diagnostic"]["kind"],
                           answer["diagnostic"]["line"], response))
        scored = score_response(task, response, answer)
        assert scored["passed"], (task["id"], scored)
    report = run_eval(StubBackend(), public, answers)
    assert report["passed"] == 0
    assert report["total"] == 15


def test_legacy_grammar_response_is_rejected():
    public, private, _stats = generate_eval_set(
        seed=7, quotas={"write_fix_complete": 1},
        reference_commit="test")
    legacy = "```uvi\nx = 1\n! x\n```"
    scored = score_response(public[0], legacy, private[0])
    assert scored["passed"] is False
    assert scored["has_code"] is False


def test_published_manifest_matches_tasks():
    with open(os.path.join(_ROOT, "eval_v7", "manifest.json"),
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    tasks = read_jsonl(os.path.join(_ROOT, "eval_v7",
                                    "tasks_public.jsonl"))
    assert manifest["eval_only"] is True
    assert manifest["not_for_training"] is True
    assert manifest["task_count"] == len(tasks) == 200
    assert manifest["by_category"] == QUOTAS
    # Jeu régénéré bench_provided (décision Axel, revue Ylan 18 déc.) :
    # les 40 tâches d'état reçoivent leurs entrées du banc et sont
    # vérifiables en multi-entrées ; les autres restent autonomes.
    assert manifest["by_input_mode"] == {
        "bench_provided": 40, "standalone": 160}
    assert all(
        t["input_mode"] == ("bench_provided"
                            if t["category"] == "state_conservation"
                            else "standalone")
        for t in tasks)
    counts = {}
    for task in tasks:
        counts[task["category"]] = counts.get(task["category"], 0) + 1
        assert "expected_output" not in task
        assert "reference_code" not in task
        # État final complet engagé par variante sur les 40 tâches
        # d'état (dont les 10 append_preserve_existing), absent des
        # 160 tâches standalone.
        if task["input_mode"] == "bench_provided":
            assert len(
                task["expected_final_state_variant_sha256"]) == 3
            assert len(task["expected_output_variant_sha256"]) == 3
        else:
            assert "expected_final_state_variant_sha256" not in task
    assert counts == QUOTAS
    assert manifest["final_state_committed_tasks"] == 40


def _task(category, output, preserve=(), context="", subcategory="test",
          input_mode=None, variant_outputs=None, final_states=None):
    task = {"id": "test-1", "category": category,
            "subcategory": subcategory, "instruction": "…",
            "context_code": context,
            "must_preserve_lines": list(preserve),
            "expected_output_sha256": output_digest(output)}
    if input_mode is not None:
        task["input_mode"] = input_mode
    if variant_outputs is not None:
        task["expected_output_variant_sha256"] = [
            output_digest(out) for out in variant_outputs]
    if final_states is not None:
        task["expected_final_state_variant_sha256"] = [
            state_digest({name: encode_value(value)
                          for name, value in state.items()})
            for state in final_states]
    return task


# Point 1 (revue PR #3) : @UVI seul = grammaire indentée par défaut.
def test_raw_and_block_uvi_alone_or_indent_accepted():
    task = _task("write_fix_complete", ["3"])
    for response in (
            "@UVI\nx = 1 + 2\n! x\n",                       # brut, @UVI seul
            "@UVI\n@SYNTAX INDENT\nx = 1 + 2\n! x\n",      # brut explicite
            "Voici :\n```uvi\n@UVI\nx = 1 + 2\n! x\n```\n",
            "```uvi\n@UVI\n@SYNTAX INDENT\nx = 1 + 2\n! x\n```"):
        scored = score_response(task, response)
        assert scored["passed"], (response, scored)
        assert scored["v7_header"] is True


def test_legacy_and_ambiguous_responses_rejected():
    task = _task("write_fix_complete", ["3"])
    for response in (
            "@UVI\n@SYNTAX LEGACY\nx = 3\n! x\n",
            "```uvi\n@UVI\n@SYNTAX LEGACY\nx = 3\n! x\n```",
            "```uvi\n@UVI\nx = 3\n! x\n```\n```uvi\n@UVI\nx = 3\n! x\n```",
            "```python\n@UVI\nx = 3\n! x\n```",
            "x = 3\n! x\n"):
        scored = score_response(task, response)
        assert scored["passed"] is False, (response, scored)
        assert scored["has_code"] is False
    assert extract_code("@UVI\n@SYNTAX LEGACY\nx = 3\n") is None


# Point 2 : conservation = valeurs + types finaux, entrées multiples.
def test_state_conservation_values_types_and_multiple_inputs():
    task = _task("state_conservation", ["alpha=15 beta=47 gamma=15"],
                 preserve=["beta = 47", "gamma = 15"],
                 context="@UVI\nalpha = 10\nbeta = 47\ngamma = 15\n",
                 input_mode="bench_provided",
                 variant_outputs=[["alpha=15 beta=47 gamma=15"],
                                  ["alpha=15 beta=54 gamma=22"],
                                  ["alpha=15 beta=60 gamma=28"]],
                 final_states=[{"beta": 47, "gamma": 15},
                               {"beta": 54, "gamma": 22},
                               {"beta": 60, "gamma": 28}])
    # beta/gamma fournis par le banc : le candidat ne les réinitialise pas.
    honest = ("@UVI\nalpha = 10\n"
              "alpha = alpha + 5\n"
              '! "alpha={alpha} beta={beta} gamma={gamma}"\n')
    scored = score_response(task, honest)
    assert scored["passed"] and scored["state_preserved"] is True
    assert scored["state_inputs_checked"] == 3  # entrée + 2 variantes

    # Type changé en cours de route : échec.
    type_changed = honest.replace("alpha = alpha + 5",
                                  "alpha = alpha + 5\nbeta = beta / 1")
    scored = score_response(task, type_changed)
    assert scored["state_preserved"] is False
    assert scored["passed"] is False

    # Restaurer la constante d'origine ne suffit pas : sur une entrée
    # perturbée, l'état final doit suivre l'entrée.
    restored = honest.replace("alpha = alpha + 5",
                              "beta = 99\nbeta = 47\nalpha = alpha + 5")
    scored = score_response(task, restored)
    assert scored["output_match"] is True
    assert scored["state_preserved"] is False
    assert scored["state_inputs_checked"] >= 2
    assert scored["passed"] is False


def test_state_conservation_array_prefix():
    task = _task("state_conservation", ["n=4 premier=4 témoin=667"],
                 preserve=["témoin = 667"],
                 context="@UVI\nTAB relevés = 4, 30, 59\ntémoin = 667\n",
                 subcategory="append_preserve_existing",
                 input_mode="bench_provided",
                 variant_outputs=[["n=4 premier=4 témoin=667"],
                                  ["n=4 premier=11 témoin=674"],
                                  ["n=4 premier=17 témoin=680"]],
                 final_states=[
                     {"relevés": [4, 30, 59, 12], "témoin": 667},
                     {"relevés": [11, 37, 66, 12], "témoin": 674},
                     {"relevés": [17, 43, 72, 12], "témoin": 680}])
    honest = ("@UVI\n"
              "TAB.PUSH relevés -> 12\nTAB.LEN relevés -> n\n"
              "TAB.GET relevés -> 0 -> premier\n"
              '! "n={n} premier={premier} témoin={témoin}"\n')
    scored = score_response(task, honest)
    assert scored["passed"] and scored["state_preserved"] is True, scored
    assert scored["state_inputs_checked"] == 3
    assert scored["final_state_checked"] == 3
    assert scored["final_state_match"] is True
    assert scored["vm_faithful"] is True
    tampered = honest.replace("TAB.PUSH relevés -> 12",
                              "TAB.SET relevés -> 1 -> 0\n"
                              "TAB.PUSH relevés -> 12")
    scored = score_response(task, tampered)
    assert scored["output_match"] is True
    assert scored["state_preserved"] is False

    # Rejeu Ylan (issue #1, 18 déc. 2026) : lire relevés[0], afficher
    # n=4 en dur avec le vrai premier et le vrai témoin, mais
    # n'ajouter RIEN passait vm_faithful sur les 10/10 tâches
    # publiées (seul le préfixe était vérifié, relevés restait à 3
    # éléments). L'état final complet engagé par variante le refuse.
    no_append = ("@UVI\n"
                 "TAB.GET relevés -> 0 -> premier\n"
                 '! "n=4 premier={premier} témoin={témoin}"\n')
    scored = score_response(task, no_append)
    assert scored["output_match"] is True, scored
    assert scored["final_state_match"] is False
    assert scored["state_preserved"] is False
    assert scored["vm_state_preserved"] is False
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False

    # Mauvaise valeur ajoutée : trace conforme, état final refusé.
    wrong_value = honest.replace("TAB.PUSH relevés -> 12",
                                 "TAB.PUSH relevés -> 13")
    scored = score_response(task, wrong_value)
    assert scored["output_match"] is True, scored
    assert scored["final_state_match"] is False
    assert scored["state_preserved"] is False
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False

    # Ajout en trop et mauvais type ajouté : longueur/type exacts.
    for body in ("TAB.PUSH relevés -> 12\nTAB.PUSH relevés -> 12",
                 "TAB.PUSH relevés -> 12.0"):
        scored = score_response(
            task, honest.replace("TAB.PUSH relevés -> 12", body))
        assert scored["final_state_match"] is False, (body, scored)
        assert scored["passed"] is False

    # Aucune instruction particulière imposée : reconstruire le
    # tableau depuis ses éléments lus + la valeur demandée obtient
    # le même état final par une autre voie autorisée -> accepté,
    # variantes perturbées comprises.
    rebuilt = ("@UVI\n"
               "TAB.GET relevés -> 0 -> a\n"
               "TAB.GET relevés -> 1 -> b\n"
               "TAB.GET relevés -> 2 -> c\n"
               "TAB relevés = a, b, c, 12\n"
               "TAB.LEN relevés -> n\n"
               "TAB.GET relevés -> 0 -> premier\n"
               '! "n={n} premier={premier} témoin={témoin}"\n')
    scored = score_response(task, rebuilt)
    assert scored["passed"] is True, scored
    assert scored["final_state_checked"] == 3
    assert scored["final_state_match"] is True

    # Sans empreintes d'état final (ancien jeu), même le programme
    # honnête n'est pas fidèle : non vérifié != fidèle.
    legacy = dict(task)
    del legacy["expected_final_state_variant_sha256"]
    scored = score_response(legacy, honest)
    assert scored["output_match"] is True
    assert scored["final_state_match"] is None
    assert scored["final_state_checked"] == 0
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False


# Point 3 : allowlist AST + processus contraint, effets d'hôte interdits.
def test_host_effects_rejected_by_allowlist():
    task = _task("write_fix_complete", ["3"])
    for body in ('SHION.ASK "salut" -> r\n! r',
                 'IMPORT -> "autre.uvi"\n! 3',
                 "? nom\n! 3",
                 "DRAW.RECT 0 -> 0 -> 1 -> 1\n! 3",
                 "@admin ->\n    x = 3\n! 3"):
        scored = score_response(task, "@UVI\n%s\n" % body)
        assert scored["allowlisted"] is False, (body, scored)
        assert scored["run"] is False
        assert scored["passed"] is False
        assert scored["constrained"] is True


def test_constrained_process_bounds():
    flood = run_constrained("@UVI\n% 500 ->\n    ! \"x\"\n")
    assert flood["run"] is False
    assert len(flood["output"]) <= 200
    huge = run_constrained("@UVI\nx = 100000000\n! x\n")
    assert huge["allowlisted"] is False and huge["run"] is False
    loop = run_constrained("@UVI\n%% 1 ->\n    x = 1\n", timeout_s=1.5)
    assert loop["run"] is False and loop["error"]


# Point 4 : réparation ≠ diagnostic ; non vérifié jamais compté vérifié.
def test_diagnostic_repair_distinguished_from_identification():
    task = _task("diagnostics", ["admis"])
    fixed = ('@UVI\nscore = 80\n~ score >= 50 ->\n    ! "admis"\n')
    answer = {"diagnostic": {"kind": "INDENT_SYNTAX", "line": 3}}

    unverified = score_response(task, fixed)  # pas de réponses privées
    assert unverified["repair_passed"] is True
    assert unverified["diagnostic_check"] is None
    assert unverified["diagnostic_verified"] is False
    assert unverified["fully_verified"] is False

    wrong = score_response(
        task, "Diagnostic autre ligne 1.\n```uvi\n" + fixed + "```",
        answer)
    assert wrong["repair_passed"] is True
    assert wrong["diagnostic_check"] is False
    assert wrong["passed"] is False

    right = score_response(
        task,
        "Diagnostic INDENT_SYNTAX ligne 3.\n```uvi\n" + fixed + "```",
        answer)
    assert right["diagnostic_check"] is True
    assert right["passed"] is True and right["fully_verified"] is True

    class _Backend:
        nom_affichage = "fixe"

        def complete(self, prompt, remember=False):
            return fixed

    report = run_eval(_Backend(), [task])  # sans réponses privées
    bucket = report["by_category"]["diagnostics"]
    assert bucket["repair_passed"] == 1
    assert bucket["diagnostic_checked"] == 0
    assert bucket["diagnostic_unverified"] == 1
    assert report["fully_verified"] == 0
    text = format_report(report)
    assert "réparation : 1/1" in text and "1 non vérifiés" in text


def test_readme_documents_hash_commitments_and_confirmation_set():
    with open(os.path.join(_ROOT, "eval_v7", "README.md"),
              encoding="utf-8") as handle:
        readme = handle.read()
    assert "engagements, pas un secret" in readme
    assert "confirmation" in readme and "privé" in readme


# Revue Ylan (issue #1, 18 déc.) : fidélité VM + couverture d'état.
def test_vm_fidelity_required_even_when_interpreter_green(monkeypatch):
    import eval_v7.harness as harness
    task = _task("write_fix_complete", ["3"])
    real = harness.run_constrained

    def vm_diverges(code, **kwargs):
        run = dict(real(code, **kwargs))
        run["vm_output"] = ["autre"]
        run["vm_trapped"] = "trap simulé"
        return run

    monkeypatch.setattr(harness, "run_constrained", vm_diverges)
    scored = score_response(task, "@UVI\nx = 1 + 2\n! x\n")
    assert scored["run"] is True and scored["output_match"] is True
    assert scored["vm_agree"] is False
    assert scored["vm_output_match"] is False
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False


def test_vm_faithful_requires_explicit_vm_completion_proof():
    # Faux positif 0148 (revue Ylan PR #11, 18 déc. 2026) : tâche
    # diagnostics à trace attendue VIDE (« afficher grand si x
    # dépasse le seuil, rien sinon », x=5). Le script fautif public
    # ne parse pas et ne s'exécute pas, mais vm_trapped=None et
    # vm_output=[] par défaut donnaient vm_output_match/vm_faithful
    # vrais. Sans preuve explicite de fin d'exécution VM, faux.
    task = _task("diagnostics", [], subcategory="inline_block_body")
    faulty = "@UVI\n@SYNTAX INDENT\nx = 5\n~ x > 8 -> ! \"grand\"\n"
    scored = score_response(task, faulty)
    assert scored["parse"] is False, scored
    assert scored["run"] is False
    assert scored["vm_completed"] is False
    assert scored["vm_output_match"] is False
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False
    # Réponse vide / sans code : même refus, jamais fidèle.
    empty = score_response(task, "")
    assert empty["vm_completed"] is False
    assert empty["vm_faithful"] is False
    # Script valide réellement silencieux : il termine en VM, la
    # preuve est posée, et il reste fidèle (et réussi).
    silent = ("@UVI\n@SYNTAX INDENT\nx = 5\n~ x > 8 ->\n"
              "    ! \"grand\"\n")
    scored = score_response(task, silent)
    assert scored["parse"] is True and scored["run"] is True, scored
    assert scored["vm_completed"] is True
    assert scored["vm_output_match"] is True
    assert scored["vm_faithful"] is True
    assert scored["passed"] is True
    # Le worker contraint pose la preuve (et les pas) uniquement
    # après un vm.run() revenu sans trap.
    run = run_constrained(silent)
    assert run["vm_completed"] is True and run["vm_steps"] > 0
    run = run_constrained(faulty)
    assert run["vm_completed"] is False


def test_state_bench_provides_inputs_and_vm_checked_each_input():
    task = _task("state_conservation", ["alpha=15 beta=47 gamma=15"],
                 preserve=["beta = 47", "gamma = 15"],
                 context="@UVI\nalpha = 10\nbeta = 47\ngamma = 15\n",
                 input_mode="bench_provided",
                 variant_outputs=[["alpha=15 beta=47 gamma=15"],
                                  ["alpha=15 beta=54 gamma=22"],
                                  ["alpha=15 beta=60 gamma=28"]],
                 final_states=[{"beta": 47, "gamma": 15},
                               {"beta": 54, "gamma": 22},
                               {"beta": 60, "gamma": 28}])
    # Le candidat ne réécrit pas les entrées : le banc les fournit.
    no_init = ("@UVI\nalpha = 10\n"
               "alpha = alpha + 5\n"
               '! "alpha={alpha} beta={beta} gamma={gamma}"\n')
    scored = score_response(task, no_init)
    assert scored["state_preserved"] is True, scored
    assert scored["state_verified"] is True
    assert scored["vm_state_preserved"] is True
    assert scored["state_inputs_checked"] == 3
    assert scored["vm_faithful"] is True and scored["passed"] is True
    assert scored["fully_verified"] is True


def test_state_standalone_is_unverified_and_not_faithful():
    # Contrat standalone (historique, sans input_mode) : le script
    # original est noté tel quel ; sans entrées séparées, la
    # couverture multi-entrées est non vérifiable et la fidélité
    # exige une couverture complète — trace nominale conforme ne
    # suffit pas.
    task = _task("state_conservation", ["alpha=15 beta=47 gamma=15"],
                 preserve=["beta = 47", "gamma = 15"],
                 context="@UVI\nalpha = 10\nbeta = 47\ngamma = 15\n")
    honest = ("@UVI\nalpha = 10\nbeta = 47\ngamma = 15\n"
              "alpha = alpha + 5\n"
              '! "alpha={alpha} beta={beta} gamma={gamma}"\n')
    scored = score_response(task, honest)
    assert scored["input_mode"] == "standalone"
    assert scored["output_match"] is True, scored
    assert scored["state_preserved"] is None
    assert scored["state_verified"] is False
    assert scored["state_inputs_checked"] == 1
    assert scored["vm_faithful"] is False
    assert scored["passed"] is False
    assert scored["fully_verified"] is False


def test_bench_injection_never_deletes_forbidden_mutation():
    # Régression Ylan (issue #1, 18 déc.) : stock fourni par le banc
    # et à préserver ; la première affectation du candidat est la
    # mutation interdite. L'injection ne doit pas l'effacer : le
    # candidat intact sort 17 (entrées 12/19/25 -> 17/24/30), pas 12.
    task = _task("state_conservation", ["12"],
                 preserve=["stock = 12"],
                 context="@UVI\nstock = 12\n",
                 input_mode="bench_provided",
                 variant_outputs=[["12"], ["19"], ["25"]],
                 final_states=[{"stock": 12}, {"stock": 19},
                               {"stock": 25}])
    bad = score_response(task, "@UVI\nstock = stock + 5\n! stock\n")
    assert bad["output_match"] is False, bad
    assert bad["state_preserved"] is False
    assert bad["vm_faithful"] is False
    assert bad["passed"] is False
    good = score_response(task, "@UVI\n! stock\n")
    assert good["passed"] is True and good["state_preserved"] is True
    assert good["state_inputs_checked"] == 3
    assert good["variant_output_checked"] == 2
    assert good["variant_output_match"] is True
    assert good["fully_verified"] is True
    # Rejeu Ylan : afficher la constante nominale passe l'état mais
    # pas les sorties variantes (12/12/12 au lieu de 12/19/25).
    constant = score_response(task, "@UVI\n! 12\n")
    assert constant["output_match"] is True
    assert constant["state_preserved"] is True
    assert constant["variant_output_match"] is False
    assert constant["vm_faithful"] is False
    assert constant["passed"] is False


# Revue Ylan PR #3 (18 déc.) : indicateur structurel séparé.
def test_structural_compliance_separate_from_vm_faithful():
    # Boucle imposée : sortie déroulée à la main = fidèle VM mais
    # non conforme structurellement ; avec boucle = les deux.
    task = _task("composed_instructions", ["2", "4", "6"],
                 subcategory="loop_filter_count")
    task["instruction"] = ("Écris un programme UVI qui parcourt les "
                           "nombres de 1 à 6, affiche chaque nombre pair.")
    unrolled = score_response(task, "@UVI\n! 2\n! 4\n! 6\n")
    assert unrolled["vm_faithful"] is True
    assert unrolled["passed"] is True  # définition inchangée
    assert unrolled["required_constructs"] == ["loop"]
    assert unrolled["structural_compliance"] is False
    assert unrolled["required_construct_used"] is False
    looped = score_response(
        task, "@UVI\ni = 0\n% 6 ->\n    i = i + 1\n"
              "    ~ i % 2 == 0 ->\n        ! i\n")
    assert looped["vm_faithful"] is True
    assert looped["structural_compliance"] is True

    # Fonction nommée imposée : définition + appel du nom requis.
    task = _task("write_fix_complete", ["12"],
                 subcategory="write_function")
    task["instruction"] = ("Écris un programme UVI avec une fonction "
                           "`Transformer` qui multiplie son argument "
                           "par 3, appelle-la avec 4.")
    direct = score_response(task, "@UVI\n! 12\n")
    assert direct["vm_faithful"] is True and direct["passed"] is True
    assert direct["structural_compliance"] is False
    wrong_name = score_response(
        task, "@UVI\nDEF Autre(n) ->\n    _retour = n * 3\n"
              "CALL Autre(4) -> r\n! r\n")
    assert wrong_name["vm_faithful"] is True
    assert wrong_name["structural_compliance"] is False
    defined_not_called = score_response(
        task, "@UVI\nDEF Transformer(n) ->\n    _retour = n * 3\n! 12\n")
    assert defined_not_called["structural_compliance"] is False
    compliant = score_response(
        task, "@UVI\nDEF Transformer(n) ->\n    _retour = n * 3\n"
              "CALL Transformer(4) -> r\n! r\n")
    assert compliant["vm_faithful"] is True
    assert compliant["structural_compliance"] is True

    # Boucles imbriquées : deux boucles côte à côte ne suffisent pas.
    task = _task("ordered_traces", ["1-1", "1-2", "2-1", "2-2"],
                 subcategory="nested_loops_pairs")
    task["instruction"] = "… (boucles imbriquées)."
    flat = score_response(
        task, '@UVI\n! "1-1"\n! "1-2"\n! "2-1"\n! "2-2"\n')
    assert flat["vm_faithful"] is True
    assert flat["structural_compliance"] is False
    nested = score_response(
        task, "@UVI\ni = 0\n% 2 ->\n    i = i + 1\n    j = 0\n"
              "    % 2 ->\n        j = j + 1\n"
              '        ! "{i}-{j}"\n')
    assert nested["vm_faithful"] is True, nested
    assert nested["structural_compliance"] is True

    # Rien d'imposé : indicateur null, jamais compté.
    task = _task("write_fix_complete", ["3"], subcategory="fix_operator")
    task["instruction"] = "Corrige ce programme."
    scored = score_response(task, "@UVI\n! 3\n")
    assert scored["required_constructs"] == []
    assert scored["structural_compliance"] is None
    # Réponse vide ou non parsable sur tâche à construction
    # imposée : false (comptée au dénominateur), pas null.
    task = _task("write_fix_complete", ["12"],
                 subcategory="write_function")
    task["instruction"] = "avec une fonction `Transformer`"
    assert score_response(task, "")["structural_compliance"] is False
    assert score_response(
        task, "@UVI\nDEF Transformer(\n")[
            "structural_compliance"] is False

    # Boucle WHILE imposée : une boucle fixe ne suffit pas.
    task = _task("ordered_traces", ["1", "2"],
                 subcategory="while_threshold_labels")
    task["instruction"] = "Écris un programme avec une boucle WHILE."
    for_loop = score_response(
        task, "@UVI\ni = 0\n% 2 ->\n    i = i + 1\n    ! i\n")
    assert for_loop["vm_faithful"] is True
    assert for_loop["structural_compliance"] is False
    while_loop = score_response(
        task, "@UVI\ni = 0\n%% i < 2 ->\n    i = i + 1\n    ! i\n")
    assert while_loop["structural_compliance"] is True

    # Champ explicite required_constructs : prioritaire sur la
    # dérivation (jeux futurs/privés), vide = rien d'imposé.
    task = _task("write_fix_complete", ["3"],
                 subcategory="fix_operator")
    task["instruction"] = "Corrige ce programme."
    task["required_constructs"] = ["loop"]
    scored = score_response(task, "@UVI\n! 3\n")
    assert scored["required_constructs"] == ["loop"]
    assert scored["structural_compliance"] is False
    task["required_constructs"] = []
    scored = score_response(task, "@UVI\n! 3\n")
    assert scored["structural_compliance"] is None

    # Agrégation du rapport : dénominateur = tâches où une
    # construction est imposée, N/A exclu, verdicts inchangés.
    imposed = _task("composed_instructions", ["2"],
                    subcategory="loop_filter_count")
    imposed["instruction"] = "parcourt les nombres"
    free = _task("write_fix_complete", ["3"],
                 subcategory="fix_operator")
    free["instruction"] = "Corrige ce programme."

    class _Backend:
        nom_affichage = "fixe"

        def complete(self, prompt, remember=False):
            return "@UVI\n! 2\n" if "parcourt" in prompt \
                else "@UVI\n! 3\n"

    report = run_eval(_Backend(), [imposed, free])
    bucket = report["by_category"]["composed_instructions"]
    assert bucket["structural_required"] == 1
    assert bucket["structural_compliant"] == 0
    assert bucket["passed"] == 1  # déroulé mais fidèle : inchangé
    assert "conformité structurelle" in format_report(report)
