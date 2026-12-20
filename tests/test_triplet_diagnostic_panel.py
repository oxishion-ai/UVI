import json
import os
import re

from shion_data.contract_ablation_panel import (
    generate_panel as gen_contract, normalized_signature)
from shion_data.dev_panel import generate_panel as gen_v10
from shion_data.eval_guardrails import (
    load_pinned_eval_filter, resolve_eval_filter_source)
from shion_data.loop_failure_diagnostic_panel import (
    generate_panel as gen_loopdiag)
from shion_data.qwen_micro_comparison_panel import (
    generate_panel as gen_qwen24)
from shion_data.triplet_diagnostic_panel import (
    CATEGORIES, PROTOCOL, condition_schedule, generate_panel,
    manifest_sha256, panel_manifest)

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "shion_data", "data",
    "triplet_diagnostic_panel_manifest.json")


def _hashes():
    ph, oh, _ = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    return ph, oh


def _panel():
    ph, oh = _hashes()
    return generate_panel(ph, oh), (ph, oh)


def _code(record):
    return re.search(r"```uvi\n(.*?)```",
                     record["messages"][2]["content"],
                     re.S).group(1)


def test_shape_and_component_isolation():
    # Ylan 6426697054 : isolation causale — 3 groupes, les
    # 4 familles d'un groupe partagent nom/signature/calcul/
    # appels/référence ; seul le trou du squelette diffère,
    # parties non testées déjà écrites.
    records, _ = _panel()
    assert len(records) == 12
    assert {c: sum(r["category"] == c for r in records)
            for c in CATEGORIES} == {c: 3 for c in CATEGORIES}
    for index in range(3):
        group = [r for r in records
                 if r["group_id"] == "triplet-group-%04d" % index]
        assert {r["category"] for r in group} == set(CATEGORIES)
        assert len({_code(r) for r in group}) == 1
        assert len({tuple(r["expected_output"])
                    for r in group}) == 1
        assert len({r["semantic_check"]["expected_extra"]
                    for r in group}) == 1
        skeletons = {r["category"]: r["skeleton"]
                     for r in group}
        assert "... assignations à écrire ..." in \
            skeletons["assignment_only"]
        assert "_retour = surface" in \
            skeletons["assignment_only"]
        assert "CALL " in skeletons["assignment_only"]
        assert "... _retour à écrire ..." in \
            skeletons["retour_only"]
        assert "surface = largeur * hauteur" in \
            skeletons["retour_only"]
        assert "... CALL et affichages à écrire ..." in \
            skeletons["call_only"]
        assert "_retour = surface" in skeletons["call_only"]
        assert "... corps à écrire ..." in \
            skeletons["triplet_combined"]
    for r in records:
        code = _code(r)
        assert "%%" not in code and "~" not in code
        assert r["imposed_name_applicable"] is True
        assert re.search(r"^DEF\s+\w+\(largeur, hauteur\)",
                         code, re.M)
        assert "_retour = surface" in code
        assert len(re.findall(
            r"^CALL\s+\w+\(.*\)\s*->\s*aire", code, re.M)) == 2
        # Même squelette dans les deux bras d'une paire.
        assert r["skeleton"] in r["messages"][1]["content"]


def test_manifest_anchor_and_protocol_frozen():
    records, _ = _panel()
    manifest = panel_manifest(records)
    with open(MANIFEST, encoding="utf-8") as handle:
        anchor = json.load(handle)
    assert anchor["manifest"] == manifest
    assert anchor["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["distinct_prompts"] == 12
    assert manifest["imposed_name_cases"] == 12
    assert PROTOCOL["total_generations_max"] == 24
    assert PROTOCOL["cases"] == 12
    schedule = condition_schedule(records)
    assert len(schedule) == 24
    assert manifest["condition_schedule"] == schedule
    for index in range(12):
        pair = schedule[2 * index:2 * index + 2]
        assert pair[0]["case_id"] == pair[1]["case_id"]
        expected = ("syntax_reminder" if index % 2 == 0
                    else "no_reminder")
        assert pair[0]["condition"] == expected
        assert pair[0]["prompt_sha256"] != pair[1]["prompt_sha256"]
    assert PROTOCOL["budget"]["retries"] == 0
    assert PROTOCOL["budget"]["training"] == 0
    assert PROTOCOL["budget"]["frozen_bench_access"] == 0
    assert "référence externe" in \
        PROTOCOL["backends"]["qwen2_5_coder_7b"]
    assert any("désactivé" in e for e in PROTOCOL["exclusions"])
    assert set(PROTOCOL["component_diagnostics"]) == {
        "assignment_form", "retour_form", "call_form"}


def test_disjoint_previous_lots_normalized():
    records, (ph, oh) = _panel()
    mine_p = {normalized_signature(r["messages"][1]["content"])
              for r in records}
    mine_c = {normalized_signature(r["messages"][2]["content"])
              for r in records}
    v10, _ = gen_v10(eval_prompt_hashes=ph, eval_output_hashes=oh)
    for other in (gen_qwen24(ph, oh), gen_loopdiag(ph, oh),
                  v10, gen_contract(ph, oh)):
        theirs_p = {normalized_signature(
            r["messages"][1]["content"]) for r in other}
        theirs_c = {normalized_signature(
            r["messages"][2]["content"]) for r in other}
        assert not (mine_p & theirs_p)
        assert not (mine_c & theirs_c)


def test_disjoint_v11_generator_normalized():
    from shion_data.synthetic_v11_trial import generate_trial_pool
    records, (ph, oh) = _panel()
    pool, _stats = generate_trial_pool(ph, oh, panel_records=())
    mine = {normalized_signature(r["messages"][1]["content"])
            for r in records}
    theirs = {normalized_signature(r["messages"][1]["content"])
              for r in pool}
    assert not (mine & theirs)


def test_triplet_reminders_not_affected_by_percent_fix():
    # Ylan 6426651989 (lot boucles) : les rappels triplet ne
    # contiennent aucun % ; le correctif %%/% du lot boucles
    # ne les touche pas, ancre inchangée (test manifeste).
    from shion_data.triplet_diagnostic_panel import (
        SYNTAX_REMINDERS)
    assert set(SYNTAX_REMINDERS) == set(CATEGORIES)
    for reminder in SYNTAX_REMINDERS.values():
        assert "%" not in reminder


def test_fake_schedule_references_and_scorer_negatives():
    # Test à blanc seulement : 24 générations planifiées,
    # références conformes ; négatifs du contrat scorer
    # (Ylan 6426697054) rejetés au contrôle visé.
    from shion_data.triplet_diagnostic_panel import (
        SYNTAX_REMINDERS, score_triplet)
    records, _ = _panel()
    by_id = {r["id"]: r for r in records}
    schedule = condition_schedule(records)
    assert len(schedule) == 24
    for entry in schedule:
        record = by_id[entry["case_id"]]
        prompt = record["messages"][1]["content"]
        if entry["condition"] == "syntax_reminder":
            prompt += SYNTAX_REMINDERS[record["category"]]
        assert record["skeleton"] in prompt
        row = score_triplet(
            record, record["messages"][2]["content"])
        assert row["parse"] and row["run"]
        assert row["component_diagnostic"]
        assert row["provided_parts_preserved"]
        assert not row["provided_parts_rewritten"]
        assert row["full_compliance"]
        assert not row["forbidden_constructs_present"]

    combined = next(r for r in records if r["category"] ==
                    "triplet_combined")
    reference = combined["messages"][2]["content"]
    name = re.search(r"^DEF\s+(\w+)\(", _code(combined),
                     re.M).group(1)
    # Assignations au niveau supérieur au lieu de la DEF.
    top = reference.replace(
        "    surface = largeur * hauteur\n"
        "    surface = surface + ",
        "    surface = 0\n").replace(
        "@SYNTAX INDENT\n",
        "@SYNTAX INDENT\nsurface = 1\n")
    row = score_triplet(combined, top)
    assert not row["assignment_form"]
    assert not row["full_compliance"]
    # Deux sorties littérales justes, sans assignation.
    literal = ("```uvi\n@UVI\n@SYNTAX INDENT\n! %s\n! %s\n```"
               % tuple(combined["expected_output"]))
    row = score_triplet(
        next(r for r in records
             if r["category"] == "assignment_only"), literal)
    assert row["parse"] and row["run"]
    assert not row["assignment_form"]
    assert not row["full_compliance"]
    # Construction interdite malgré valeurs justes.
    forbidden = reference.replace(
        "    _retour = surface\n",
        "    % 1 ->\n        surface = surface + 0\n"
        "    _retour = surface\n")
    row = score_triplet(combined, forbidden)
    assert row["forbidden_constructs_present"]
    assert not row["full_compliance"]
    # Affichage au lieu de _retour ; appel en expression.
    row = score_triplet(combined, reference.replace(
        "_retour = surface", "! surface"))
    assert not row["retour_form"]
    assert not row["full_compliance"]
    calls = [line for line in _code(combined).splitlines()
             if line.startswith("CALL ")]
    expr = reference
    for call in calls:
        args = re.search(r"\(([^)]*)\)", call).group(1)
        expr = expr.replace(
            call, "aire = %s(%s)" % (name, args))
    row = score_triplet(combined, expr)
    assert not row["call_form"]
    assert not row["full_compliance"]


def test_call_destination_imposed_rejects_renames():
    # Audit 7878142035 : sur call_only/triplet_combined,
    # renommer la destination imposée `aire` (appels et
    # affichages) donnait 6/6 full_compliance malgré la
    # consigne. Les trois variantes doivent échouer
    # call_form, références 12/12 conservées.
    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    assert all(score_triplet(
        r, r["messages"][2]["content"])["full_compliance"]
        for r in records)
    targets = [r for r in records if r["category"] in
               ("call_only", "triplet_combined")]
    assert len(targets) == 6
    variants = {
        "autre": lambda ref: ref.replace("aire", "autre"),
        "total_test": lambda ref: ref.replace(
            "aire", "total_test"),
        "first_only": lambda ref: ref.replace(
            "-> aire", "-> autre", 1).replace(
            "! aire", "! autre", 1),
    }
    for name, mutate in variants.items():
        for record in targets:
            row = score_triplet(
                record,
                mutate(record["messages"][2]["content"]))
            assert row["parse"] and row["run"], (name, row)
            assert row["vm_faithful_dev"], (name, row)
            assert not row["call_form"], (name, row)
            assert not row["component_diagnostic"], (name, row)
            assert not row["full_compliance"], (name, row)


def test_call_display_link_rejects_hardcoded_first_output():
    # Audit 7878220965 : premier appel incorrect + première
    # sortie écrite en dur passait 6/6, le second `! aire`
    # suffisant au test d'appartenance. Le lien immédiat
    # appel -> affichage de sa destination doit échouer.
    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    targets = [r for r in records if r["category"] in
               ("call_only", "triplet_combined")]
    assert len(targets) == 6
    for record in targets:
        ref = record["messages"][2]["content"]
        mutated = re.sub(
            r"CALL (\w+)\(\d+, \d+\) -> aire",
            r"CALL \1(1, 1) -> aire", ref, count=1).replace(
            "! aire", "! " + record["expected_output"][0], 1)
        row = score_triplet(record, mutated)
        assert row["parse"] and row["run"], row
        assert row["vm_faithful_dev"], row
        assert not row["call_form"], row
        assert not row["component_diagnostic"], row
        assert not row["full_compliance"], row
        # Référence intacte : lien présent, conforme.
        row = score_triplet(record, ref)
        assert row["call_form"] and row["full_compliance"], row


def test_provided_parts_rewrite_rejected_each_isolated_arm():
    # Ylan 6426774743 : réécrire une partie fournie hors
    # trou (valeurs pourtant justes, formes pourtant
    # vraies) n'est pas un succès du composant isolé.
    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    rewrites = {
        # _retour fourni réécrit, assignations du trou justes.
        "assignment_only": ("_retour = surface",
                            "_retour = surface + 0"),
        # Repro Ylan : commutation des opérandes de
        # l'assignation fournie, seul _retour à compléter.
        "retour_only": ("surface = largeur * hauteur",
                        "surface = hauteur * largeur"),
        # Assignation fournie commutée, CALL du trou justes.
        "call_only": ("surface = largeur * hauteur",
                      "surface = hauteur * largeur"),
    }
    for category, (old, new) in rewrites.items():
        record = next(r for r in records
                      if r["category"] == category)
        row = score_triplet(
            record, record["messages"][2]["content"]
            .replace(old, new))
        assert row["parse"] and row["run"]
        assert row["vm_faithful_dev"]
        assert row["assignment_form"] and row["retour_form"]
        assert row["call_form"]
        assert not row["provided_parts_preserved"]
        assert row["provided_parts_rewritten"]
        assert not row["component_diagnostic"]
        assert not row["full_compliance"]
    # Mise en forme seule : préservé (AST, pas texte brut).
    record = next(r for r in records
                  if r["category"] == "retour_only")
    row = score_triplet(
        record, record["messages"][2]["content"].replace(
            "surface = largeur * hauteur",
            "surface=largeur*hauteur"))
    assert row["provided_parts_preserved"]
    assert row["component_diagnostic"] and row["full_compliance"]
    # Nœud supplémentaire hors trou : non conforme aussi.
    row = score_triplet(
        record, record["messages"][2]["content"][:-3]
        + "! aire\n```")
    assert not row["provided_parts_preserved"]
    assert not row["full_compliance"]


def test_component_isolation_section3_nine_negatives():
    # Audit §3 (7878220965), Ylan 7878547813 : la
    # conservation du squelette ne garantit pas l'isolation.
    # 9 variantes (3 par famille) passaient provided_parts,
    # component et full ; elles doivent désormais échouer
    # component_isolation (diagnostic séparé des formes
    # brutes, qui restent vraies), component et full.
    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    variants = 0
    for record in records:
        ref = record["messages"][2]["content"]
        margin = re.search(
            r"surface = surface \+ (\d+)", ref).group(1)
        if record["category"] == "assignment_only":
            # Écriture _retour dans le trou, avant celle
            # fournie qui la recouvre.
            mutated = ref.replace(
                "    surface = largeur * hauteur\n",
                "    _retour = 0\n"
                "    surface = largeur * hauteur\n", 1)
        elif record["category"] == "retour_only":
            # Réaffectation de l'intermédiaire fournie dans
            # le trou retour, compensée au retour.
            mutated = ref.replace(
                "    _retour = surface\n",
                "    surface = surface + 1\n"
                "    _retour = surface - 1\n", 1)
        elif record["category"] == "triplet_combined":
            # Intermédiaire inutilisée, retour refait tout le
            # calcul depuis les paramètres.
            mutated = ref.replace(
                "    _retour = surface\n",
                "    _retour = largeur * hauteur + %s\n"
                % margin, 1)
        else:
            continue
        variants += 1
        row = score_triplet(record, mutated)
        assert row["parse"] and row["run"], row
        assert row["vm_faithful_dev"], row
        assert row["assignment_form"] and row["retour_form"], row
        assert row["call_form"], row
        assert row["provided_parts_preserved"], row
        assert not row["provided_parts_rewritten"], row
        assert not row["component_isolation"], row
        assert row["component_isolation_violation"], row
        assert not row["component_diagnostic"], row
        assert not row["full_compliance"], row
        # Référence intacte : isolation vraie.
        row = score_triplet(record, ref)
        assert row["component_isolation"], row
        assert not row["component_isolation_violation"], row
        assert row["component_diagnostic"], row
        assert row["full_compliance"], row
    assert variants == 9


def test_call_pair_contract_argument_order_and_exact_pairs():
    # Contrat Ylan 3788343 (feu vert Axel 2026-12-20) :
    # exactement deux paires CALL/affichage, arguments
    # exacts dans l'ordre. Le produit étant commutatif,
    # permuter les arguments garde trace et VM justes mais
    # doit échouer call_form ; une action supplémentaire de
    # niveau supérieur aussi. Référence absente du record :
    # refus fail-closed propre, pas StopIteration.
    import copy

    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    targets = [r for r in records if r["category"] in
               ("call_only", "triplet_combined")]
    assert len(targets) == 6
    for record in targets:
        ref = record["messages"][2]["content"]
        swapped = re.sub(
            r"CALL (\w+)\((\d+), (\d+)\) -> aire",
            r"CALL \1(\3, \2) -> aire", ref)
        assert swapped != ref
        row = score_triplet(record, swapped)
        assert row["parse"] and row["run"], row
        assert row["vm_faithful_dev"], row
        assert not row["call_form"], row
        assert not row["component_diagnostic"], row
        assert not row["full_compliance"], row
        extra = ref[:-3] + "! aire\n```"
        row = score_triplet(record, extra)
        assert not row["call_form"], row
        assert not row["full_compliance"], row
    # Arguments structurés ancrés absents (e866577) :
    # refus fail-closed propre, aucun corrigé parsé.
    broken = copy.deepcopy(records[0])
    del broken["expected_call_args"]
    row = score_triplet(broken, records[0]["messages"][2]["content"])
    assert not row["call_form"] and not row["full_compliance"], row


def test_component_isolated_e866577_nine_extra_controls():
    # Ylan 6427648929 : 9 contrôles supplémentaires (3 par
    # famille) faussement conformes sous l'ancien scorer,
    # VM pourtant fidèle. Contrat e866577 porté.
    from shion_data.triplet_diagnostic_panel import score_triplet
    records, _ = _panel()
    variants = 0
    for record in records:
        ref = record["messages"][2]["content"]
        if record["category"] == "assignment_only":
            mutated = ref.replace(
                "    surface = largeur * hauteur\n",
                "    largeur = largeur + 0\n"
                "    surface = largeur * hauteur\n", 1)
        elif record["category"] == "retour_only":
            mutated = ref.replace(
                "    _retour = surface\n",
                "    _retour = 0\n    _retour = surface\n", 1)
        elif record["category"] == "triplet_combined":
            mutated = ref.replace(
                "    surface = largeur * hauteur\n",
                "    surface = 0\n"
                "    surface = largeur * hauteur\n", 1)
        else:
            continue
        variants += 1
        row = score_triplet(record, mutated)
        assert row["parse"] and row["run"], row
        assert row["vm_faithful_dev"], row
        assert not row["component_isolated"], row
        assert not row["component_isolation"], row
        assert row["component_isolation_violation"], row
        assert not row["component_diagnostic"], row
        assert not row["full_compliance"], row
        row = score_triplet(record, ref)
        assert row["component_isolated"], row
        assert row["full_compliance"], row
    assert variants == 9
