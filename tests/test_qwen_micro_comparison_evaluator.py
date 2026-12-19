import re

import pytest

from shion_data.qwen_micro_comparison_evaluator import (
    BACKENDS, EXPECTED_MICRO_IDENTITY, QWEN_ARTIFACT,
    backend_request, backend_settings, expected_provenance,
    format_prompt, imposed_signature, llama_server_backend,
    checkout_identity, load_panel, main, merge_separate_reports,
    preflight_micro, preflight_micro_real, preflight_qwen,
    real_micro_backend, require_complete_checkout, run_backend,
    run_comparison, score, validate_row_implications)
from shion_data.synthetic import SYSTEM_PROMPT


def _records():
    records, _anchor = load_panel()
    return records


def _manifest_sha():
    return load_panel()[1]["manifest_sha256"]


def _real_report(records, label, backend):
    port = 18080 if label == "qwen2_5_coder_7b" else None
    return run_backend(
        records, label, backend,
        manifest_sha256=_manifest_sha(),
        provenance=expected_provenance(label, port=port))


def _reference(record):
    return record["messages"][2]["content"]


def test_fake_path_24_plus_24_prompts_and_settings():
    records = _records()
    seen = {label: [] for label in BACKENDS}

    def make(label):
        def fake(request, settings):
            seen[label].append((request, settings))
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        return fake

    results = run_comparison(
        records, {label: make(label) for label in BACKENDS},
        manifest_sha256=_manifest_sha())
    for label in BACKENDS:
        assert results[label]["generations"] == 24
        assert len(seen[label]) == 24
        assert [r["id"] for r in results[label]["rows"]] == \
            [r["id"] for r in records]
        assert all(s == backend_settings(label)
                   for _p, s in seen[label])
        assert results[label]["aggregate"]["triple_intersection"] == 0
        assert results[label]["aggregate"]["full_compliance"] == 0
    # Micro : un message utilisateur ; Qwen : système et
    # utilisateur distincts, jamais concaténés.
    assert seen["micro_v5"][0][0]["messages"] == [
        {"role": "user",
         "content": records[0]["messages"][1]["content"]}]
    assert seen["qwen2_5_coder_7b"][0][0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": records[0]["messages"][1]["content"]}]
    assert results["fake_backend"] is True
    assert format_prompt("micro_v5", records[0]) != \
        format_prompt("qwen2_5_coder_7b", records[0])
    paired = results["paired_micro_to_qwen"]["total"]
    assert paired["triple_intersection"]["n"] == 24
    assert paired["full_compliance"]["n"] == 24


def test_reference_passes_all_controls_24():
    for record in _records():
        row = score(record, _reference(record))
        assert row["parse"] and row["run"]
        assert row["vm_faithful_dev"]
        assert row["structural_compliance"]
        assert row["structural_scoped_imposed"]
        assert row["imposed_name_compliance"]
        assert row["signature_compliance"]
        assert row["semantic_check_passed"]
        assert row["triple_intersection"]
        assert row["full_compliance"]


def test_renamed_coherent_function_fails_name_and_signature_only():
    record = _records()[0]
    name, _params = imposed_signature(record)
    candidate = _reference(record).replace(name, "AutreNom")
    row = score(record, candidate)
    assert not row["imposed_name_compliance"]
    assert not row["signature_compliance"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]
    # Logique, structure et appel hors exemples restent mesurés
    # séparément sur la fonction réellement définie.
    assert row["structural_compliance"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]


def test_wrong_parameter_name_fails_signature_and_full():
    record = _records()[0]
    _name, params = imposed_signature(record)
    candidate = re.sub(r"\b%s\b" % re.escape(params[0]),
                       params[0] + "_bis", _reference(record))
    row = score(record, candidate)
    assert row["imposed_name_compliance"]
    assert not row["signature_compliance"]
    assert row["structural_compliance"]
    assert row["structural_scoped_imposed"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]
    # Ylan 6426139000/6426155594 : le paramètre renommé
    # conserve le triple diagnostic original, pas le critère
    # principal full_compliance (signature incluse).
    assert row["triple_intersection"]
    assert not row["full_compliance"]


def test_loop_in_auxiliary_fails_scoped_structure_and_full():
    record = _records()[0]
    name, params = imposed_signature(record)
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    args = ", ".join(params)
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF Auxiliaire(%s) ->\n"
        "    total = %s\n"
        "    %%%% total < %s ->\n"
        "        total = total + %s\n"
        "    _retour = total\n"
        "DEF %s(%s) ->\n"
        "    CALL Auxiliaire(%s) -> _retour\n"
        "%s\n```"
        % (args, params[0], params[2], params[1],
           name, args, args, calls))
    row = score(record, candidate)
    # Logique, nom, signature et appel hors exemples corrects,
    # structure présente quelque part dans le programme...
    assert row["parse"] and row["run"]
    assert row["vm_faithful_dev"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert row["structural_compliance"]
    # ...mais la boucle est dans l'auxiliaire, pas dans la
    # fonction imposée : scopée et full_compliance faux, le
    # triple diagnostic original reste vrai.
    assert not row["structural_scoped_imposed"]
    assert row["triple_intersection"]
    assert not row["full_compliance"]


def test_missing_structure_fails_structure_despite_correct_logic():
    record = next(r for r in _records()
                  if r["category"] == "def_nested_named")
    name, params = imposed_signature(record)
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    _retour = %s * %s * %s\n%s\n```"
        % (name, ", ".join(params), params[0], params[1],
           params[2], calls))
    row = score(record, candidate)
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert row["semantic_check_passed"]
    assert row["vm_faithful_dev"]
    assert not row["structural_compliance"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_memorized_nominal_outputs_fail_extra_call():
    record = _records()[0]
    name, params = imposed_signature(record)
    calls = [line for line in _reference(record).splitlines()
             if line.startswith(("CALL ", "! "))]
    args = [re.search(r"\(([^)]*)\)", line).group(1)
            .split(",")[0].strip()
            for line in calls if line.startswith("CALL ")]
    expected = record["expected_output"]
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    total = %s\n"
        "    %%%% total < %s ->\n"
        "        total = total + %s\n"
        "    ~ %s == %s ->\n"
        "        _retour = %s\n"
        "    || ->\n"
        "        ~ %s == %s ->\n"
        "            _retour = %s\n"
        "        || ->\n"
        "            _retour = 0\n"
        "%s\n```"
        % (name, ", ".join(params), params[0], params[2],
           params[1], params[0], args[0], expected[0],
           params[0], args[1], expected[1], "\n".join(calls)))
    row = score(record, candidate)
    assert row["parse"] and row["run"]
    assert row["structural_compliance"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    # Trace nominale mémorisée, appel hors exemples faux.
    assert not row["semantic_check_passed"]
    assert not row["vm_faithful_dev"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_backend_exception_counts_once_no_retry():
    records = _records()
    calls = {label: 0 for label in BACKENDS}

    def make(label):
        def backend(request, settings):
            calls[label] += 1
            raise RuntimeError("timeout simulé")
        return backend

    results = run_comparison(
        records, {label: make(label) for label in BACKENDS},
        manifest_sha256=_manifest_sha())
    assert calls == {"micro_v5": 24, "qwen2_5_coder_7b": 24}
    for label in BACKENDS:
        assert results[label]["aggregate"]["parse"] == 0


def test_real_entries_refused_without_confirmation():
    with pytest.raises(SystemExit, match="non confirmée"):
        main(["--run-micro", "--out", "/tmp/unused.json"])
    with pytest.raises(SystemExit, match="non confirmée"):
        main(["--run-qwen", "--out", "/tmp/unused.json"])


def test_condition_separate_from_loop_fails_structure_and_full():
    # Ylan 6426155594 : condition et boucle séparées dans le
    # bon DEF, logique correcte (incrément booléen dans la
    # boucle, condition ~ hors boucle) : condition_in_loop
    # exigée, structure/scopée/full faux malgré VM/nom/
    # signature vrais.
    record = next(r for r in _records()
                  if r["category"] == "def_condition_loop_named")
    name, params = imposed_signature(record)
    gain = int(re.search(r"ajoute (\d+), sinon",
                         record["messages"][1]["content"]).group(1))
    calls = "\n".join(
        line for line in _reference(record).splitlines()
        if line.startswith(("CALL ", "! ")))
    candidate = (
        "```uvi\n@UVI\n@SYNTAX INDENT\n"
        "DEF %s(%s) ->\n"
        "    total = %s\n"
        "    ~ total >= %s ->\n"
        "        marqueur = 1\n"
        "    || ->\n"
        "        marqueur = 0\n"
        "    %% %s ->\n"
        "        total = total + 1 + (total >= %s) * %d\n"
        "    _retour = total\n"
        "%s\n```"
        % (name, ", ".join(params), params[0], params[2],
           params[1], params[2], gain - 1, calls))
    row = score(record, candidate)
    assert row["parse"] and row["run"]
    assert row["vm_faithful_dev"]
    assert row["imposed_name_compliance"]
    assert row["signature_compliance"]
    assert not row["structural_compliance"]
    assert not row["structural_scoped_imposed"]
    assert not row["triple_intersection"]
    assert not row["full_compliance"]


def test_separate_reports_merge_and_infra_distinguished():
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]

    def fake(request, settings):
        return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"

    reports = [_real_report(records, label, fake)
               for label in BACKENDS]
    merged = merge_separate_reports(records, sha, reports)
    assert merged["comparable"] is True
    assert merged["paired_micro_to_qwen"]["total"][
        "full_compliance"]["n"] == 24
    # Manifeste divergent, texte brut ou réglages divergents :
    # refus fail-closed.
    import copy
    bad = copy.deepcopy(reports)
    bad[0]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifeste divergent"):
        merge_separate_reports(records, sha, bad)
    bad = copy.deepcopy(reports)
    bad[1]["rows"][0]["raw_output"] = "texte"
    with pytest.raises(ValueError, match="non conforme"):
        merge_separate_reports(records, sha, bad)
    bad = copy.deepcopy(reports)
    bad[0]["settings"] = dict(bad[0]["settings"], seed=42)
    with pytest.raises(ValueError, match="réglages divergents"):
        merge_separate_reports(records, sha, bad)
    # Panne d'infrastructure : distinguée, non comparable.
    def boom(request, settings):
        raise RuntimeError("runtime absent")

    infra = _real_report(records, "micro_v5", boom)
    assert infra["aggregate"]["infra_failure"] == 24
    merged = merge_separate_reports(
        records, sha, [infra, reports[1]])
    assert merged["comparable"] is False


def test_aggregator_refuses_conforming_row_without_parse_run():
    # Régression exacte Ylan 7874170020.
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]

    def fake(request, settings):
        return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"

    reports = [_real_report(records, label, fake)
               for label in BACKENDS]
    import copy
    bad = copy.deepcopy(reports)
    row = bad[0]["rows"][0]
    assert row["parse"] and row["run"]
    row.update({
        "parse": False, "run": False, "vm_faithful_dev": True,
        "structural_compliance": True,
        "structural_scoped_imposed": True,
        "imposed_name_compliance": True,
        "signature_compliance": True,
        "semantic_check_passed": True,
        "triple_intersection": True, "full_compliance": True})
    with pytest.raises(ValueError, match="sans parse|sans run"):
        validate_row_implications(row)
    with pytest.raises(ValueError, match="sans parse|sans run"):
        merge_separate_reports(records, sha, bad)
    # Même en recalculant agrégat et empreinte, les implications
    # restent refusées (pas un simple contrôle de hash).
    from shion_data.qwen_micro_comparison_evaluator import (
        _seal_report, aggregate)
    bad[0]["aggregate"] = aggregate(bad[0]["rows"])
    bad[0] = _seal_report(bad[0])
    with pytest.raises(ValueError, match="sans parse|sans run"):
        merge_separate_reports(records, sha, bad)


def test_aggregator_refuses_fake_and_tampered_provenance():
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]

    def fake(request, settings):
        return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"

    fake_report = run_backend(
        records, "micro_v5", fake, manifest_sha256=sha,
        provenance=expected_provenance(
            "micro_v5", fake_backend=True),
        fake_backend=True)
    real_qwen = _real_report(records, "qwen2_5_coder_7b", fake)
    with pytest.raises(ValueError, match="factice refusé"):
        merge_separate_reports(
            records, sha, [fake_report, real_qwen])

    import copy
    reports = [_real_report(records, label, fake)
               for label in BACKENDS]
    for mutate, pattern in (
            (lambda r: r.update(produced_by="autre"),
             "producteur divergent"),
            (lambda r: r.update(scorer_sha256="0" * 64),
             "scorer divergent"),
            (lambda r: r.update(protocol_sha256="0" * 64),
             "protocole divergent"),
            (lambda r: r["provenance"].update(
                checkpoint_identity=dict(
                    EXPECTED_MICRO_IDENTITY,
                    weights_sha256="0" * 64)),
             "provenance divergente"),
            (lambda r: r["journal"][0].update(raw_output="texte"),
             "journal .* non conforme"),
            (lambda r: r["aggregate"].update(full_compliance=24),
             "agrégat incohérent"),
            (lambda r: r.update(report_sha256="0" * 64),
             "empreinte de rapport incohérente")):
        bad = copy.deepcopy(reports)
        mutate(bad[0])
        with pytest.raises(ValueError, match=pattern):
            merge_separate_reports(records, sha, bad)
    # Journal publié : IDs/statuts/réglages seulement.
    assert all(set(entry) == {
        "id", "category", "attempt", "status",
        "settings_sha256"} for entry in reports[0]["journal"])


def test_real_micro_entry_preflight_before_engine_and_settings():
    order = []

    def identity(path):
        order.append(("identity", path))
        return dict(EXPECTED_MICRO_IDENTITY)

    def engine_factory(path):
        order.append(("engine", path))
        return object()

    def backend_factory(engine):
        def backend(instruction, cfg, seed):
            order.append(("call", instruction, cfg, seed))
            return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"
        return backend

    backend = real_micro_backend(
        "/checkpoint-v5", identity_fn=identity,
        engine_factory=engine_factory,
        backend_factory=backend_factory,
        checkout_fn=lambda: {"checkout_sha256": "a" * 64,
                             "tracked_files": 1, "clean": True})
    assert order[:2] == [("identity", "/checkpoint-v5"),
                         ("engine", "/checkpoint-v5")]
    records = _records()
    report = run_backend(
        records, "micro_v5", backend,
        manifest_sha256=_manifest_sha(),
        provenance=backend.provenance)
    assert report["fake_backend"] is False
    assert report["provenance"]["checkpoint_identity"] == \
        EXPECTED_MICRO_IDENTITY
    calls = [entry for entry in order if entry[0] == "call"]
    assert len(calls) == 24
    assert all(call[3] == 1234 for call in calls)
    assert all(call[2].temperature == 0.2
               and call[2].max_new_tokens == 160
               for call in calls)
    assert [entry["id"] for entry in backend.transmitted] == \
        [r["id"] for r in records]
    assert all(set(entry) == {"id", "roles", "settings_sha256"}
               for entry in backend.transmitted)
    # Identité divergente : refus avant construction du moteur.
    built = []
    with pytest.raises(SystemExit, match="identité Micro"):
        real_micro_backend(
            "/autre", identity_fn=lambda path: {
                "weights_sha256": "0" * 64,
                "tokenizer_sha256": "0" * 64,
                "weight_files": 1},
            engine_factory=lambda path: built.append(path),
            checkout_fn=lambda: {"checkout_sha256": "a" * 64,
                                 "tracked_files": 1,
                                 "clean": True})
    assert built == []
    assert preflight_micro(
        "/checkpoint-v5", identity_fn=identity) == \
        expected_provenance("micro_v5")


def test_qwen_preflight_pins_artifact_runtime_and_ram(tmp_path):
    gguf = tmp_path / QWEN_ARTIFACT["filename"]
    # Fichier creux de la taille épinglée : aucun poids réel,
    # hash injecté pour le test du prévol.
    with open(gguf, "wb") as handle:
        handle.write(b"GGUF")
        handle.truncate(QWEN_ARTIFACT["byte_size"])
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    checked = preflight_qwen(
        str(gguf), str(server),
        version_runner=lambda path: "version: 13525 (a902b6a89)",
        mem_reader=lambda: 9 << 30,
        hash_fn=lambda path: QWEN_ARTIFACT["sha256"])
    assert checked["mem_available_bytes"] == 9 << 30
    with pytest.raises(SystemExit, match="SHA-256 GGUF"):
        preflight_qwen(
            str(gguf), str(server),
            version_runner=lambda path: "b13525 a902b6a89",
            mem_reader=lambda: 9 << 30,
            hash_fn=lambda path: "0" * 64)
    with pytest.raises(SystemExit, match="version llama-server"):
        preflight_qwen(
            str(gguf), str(server),
            version_runner=lambda path: "b1 autre",
            mem_reader=lambda: 9 << 30,
            hash_fn=lambda path: QWEN_ARTIFACT["sha256"])
    with pytest.raises(SystemExit, match="RAM disponible"):
        preflight_qwen(
            str(gguf), str(server),
            version_runner=lambda path: "b13525 a902b6a89",
            mem_reader=lambda: 1 << 30,
            hash_fn=lambda path: QWEN_ARTIFACT["sha256"])


def test_llama_server_backend_local_distinct_messages_journal(
        tmp_path):
    gguf = tmp_path / QWEN_ARTIFACT["filename"]
    with open(gguf, "wb") as handle:
        handle.write(b"GGUF")
        handle.truncate(QWEN_ARTIFACT["byte_size"])
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    seen = {}

    class Process:
        def poll(self):
            return 0 if seen.get("ended") else None

        def terminate(self):
            seen["ended"] = True

        def wait(self, timeout=None):
            return 0

    def popen(command, **kwargs):
        seen["command"] = command
        seen["env"] = kwargs["env"]
        return Process()

    def request_json(port, endpoint, payload, api_key, timeout):
        command = seen["command"]
        assert port == int(command[command.index("--port") + 1])
        assert api_key == command[command.index("--api-key") + 1]
        if endpoint == "/v1/models":
            return {"data": [{"id": command[
                command.index("--alias") + 1]}]}
        seen.setdefault("payloads", []).append(payload)
        seen.setdefault("timeouts", []).append(timeout)
        return {"choices": [{"message": {
            "content": "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"}}]}

    records = _records()
    with llama_server_backend(
            str(gguf), str(server), port=18081,
            version_runner=lambda path: "b13525 a902b6a89",
            mem_reader=lambda: 9 << 30,
            hash_fn=lambda path: QWEN_ARTIFACT["sha256"],
            popen=popen, request_json=request_json,
            checkout_fn=lambda: {"checkout_sha256": "a" * 64,
                                 "tracked_files": 1,
                                 "clean": True}) as backend:
        report = run_backend(
            records, "qwen2_5_coder_7b", backend,
            manifest_sha256=_manifest_sha(),
            provenance=backend.provenance)
        transmitted = list(backend.transmitted)
    command = seen["command"]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "18081"
    assert command[command.index("--ctx-size") + 1] == "2048"
    # Ylan 7874278462/7874326465 : un slot, pas de warmup.
    assert command[command.index("--parallel") + 1] == "1"
    assert "--no-warmup" in command
    assert report["provenance"]["parallel_slots"] == 1
    assert report["provenance"]["context_tokens_per_slot"] == 2048
    assert report["provenance"]["warmup"] is False
    assert command[command.index("--threads") + 1] == "4"
    assert command[command.index("--n-gpu-layers") + 1] == "0"
    assert "--offline" in command and "--jinja" in command
    assert not any(k.startswith("LLAMA_ARG_")
                   for k in seen["env"])
    assert len(seen["payloads"]) == 24
    assert seen["timeouts"] == [180] * 24
    for payload, record in zip(seen["payloads"], records):
        assert payload["messages"] == [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": record["messages"][1]["content"]}]
        assert payload["temperature"] == 0.0
        assert payload["top_p"] == 1.0
        assert payload["top_k"] == 1
        assert payload["repeat_penalty"] == 1.0
        assert payload["max_tokens"] == 192
        assert payload["seed"] == 1234
        assert payload["stream"] is False
    assert report["provenance"]["port"] == 18081
    assert report["provenance"]["artifact"] == QWEN_ARTIFACT
    assert report["provenance"]["llama_cpp_build"] == "b13525"
    assert [entry["id"] for entry in transmitted] == \
        [r["id"] for r in records]
    assert all(set(entry) == {"id", "roles", "settings_sha256"}
               and entry["roles"] == ["system", "user"]
               for entry in transmitted)
    assert all("content" not in entry for entry in report["journal"])
    assert seen["ended"] is True


def test_wall_clock_90min_enforced_and_aggregator_refuses_over():
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]
    clock = {"t": 0.0}
    calls = []

    def backend(request, settings):
        calls.append(request["id"])
        clock["t"] += 1000.0  # 6 cas = 6000 s > 90 min
        return "```uvi\n@UVI\n@SYNTAX INDENT\n! 0\n```"

    report = run_backend(
        records, "micro_v5", backend, manifest_sha256=sha,
        provenance=expected_provenance("micro_v5"),
        monotonic=lambda: clock["t"])
    # Aucune génération au-delà de la limite : les cas restants
    # sont des pannes d'infrastructure, comparatif non comparable.
    assert len(calls) == 6
    assert report["wall_clock_max_seconds"] == 5400
    assert report["aggregate"]["infra_failure"] == 18
    assert [entry["status"] for entry in report["journal"][6:]] == \
        ["infra_failure"] * 18
    # Durée déclarée hors limite, même rescellée : refusée.
    import copy
    from shion_data.qwen_micro_comparison_evaluator import (
        _seal_report)
    qwen = _real_report(
        records, "qwen2_5_coder_7b",
        lambda request, settings: "```uvi\n! 0\n```")
    bad = copy.deepcopy(report)
    bad["wall_clock_seconds"] = 5400.001
    bad = _seal_report(bad)
    with pytest.raises(ValueError, match="durée murale"):
        merge_separate_reports(records, sha, [bad, qwen])


def test_same_complete_checkout_in_provenance_and_dirty_refused():
    records, anchor = load_panel()
    sha = anchor["manifest_sha256"]
    identity = checkout_identity()
    assert identity["tracked_files"] > 100
    assert len(identity["checkout_sha256"]) == 64
    micro = expected_provenance("micro_v5")
    qwen = expected_provenance("qwen2_5_coder_7b", port=18080)
    assert micro["checkout_sha256"] == \
        qwen["checkout_sha256"] == identity["checkout_sha256"]
    # Checkout différent déclaré : provenance refusée.
    fake = lambda request, settings: "```uvi\n! 0\n```"
    reports = [_real_report(records, label, fake)
               for label in BACKENDS]
    import copy
    bad = copy.deepcopy(reports)
    bad[0]["provenance"]["checkout_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="provenance divergente"):
        merge_separate_reports(records, sha, bad)
    # Arbre suivi non propre : entrée réelle refusée avant
    # tout chargement.
    with pytest.raises(SystemExit, match="checkout non propre"):
        require_complete_checkout(
            lambda: {"checkout_sha256": "a" * 64,
                     "tracked_files": 1, "clean": False})


def test_preflight_micro_real_no_generation_injected():
    order = []

    class Config:
        vocab_size = 2048
        d_model = 384
        n_layer = 8
        n_head = 6
        window = 256
        tokenizer = "bpe"
        use_rope = True
        tokenizer_merges_sha256 = (
            "e16c26f23f27eff5215a9b535400c0173340c4fe40ec44726d7"
            "b4c37fd491a09")

    class Cache:
        def get_layer(self, index):
            order.append(("layer", index))
            return {}

    class Engine:
        config = Config()
        cache = Cache()
        _bpe = object()

        def chat(self, *args, **kwargs):
            raise AssertionError("génération interdite au prévol")

    def identity(path):
        order.append(("identity", path))
        return dict(EXPECTED_MICRO_IDENTITY)

    def engine_factory(path):
        order.append(("engine", path))
        return Engine()

    result = preflight_micro_real(
        "/checkpoint-v5", identity_fn=identity,
        engine_factory=engine_factory,
        checkout_fn=lambda: {"checkout_sha256": "b" * 64,
                             "tracked_files": 625,
                             "clean": True})
    assert result["generation_performed"] is False
    assert result["layers_loaded_checked"] == 8
    assert result["settings"] == backend_settings("micro_v5")
    assert result["wall_clock_max_seconds"] == 5400
    assert order[:2] == [("identity", "/checkpoint-v5"),
                         ("engine", "/checkpoint-v5")]
    assert [entry for entry in order
            if entry[0] == "layer"] == \
        [("layer", i) for i in range(8)]
    # Checkout sale : refus avant identité et chargement.
    order.clear()
    with pytest.raises(SystemExit, match="checkout non propre"):
        preflight_micro_real(
            "/checkpoint-v5", identity_fn=identity,
            engine_factory=engine_factory,
            checkout_fn=lambda: {"checkout_sha256": "b" * 64,
                                 "tracked_files": 625,
                                 "clean": False})
    assert order == []
    # CLI sans confirmation : aucun chargement.
    with pytest.raises(SystemExit, match="prévol Micro réel"):
        main(["--preflight-micro"])
