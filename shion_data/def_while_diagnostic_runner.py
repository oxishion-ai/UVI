"""Candidat de lancement indépendant, sans autorisation précréée.
Exige le GO final explicite pour cinq empreintes et un seul run.
Aucun modèle ne démarre à l'import. Aucun corpus historique n'est chargé.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import secrets
import socket
import subprocess
import sys
import time

BASE = "f9a1308469e6fb842089c669540a1f3154c4187b"
TRANSPORT = "21903db9de512bc46f8ce196533246242684894c"
MODEL_SHA = "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"
MODEL_ALIAS = "qwen2.5-coder-7b-external-reference"
SETTINGS = dict(temperature=0.0, top_p=1.0, top_k=1, repeat_penalty=1.0,
                max_tokens=192, seed=1234, context_tokens=2048, threads=4,
                per_case_timeout_seconds=180, snapshot_wait_seconds=300,
                ack_timeout_seconds=90, wall_clock_max_seconds=2700,
                max_requests=8, retries=0)
SYSTEM = "Tu écris du code UVI. Réponds uniquement par le script UVI brut."
REMINDER = ("\nRappel : @UVI ; DEF Nom(parametres) -> puis corps indenté ; "
            "%% condition -> puis corps indenté ; _retour = expression ; "
            "CALL Nom(arguments) -> resultat ; ! resultat.")
INVARIANT = ("\nAvant de répondre, vérifie la condition d'arrêt, la valeur "
             "initiale, la progression de la variable de contrôle à chaque tour, "
             "l'accumulateur et la valeur renvoyée, y compris si zéro tour.")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
INT = re.compile(r"-?(?:0|[1-9][0-9]{0,5})\Z")
ARMS = ("rappel", "rappel_invariant")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_json(value):
    return digest_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   separators=(",", ":")).encode())


def digest_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def demand(condition, why):
    if not condition:
        raise ValueError(why)


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=10).strip()


def validate_observation_lot(lot):
    """Schema-only private preflight: no server, model, execution or approval.

    Retired diagnostic lot IDs are refused; each new lot still needs its own
    exact signed SHA-256 at the real-run gate.
    """
    demand(set(lot) == {"schema", "lot_id", "cases"}, "lot_schema")
    demand(type(lot["schema"]) is int and lot["schema"] == 1
           and isinstance(lot["lot_id"], str)
           and re.fullmatch(r"def-while-observation-[a-z0-9][a-z0-9-]{0,40}", lot["lot_id"]) is not None,
           "lot_id")
    demand(len(lot["cases"]) == 4, "case_count")
    ids, names = set(), set()
    for case in lot["cases"]:
        demand(set(case) == {"id", "family", "function", "params",
                             "instruction", "visible", "probes"}, "case_schema")
        demand(IDENT.fullmatch(case["id"]) and IDENT.fullmatch(case["function"])
               and case["id"] not in ids and case["function"] not in names,
               "duplicate_or_invalid_id")
        ids.add(case["id"]); names.add(case["function"])
        demand(isinstance(case["family"], str) and IDENT.fullmatch(case["family"]), "family_label")
        params = case["params"]
        demand(isinstance(params, list) and 1 <= len(params) <= 3
               and len(params) == len(set(params))
               and all(IDENT.fullmatch(p) and p != "_retour" for p in params),
               "params")
        demand(isinstance(case["instruction"], str) and
               0 < len(case["instruction"]) <= 1500, "instruction")
        demand(len(case["visible"]) == 2 and 3 <= len(case["probes"]) <= 5,
               "probe_count")
        seen = set()
        for row in case["visible"] + case["probes"]:
            demand(set(row) == {"args", "expected"}, "row_schema")
            args = row["args"]
            demand(isinstance(args, list) and len(args) == len(params)
                   and all(type(x) is int and 0 <= x <= 100 for x in args)
                   and type(row["expected"]) is int and abs(row["expected"]) <= 1000000,
                   "row_values")
            demand(tuple(args) not in seen, "duplicate_probe")
            seen.add(tuple(args))
        demand(len(case["probes"]) >= 3, "missing_control_base")
        base_probe = case["probes"][2]
        for i in range(len(params)):
            demand(any(row["expected"] != base_probe["expected"] and
                       [j for j,(a,b) in enumerate(zip(row["args"], base_probe["args"]))
                        if a != b] == [i] for row in case["probes"]),
                   "missing_discriminating_parameter_control")
    return lot


APPROVAL_PURPOSE = "def_while_observation_real_v1"
REAL_RUN_ID = re.compile(r"obs-real-[a-z0-9][a-z0-9-]{0,46}\Z")
CHECKOUT_SHA = re.compile(r"[a-f0-9]{40}\Z")
APPROVAL_KEYS = {"purpose", "run_id", "max_requests", "retries",
                 "runner_sha256", "lot_sha256", "checkout_sha", "server_sha256",
                 "model_sha256", "runner_go", "lot_go", "real_generation_go"}


def validate_signed_approval(approval, run_id):
    """Validate a local record of the owner's explicit final five-pin GO.

    No approval file is generated here. The orchestrator may create one only
    after the owner has signed the exact five identities and single run ID.
    This is an authorization record, not a cryptographic user signature.
    """
    demand(isinstance(approval, dict) and set(approval) == APPROVAL_KEYS,
           "final_approval_schema")
    demand(approval["purpose"] == APPROVAL_PURPOSE, "final_approval_purpose")
    demand(isinstance(run_id, str) and REAL_RUN_ID.fullmatch(run_id)
           and approval["run_id"] == run_id, "final_run_id")
    demand(all(approval[k] is True for k in
               ("runner_go", "lot_go", "real_generation_go")), "final_go_missing")
    demand(type(approval["max_requests"]) is int and
           approval["max_requests"] == SETTINGS["max_requests"] == 8 and
           type(approval["retries"]) is int and approval["retries"] == SETTINGS["retries"] == 0,
           "final_request_limits")
    demand(all(isinstance(approval[k], str) and SHA.fullmatch(approval[k])
               for k in ("runner_sha256", "lot_sha256", "server_sha256", "model_sha256")),
           "final_sha256_format")
    demand(isinstance(approval["checkout_sha"], str) and
           CHECKOUT_SHA.fullmatch(approval["checkout_sha"]), "final_checkout_format")
    demand(approval["model_sha256"] == MODEL_SHA, "wrong_external_7b")
    return approval


def read_signed_approval(path, run_id):
    demand(isinstance(path, (str, Path)) and bool(path), "final_approval_required")
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            demand(key not in result, "final_approval_duplicate_key")
            result[key] = value
        return result
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(4097)
        demand(len(raw) <= 4096, "final_approval_size")
        approval = json.loads(raw, object_pairs_hook=unique_keys)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError("final_approval_unreadable") from None
    return validate_signed_approval(approval, run_id)


def verify_signed_checkout(approval):
    demand(approval["runner_sha256"] == digest_file(__file__), "runner_identity")
    checkout = git("rev-parse", "HEAD")
    demand(approval["checkout_sha"] == checkout and CHECKOUT_SHA.fullmatch(checkout),
           "checkout_identity")
    demand(not git("status", "--porcelain", "--untracked-files=no"), "dirty_checkout")
    root = Path(git("rev-parse", "--show-toplevel")).resolve()
    demand(Path.cwd().resolve() == root and Path(__file__).resolve() ==
           root / "shion_data/def_while_diagnostic_runner.py", "runner_location")
    subprocess.run(["git", "ls-files", "--error-unmatch",
                    "shion_data/def_while_diagnostic_runner.py"], check=True,
                   stdout=subprocess.DEVNULL, timeout=10)
    for parent in (BASE, TRANSPORT, "39eba7e3e360a94ec1781850ca97540a75d6f027"):
        subprocess.run(["git", "merge-base", "--is-ancestor", parent, checkout],
                       check=True, timeout=10)
    return checkout


def load_and_validate(lot_path, approval, server_path, model_path, run_id):
    """All five signed identities checked before local server startup."""
    validate_signed_approval(approval, run_id)
    checkout = verify_signed_checkout(approval)
    with Path(lot_path).open("rb") as stream:
        raw = stream.read(32768)
    demand(len(raw) < 32768, "lot_too_large")
    demand(approval["lot_sha256"] == digest_bytes(raw), "lot_identity")
    lot = validate_observation_lot(json.loads(raw))
    server = Path(server_path).resolve(strict=True)
    model = Path(model_path).resolve(strict=True)
    demand(digest_file(server) == approval["server_sha256"], "server_identity")
    demand(digest_file(model) == approval["model_sha256"] == MODEL_SHA, "wrong_external_7b")
    return lot, checkout, server, model


def claim_once(approval_path, run_id, approval):
    """Consume this run locally, before creating any server or sending requests.

    The same run ID cannot be repeated in this approval directory even if the
    approval filename is changed. Cross-environment loss is covered by the
    orchestrator's private durable snapshot ledger and no-relaunch policy.
    """
    from shion_data.while_backup_mailbox import atomic_create
    validate_signed_approval(approval, run_id)
    parent = Path(approval_path).resolve(strict=True).parent
    receipt = parent / (run_id + ".consumed")
    payload = (digest_json(approval) + "\n").encode("ascii")
    try:
        atomic_create(receipt, payload)
    except FileExistsError:
        raise ValueError("final_approval_already_consumed") from None


def make_prompt(case, arm):
    # Private probes, expected outputs and oracle never enter messages.
    inputs = " puis ".join("(" + ", ".join(map(str, r["args"])) + ")"
                           for r in case["visible"])
    header = "DEF " + case["function"] + "(" + ", ".join(case["params"]) + ")"
    prompt = (case["instruction"] + " Définis exactement " + header +
              ". Utilise un seul WHILE (%%) dans cette fonction. " +
              "Rends la valeur via _retour. Appelle exactement cette fonction avec " +
              inputs + " et affiche chaque résultat immédiatement après l'appel. " +
              "Pas de code en dehors de la DEF et de ces deux CALL/affichages.")
    return prompt + REMINDER + (INVARIANT if arm == ARMS[1] else "")


def expression_allowed(value):
    # Restrictive numeric subset; unsupported syntax is not credited.
    if not isinstance(value, str) or len(value) > 160:
        return False
    try:
        root = ast.parse(value.strip(), mode="eval")
    except SyntaxError:
        return False
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
               ast.UnaryOp, ast.UAdd, ast.USub, ast.Compare, ast.Eq, ast.NotEq,
               ast.Lt, ast.LtE, ast.Gt, ast.GtE)
    return all(isinstance(n, allowed) and
               (not isinstance(n, ast.Constant) or
                type(n.value) is int and abs(n.value) <= 1000000) and
               (not isinstance(n, ast.Name) or IDENT.fullmatch(n.id))
               for n in ast.walk(root))


def candidate_structure(code, case):
    import uvi_engine as e
    nodes = e.UVIParser(e.UVILexer()).parse_program(code.splitlines())
    nodes = [n for n in nodes if isinstance(n, e.SignatureNode) is False]
    if len(nodes) != 5 or not isinstance(nodes[0], e.DefNode):
        return None, "root_shape"
    fn = nodes[0]
    if fn.name != case["function"] or list(fn.params) != case["params"]:
        return None, "identity_signature"
    body = fn.body
    loops = [n for n in body if isinstance(n, e.WhileNode)]
    if len(loops) != 1 or not body or not isinstance(body[-1], e.AssignNode):
        return None, "while_scope"
    last = body[-1]
    if last.var != "_retour" or last.is_call or not expression_allowed(last.expr):
        return None, "return_shape"
    for n in body:
        if isinstance(n, e.AssignNode):
            if n.is_call or not IDENT.fullmatch(n.var) or not expression_allowed(n.expr):
                return None, "unsafe_or_unsupported_assignment"
        elif isinstance(n, e.WhileNode):
            if getattr(n, "tab_length", None) is not None or not expression_allowed(n.condition):
                return None, "unsupported_condition"
            if not n.body:
                return None, "empty_while"
            for inner in n.body:
                if not isinstance(inner, e.AssignNode) or inner.is_call or (
                    not IDENT.fullmatch(inner.var) or inner.var == "_retour" or
                    not expression_allowed(inner.expr)):
                    return None, "unsupported_while_body"
        else:
            return None, "unsupported_effect"
    for pos, expected in enumerate(case["visible"]):
        call, out = nodes[1+2*pos:3+2*pos]
        if isinstance(call, e.AssignNode) and call.is_call and isinstance(call.call_node, e.CallNode):
            dest, call = call.var, call.call_node
        elif isinstance(call, e.CallNode):
            dest = call.dest
        else:
            return None, "call_shape"
        if call.name != fn.name or not dest or not IDENT.fullmatch(dest):
            return None, "call_identity"
        if (len(call.args) != len(expected["args"]) or
            not all(INT.fullmatch(str(x).strip()) for x in call.args) or
            [int(str(x).strip()) for x in call.args] != expected["args"]):
            return None, "call_arguments_or_order"
        if not isinstance(out, e.PrintNode) or out.expr.strip() != dest:
            return None, "call_result_not_displayed"
    # Preserve physical function source exactly for *separate* control probes.
    # No replacement or repair of the submitted script.
    lines = code.splitlines(keepends=True)
    if len(lines) < 4 or lines[0].strip() != "@UVI" or not lines[1].startswith("DEF "):
        return None, "noncanonical_source"
    end = next((i for i in range(2, len(lines))
                if lines[i].strip() and not lines[i][0].isspace()), None)
    if end is None:
        return None, "noncanonical_source"
    prefix = "".join(lines[:end])
    pnodes = e.UVIParser(e.UVILexer()).parse_program(prefix.splitlines())
    pdefs = [n for n in pnodes if not isinstance(n, e.SignatureNode)]
    if len(pdefs) != 1 or pdefs[0] != fn:
        return None, "source_span_unverifiable"
    return prefix, "ok"


def trace_check(code, expected):
    from shion_data.contract_runtime import run_tree_walker, run_vm
    try:
        tw, diag = run_tree_walker(code)
    except Exception:
        return {"run": False, "vm_agree": False, "trace_exact": False,
                "first_gap": "tree_walker_exception"}
    try:
        vm, trap, returned = run_vm(code)
    except Exception:
        return {"run": False, "vm_agree": False, "trace_exact": False,
                "first_gap": "vm_exception"}
    tw, vm, expected = list(map(str, tw)), list(map(str, vm)), list(map(str, expected))
    run = not diag and trap is None
    gap = ("tree_walker_error" if diag else "vm_trap" if trap is not None else
           "vm_disagreement" if tw != vm else "trace_mismatch" if tw != expected
           else "call_return_unproven" if not returned else "ok")
    first = next((i for i, (a, b) in enumerate(zip(tw, expected)) if a != b),
                 min(len(tw), len(expected)) if len(tw) != len(expected) else None)
    # No raw candidate, prompt, output value, error text or correction in saved data.
    return {"run": bool(run), "vm_agree": bool(run and tw == vm),
            "trace_exact": bool(run and tw == vm == expected and returned),
            "first_gap": gap, "first_trace_mismatch": first,
            "vm_trap_code": trap if trap in {"RUNAWAY","INFINITE_LOOP","MAX_RECURSION",
                                            "INVALID_OPERATION","DIVISION_BY_ZERO"} else
                           "other" if trap is not None else None}


def score_worker(case, text):
    from shion_data.def_while_observability import observe
    observation = observe(text)
    if observation["format_code"] != "FORMAT_OK":
        return {"format": False, "parse": None, "vm_faithful_dev": False,
                "first_gap": "raw_format", "observation": observation}
    if observation["parse"]["code"] != "PARSE_OK":
        return {"format": True, "parse": False, "vm_faithful_dev": False,
                "first_gap": "parse", "observation": observation}
    code = text
    try:
        prefix, gap = candidate_structure(code, case)
    except Exception:
        return {"format": True, "parse": True, "structural_scope": None,
                "vm_faithful_dev": None, "first_gap": "scorer_structure_exception", "observation": observation}
    if prefix is None:
        return {"format": True, "parse": True, "structural_scope": False,
                "vm_faithful_dev": False, "first_gap": gap, "observation": observation}
    visible = trace_check(code, [x["expected"] for x in case["visible"]])
    probes = []
    for row in case["probes"]:
        args = ", ".join(map(str, row["args"]))
        control = prefix + f"CALL {case['function']}({args}) -> probe_result\n! probe_result\n"
        probes.append(trace_check(control, [row["expected"]]))
    good = visible["trace_exact"] and all(p["trace_exact"] for p in probes)
    return {"format": True, "parse": True, "structural_scope": True,
            "visible": visible, "probes": probes, "vm_faithful_dev": bool(good),
            "while_effective_use": "unverifiable",
            "full_compliance": None, "observation": observation,
            "first_gap": next((p["first_gap"] for p in [visible]+probes
                               if not p["trace_exact"]), "ok_behavior_only")}


def bounded_score(case, text, timeout):
    # Separate worker, restricted AST, hard timeout and resource limits.
    # Input through pipe only, not a file or argument.
    try:
        result = subprocess.run([sys.executable, "-m",
             "shion_data.def_while_diagnostic_runner", "--worker"],
             input=json.dumps({"case": case, "text": text}), text=True,
             env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"},
             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
             timeout=max(0.1, min(30, timeout)), check=True)
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return {"vm_faithful_dev": None, "first_gap": "scorer_infra_failure"}


def worker():
    # Worker has no model or network code path.
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_AS, (768*1024**2, 768*1024**2))
    data = json.loads(sys.stdin.read(65536))
    with contextlib.redirect_stdout(sys.stderr):
        result = score_worker(data["case"], data["text"])
    print(json.dumps(result))


def curl_json(port, path, key, payload=None, timeout=5):
    # Loopback only; disable redirects and proxy. Hard per-request wall timeout.
    cmd = ["curl", "--disable", "--silent", "--show-error", "--fail", "--noproxy", "*",
           "--max-redirs", "0", "--proto", "=http",
           "--max-time", str(timeout), "--max-filesize", "65536",
           "-H", f"Authorization: Bearer {key}",
           "-H", "Content-Type: application/json", f"http://127.0.0.1:{port}{path}"]
    data = None
    if payload is not None:
        cmd.extend(["--request", "POST", "--data-binary", "@-"])
        data = json.dumps(payload)
    p = subprocess.run(cmd, input=data, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, timeout=timeout+1, check=True)
    return json.loads(p.stdout)


@contextlib.contextmanager
def local_server(server, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    argv = [str(server), "--model", str(model), "--host", "127.0.0.1",
            "--port", str(port), "--alias", MODEL_ALIAS, "--ctx-size", "2048",
            "--parallel", "1", "--no-warmup", "--threads", "4", "--n-gpu-layers", "0",
            "--offline", "--jinja", "--api-key", key]
    env = {k:v for k,v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    child = subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and child.poll() is None:
            try:
                result = curl_json(port, "/v1/models", key)
                if [x.get("id") for x in result.get("data", [])] == [MODEL_ALIAS]:
                    break
            except (subprocess.SubprocessError, ValueError):
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError("local_server_not_ready")
        yield port, key
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()


def run(args):
    # First action: reject absent, malformed, retired or unsigned approval.
    # No lot/asset access, mailbox, server or worker before this gate.
    approval_path = getattr(args, "approval", None)
    run_id = getattr(args, "run_id", None)
    approval = read_signed_approval(approval_path, run_id)
    lot, checkout, server, model = load_and_validate(
        args.lot, approval, args.server, args.model, run_id)
    from shion_data.while_backup_mailbox import BackupMailbox
    claim_once(approval_path, run_id, approval)
    pins = {"manifest_sha256": approval["lot_sha256"],
            "protocol_sha256": digest_json({p:digest_file(p) for p in
                    ("shion_data/def_while_diagnostic_runner.py",
                     "shion_data/while_backup_mailbox.py", "shion_data/library-supervisor.js",
                     "shion_data/def_while_observability.py")}),
            "scorer_sha256": digest_json({p:digest_file(p) for p in
                    ("uvi_engine.py", "shion_data/contract_runtime.py",
                     "shion_data/contract_verifier.py", "shion_data/def_while_diagnostic_runner.py",
                     "shion_data/def_while_observability.py")}),
            "settings_sha256": digest_json(SETTINGS)}
    schedule = [(case, arm) for i, case in enumerate(lot["cases"])
                for arm in (ARMS if i%2==0 else ARMS[::-1])]
    demand(len(schedule) == SETTINGS["max_requests"], "schedule_size")
    box = BackupMailbox(args.mailbox, args.run_id, ack_timeout=90)
    started = time.monotonic()
    rows = []
    def remaining():
        return SETTINGS["wall_clock_max_seconds"] - (time.monotonic()-started)
    def report(phase, inflight=None, summary=None):
        data = {**pins, "mode":"while_lock_diagnostic_real", "fake_backend":False,
                "partial":phase!="final","generations_in_flight":int(inflight is not None),
                "per_case_timeout_seconds":180, "lot_id":lot["lot_id"],
                "checkout":checkout, "model_sha256":MODEL_SHA,
                "server_sha256":approval["server_sha256"], "settings":SETTINGS,
                "inflight":inflight, "rows":list(rows),
                "scheduled":len(schedule), "attempted":len(rows),
                "measured":sum(row.get("measured") is True for row in rows),
                "completed_responses":sum(row.get("status")=="response" for row in rows),
                "not_sent":len(schedule)-len(rows)-int(inflight is not None), "summary":summary}
        data["report_sha256"] = digest_json(data)
        box.seal(phase, data)
    # Mandatory verified off-host acknowledgement before process startup.
    report("preflight")
    with local_server(server, model) as (port, key):
        for case, arm in schedule:
            if remaining() <= 0:
                break
            prompt = make_prompt(case, arm)
            identity = {"id":case["id"], "family":case["family"], "arm":arm, "prompt_sha256":digest_bytes(prompt.encode())}
            report("before_request", identity)
            budget = min(180.0, remaining())
            if budget <= 0:
                # Not dispatched; final report leaves this entry unsent.
                break
            try:
                payload = dict(model=MODEL_ALIAS, messages=[
                    {"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
                    **{k:SETTINGS[k] for k in ("temperature","top_p","top_k","repeat_penalty","max_tokens","seed")})
                response = curl_json(port, "/v1/chat/completions", key, payload, budget)
                demand(response.get("model") == MODEL_ALIAS, "response_model")
                choices = response["choices"]
                demand(len(choices)==1, "choice_count")
                choice = choices[0]
                text = choice["message"]["content"]
                reason = choice["finish_reason"]
                demand(isinstance(text,str) and reason in {"stop","length"}, "response_shape")
                if remaining() <= 0:
                    row = {**identity,"attempted":True,"measured":False,
                           "status":"wall_clock_overrun"}
                else:
                    score = bounded_score(case,text,remaining())
                    row = ({**identity,"attempted":True,"measured":False,
                            "status":"wall_clock_overrun"} if remaining() <= 0 else
                           {**identity,"attempted":True,
                            "measured":score.get("vm_faithful_dev") is not None,
                            "status":"response","stop_reason":reason,
                            "response_sha256":digest_bytes(text.encode()),"score":score})
            except (KeyError, TypeError, ValueError, AttributeError, IndexError,
                    subprocess.SubprocessError, OSError):
                row = {**identity,"attempted":True,"measured":False,"status":"infra_failure"}
            rows.append(row)
            report("after_entry")  # fail closed before next request
    # Matched pairs only, no score on missing or infrastructure-failed entries.
    pairs = []
    for case in lot["cases"]:
        entries = [r for r in rows if r["id"] == case["id"] and r.get("measured")]
        if len(entries) == 2 and {r["arm"] for r in entries} == set(ARMS):
            pairs.append({"id":case["id"], **{r["arm"]:r["score"]["vm_faithful_dev"] for r in entries}})
    # Summary is introduced only after all request ACKs; same pins retained.
    # summary is separate from case rows to retain exact denominators.
    report("final", summary={"paired":pairs,"complete_pairs":len(pairs),
           "gains":sum(p[ARMS[1]] and not p[ARMS[0]] for p in pairs),
           "losses":sum(p[ARMS[0]] and not p[ARMS[1]] for p in pairs),
           "incomplete_pairs":len(lot["cases"])-len(pairs)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run", action="store_true")
    for name in ("lot","approval","server","model","mailbox","run-id"):
        parser.add_argument("--"+name)
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    if not args.run or not all(getattr(args,k) for k in
                               ("lot","approval","server","model","mailbox","run_id")):
        parser.error("Aucun lancement sans --run, lot, approbation double et stockage.")
    run(args)


if __name__ == "__main__":
    main()
