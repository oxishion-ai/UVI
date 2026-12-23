"""One future external-reference-only diagnostic, requiring explicit final GO.

--preflight and --dry-run are inert with respect to the model. The real path
cannot create its own authorization. Never use an old lot or repeat a run.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from shion_data import def_while_diagnostic_runner as old
from shion_data import def_while_grammar_wire_prep as wire
from shion_data import def_while_grammar_integration_preflight as prep
from shion_data.while_backup_mailbox import BackupMailbox, atomic_create

ROOT = Path(__file__).resolve().parents[1]
PARENT = "04c4e1ea27c2aaca1069c0a06ae8ac26022b58d3"
PURPOSE = "def_while_grammar_real_v1"
SERVER_SHA = "065762153b9abb761eb56d280efd96ba82f8f9b98fc4fee433e0a97f51cdaac5"
LIB_MANIFEST_SHA = "e16ab8e2af3b11be4b14470383bea2863a30f5fad830c580cc2dd3c17f1c149e"
REAL_RUN = re.compile(r"grammar-real-[a-z0-9][a-z0-9-]{0,40}\Z")
FAKE_RUN = re.compile(r"grammar-synthetic-[a-z0-9][a-z0-9-]{0,40}\Z")
PIN_KEYS = ("runner_sha256", "lot_sha256", "checkout_sha", "server_sha256",
            "model_sha256", "grammar_sha256", "protocol_sha256")
GO_KEYS = {"purpose", "run_id", "max_requests", "retries", "runner_go",
           "lot_go", "real_generation_go", *PIN_KEYS}
COMPONENTS = (
    "shion_data/def_while_grammar_launch.py",
    "shion_data/def_while_grammar_wire_prep.py",
    "shion_data/def_while_grammar_prep.py",
    "shion_data/grammars/def_while_indented.gbnf",
    "shion_data/def_while_grammar_integration_preflight.py",
    "shion_data/def_while_diagnostic_runner.py",
    "shion_data/def_while_observability.py",
    "shion_data/while_backup_mailbox.py",
    "shion_data/library-supervisor.js",
    "shion_data/contract_runtime.py",
    "shion_data/contract_verifier.py",
    "uvi_engine.py",
)
SETTINGS = old.SETTINGS.copy()


def unique_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            old.demand(k not in result, "duplicate_key")
            result[k] = v
        return result
    def constant(_):
        raise ValueError("nonfinite_json")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def validate_approval(value, run_id):
    old.demand(type(value) is dict and set(value) == GO_KEYS, "approval_schema")
    old.demand(value["purpose"] == PURPOSE and isinstance(run_id, str)
               and REAL_RUN.fullmatch(run_id) and value["run_id"] == run_id,
               "approval_purpose_or_run")
    old.demand(all(value[k] is True for k in ("runner_go","lot_go","real_generation_go")), "missing_go")
    old.demand(type(value["max_requests"]) is int and value["max_requests"] == 8
               and type(value["retries"]) is int and value["retries"] == 0, "approval_limits")
    for k in PIN_KEYS:
        regex = old.CHECKOUT_SHA if k == "checkout_sha" else old.SHA
        old.demand(type(value[k]) is str and regex.fullmatch(value[k]), "approval_identity_format")
    old.demand(value["server_sha256"] == SERVER_SHA
               and value["model_sha256"] == old.MODEL_SHA
               and value["grammar_sha256"] == wire.PINNED_GRAMMAR, "pinned_assets")
    return value


def read_approval(path, run_id):
    old.demand(bool(path), "approval_required")
    with Path(path).open("rb") as f:
        raw = f.read(4097)
    old.demand(len(raw) <= 4096, "approval_size")
    return validate_approval(unique_json(raw), run_id)


def checkout_identity():
    old.demand(Path.cwd().resolve() == ROOT, "checkout_location")
    old.demand(not old.git("status","--porcelain","--untracked-files=all"), "dirty_checkout")
    sha = old.git("rev-parse","HEAD")
    old.demand(old.CHECKOUT_SHA.fullmatch(sha)
               and old.git("rev-parse","HEAD^") == PARENT, "checkout_parent")
    for name in COMPONENTS:
        old.git("ls-files","--error-unmatch",name)
    return sha


def protocol_identity():
    return old.digest_json({"components":{p:old.digest_file(ROOT/p) for p in COMPONENTS},
                            "settings":SETTINGS, "server":SERVER_SHA, "model":old.MODEL_SHA,
                            "release_libraries":LIB_MANIFEST_SHA})


def verify_lot(path):
    with Path(path).open("rb") as f:
        raw = f.read(32768)
    old.demand(len(raw)<32768,"lot_size")
    lot = old.validate_observation_lot(unique_json(raw))
    old.demand(lot["lot_id"].startswith("def-while-observation-grammar-")
               and all(not c["id"].startswith("wire_fixture_") for c in lot["cases"]),
               "grammar_lot_namespace")
    return lot, old.digest_bytes(raw)


def schedule_for(cases):
    old.demand(len(cases)==4 and len({c["id"] for c in cases})==4, "paired_cases")
    schedule = []
    for i,c in enumerate(cases):
        a,b = wire.build_pair(c)
        baseline,constrained = map(unique_json,(a,b))
        grammar = constrained.pop("grammar")
        old.demand(baseline == constrained and wire.sha(grammar.encode()) == wire.PINNED_GRAMMAR,
                   "paired_payload_identity")
        pair=[(c,"baseline",a),(c,"grammar",b)]
        schedule.extend(pair if i%2==0 else pair[::-1])
    return schedule


def identities(lot_path, server_path, model_path):
    checkout=checkout_identity()
    lot, digest=verify_lot(lot_path)
    schedule_for(lot["cases"]) # pure, no dispatch
    server=Path(server_path).resolve(strict=True)
    model=Path(model_path).resolve(strict=True)
    old.demand(server.is_file() and model.is_file(), "asset_kind")
    for name,expected in prep.LIBS.items():
        old.demand(old.digest_file(server.parent/name)==expected,"native_library_identity")
    release_libs={p.name:old.digest_file(p) for p in sorted(server.parent.glob("lib*.so*")) if p.is_file()}
    old.demand(len(release_libs)==38 and old.digest_json(release_libs)==LIB_MANIFEST_SHA, "release_library_manifest")
    server_hash=old.digest_file(server)
    model_hash=old.digest_file(model)
    grammar=old.digest_file(ROOT/"shion_data/grammars/def_while_indented.gbnf")
    old.demand(server_hash==SERVER_SHA and model_hash==old.MODEL_SHA
               and model.stat().st_size==4683073536 and grammar==wire.PINNED_GRAMMAR, "asset_identity")
    pins=dict(runner_sha256=old.digest_file(__file__),lot_sha256=digest,checkout_sha=checkout,
              server_sha256=server_hash,model_sha256=model_hash,grammar_sha256=grammar,
              protocol_sha256=protocol_identity())
    return pins,lot,server,model


def claim(path, run_id, approval):
    # Exclusive persistent local receipt; orchestrator must also verify no
    # run-ID ledger entries in the private destination before invocation.
    validate_approval(approval, run_id)
    receipt=Path(path).resolve(strict=True).parent/(run_id+".consumed")
    try:
        atomic_create(receipt,(old.digest_json(approval)+"\n").encode())
    except FileExistsError:
        raise ValueError("already_consumed") from None


def exchange(port,key,payload,timeout):
    # Use same loopback-only constraints as historical transport, retain
    # actual bytes so strict duplicate-key validation happens before scoring.
    cmd=["curl","--disable","--silent","--show-error","--fail","--noproxy","*",
         "--max-redirs","0","--proto","=http","--max-time",str(timeout),
         "--max-filesize","65536","-H","Authorization: Bearer "+key,
         "-H","Content-Type: application/json",
         "http://127.0.0.1:"+str(port)+wire.PATH,"--request","POST","--data-binary","@-"]
    p=subprocess.run(cmd,input=payload,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                     timeout=timeout+1,check=True)
    old.demand(0<len(p.stdout)<=65536,"response_size")
    return p.stdout


def score_response(case, raw, remaining):
    # The envelope adapter is shared with the tested wire decoder. The
    # actual source is independently labelled by the report, never by text.
    text, reason = wire.decode_reply(wire.SyntheticReply(raw))
    if reason=="length":
        return wire.classify(case,wire.SyntheticReply(raw))
    score=old.bounded_score(case,text,min(30,remaining))
    return dict(status="response",finish_reason=reason,
                response_sha256=wire.sha(text.encode()),score=score,
                measured=type(score.get("vm_faithful_dev")) is bool)


def run_loop(schedule, box, pins, endpoint, *, fake_backend):
    """Same report/dispatch loop for real and strictly synthetic transport."""
    old.demand(type(fake_backend) is bool and len(schedule)==8,"execution_mode")
    start=time.monotonic();rows=[];stop_reason="completed"
    def remaining(): return 2700-(time.monotonic()-start)
    def seal(phase,inflight=None):
        data={**pins,"manifest_sha256":pins["lot_sha256"],
              "scorer_sha256":old.digest_json({p:old.digest_file(ROOT/p) for p in COMPONENTS
                         if p in ("uvi_engine.py","shion_data/contract_runtime.py",
                                  "shion_data/contract_verifier.py","shion_data/def_while_diagnostic_runner.py",
                                  "shion_data/def_while_observability.py")}),
              "settings_sha256":old.digest_json(SETTINGS),"mode":"while_lock_diagnostic_real",
              "fake_backend":fake_backend,"generation_authorized":not fake_backend,
              "partial":phase!="final","generations_in_flight":int(inflight is not None),
              "per_case_timeout_seconds":180,"rows":list(rows),"inflight":inflight,
              "summary":wire.summarize(rows) if phase=="final" else None,
              "termination":stop_reason if phase=="final" else None}
        data["report_sha256"]=old.digest_json(data)
        box.seal(phase,data)
    seal("preflight") # ACK before startup
    if remaining() > 270:
        try:
            with endpoint() as (port,key):
                for case,arm,body in schedule:
                    # Reserve before ACK, request, scorer, after ACK, final ACK
                    # and server shutdown. No dispatch when margin insufficient.
                    if remaining() < 500:
                        stop_reason="deadline_margin"; break
                    data=unique_json(body)
                    identity=dict(id=case["id"],arm=arm,request_sha256=wire.sha(body),
                                  prompt_sha256=wire.sha(wire.canonical(data["messages"])))
                    seal("before_request",identity)
                    if remaining()<410:
                        stop_reason="deadline_margin"; break
                    try:
                        raw=exchange(port,key,body,min(180,remaining()-230))
                        row=score_response(case,raw,remaining()-200)
                        if remaining()<190:
                            row=dict(status="wall_clock_overrun",measured=False)
                    except (ValueError,TypeError,KeyError,UnicodeError,OSError,subprocess.SubprocessError):
                        row=dict(status="infra_failure",measured=False)
                    rows.append({**identity,**row})
                    seal("after_entry")
                    if row.get("measured") is not True:
                        stop_reason=row.get("status") if row.get("status")!="response" else "unmeasured_response"; break
        except RuntimeError as exc:
            # BackupFailure is a RuntimeError; never convert a failed ACK
            # to a final success or continue with another request.
            from shion_data.while_backup_mailbox import BackupFailure
            if isinstance(exc,BackupFailure): raise
            if str(exc)!="local_server_not_ready": raise
            stop_reason="local_server_not_ready"
    else: stop_reason="deadline_margin"
    seal("final")
    return {"fake_backend":fake_backend,"generation_authorized":not fake_backend,
            "summary":wire.summarize(rows),"termination":stop_reason}


def run(args):
    approval=read_approval(args.approval,args.run_id) # first action
    pins,lot,server,model=identities(args.lot,args.server,args.model)
    old.demand(all(approval[k]==pins[k] for k in PIN_KEYS),"signed_identity_mismatch")
    schedule=schedule_for(lot["cases"])
    claim(args.approval,args.run_id,approval)
    box=BackupMailbox(args.mailbox,args.run_id,ack_timeout=90)
    return run_loop(schedule,box,pins,lambda:old.local_server(server,model),fake_backend=False)


def dry(args):
    old.demand(FAKE_RUN.fullmatch(args.run_id),"synthetic_run_id")
    cases=prep.synthetic_cases()
    schedule=schedule_for(cases)
    # No real model/server/lot nor approval passed on this route.
    pins=dict(runner_sha256=old.digest_file(__file__),lot_sha256=wire.sha(wire.canonical(cases)),
              checkout_sha=old.git("rev-parse","HEAD"),server_sha256="0"*64,
              model_sha256="0"*64,grammar_sha256=wire.PINNED_GRAMMAR,
              protocol_sha256=protocol_identity())
    with tempfile.TemporaryDirectory() as tmp:
        mask=prep.NativeMaskFixture(args.source,args.lib,tmp)
        @contextlib.contextmanager
        def endpoint():
            with prep.synthetic_http(schedule,mask) as (port,state):
                yield port,prep.FIXTURE_KEY
        box=BackupMailbox(args.mailbox,args.run_id,ack_timeout=90)
        result=run_loop(schedule,box,pins,endpoint,fake_backend=True)
        result["native_mask_calls"]=mask.calls
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ("run","dry-run","preflight"): mode.add_argument("--"+name,action="store_true")
    for name in ("lot","approval","server","model","mailbox","run-id","source","lib"):
        parser.add_argument("--"+name)
    args=parser.parse_args()
    provided={k for k in ("lot","approval","server","model","mailbox","run_id","source","lib") if getattr(args,k)}
    required=({"lot","approval","server","model","mailbox","run_id"} if args.run else
              {"source","lib","mailbox","run_id"} if args.dry_run else {"lot","server","model","run_id"})
    if provided!=required: parser.error("mode-specific exact arguments required")
    if args.run: result=run(args)
    elif args.dry_run: result=dry(args)
    else:
        old.demand(REAL_RUN.fullmatch(args.run_id),"real_run_id")
        pins,lot,_,_=identities(args.lot,args.server,args.model)
        result=dict(purpose=PURPOSE,run_id=args.run_id,**pins,case_count=len(lot["cases"]),
                    max_requests=8,retries=0,settings=SETTINGS,generation_authorized=False,
                    final_signature_required=True)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
