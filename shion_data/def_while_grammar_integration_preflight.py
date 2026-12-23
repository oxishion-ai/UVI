"""Hard-locked preparation candidate: synthetic HTTP -> real native piece mask.

Only fixed public synthetic fixtures travel over loopback. No real model,
server executable, model path, approval file or runtime activation accepted.
"""
import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Thread
import time

from shion_data import def_while_diagnostic_runner as old
from shion_data import def_while_grammar_wire_prep as wire
from shion_data.while_backup_mailbox import BackupMailbox

PREPARATION_ONLY = True
ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "3f463db4e79139350ce5ab235de63bcc4bb5efdd"
LIBS = {"libllama.so.1.2.0": "47512d6215329b1123a056326d4c70c4a6a1c1f1aba7237fda2eea0d5ac68ab5",
        "libggml-base.so.1.3.0": "d051ce86bf94bfdf922292bf30de04009ed58831f9efb9413dcdcfb57f0c4d2c"}
FAKE_RUN = re.compile(r"grammar-synthetic-[a-z0-9][a-z0-9-]{0,40}\Z")
FIXTURE_KEY = "synthetic-only"


def private_lot_preflight(path, expected_sha):
    """Read only the new lot under a separately supplied exact identity.
    Nothing from this lot reaches an HTTP request, snapshot, public report,
    model or native fixture. No earlier namespace accepted.
    """
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha or ""):
        raise ValueError("lot_sha_format")
    with Path(path).open("rb") as f:
        data = f.read(32768)
    if len(data) >= 32768 or wire.sha(data) != expected_sha:
        raise ValueError("lot_identity")
    lot = old.validate_observation_lot(json.loads(data))
    if not lot["lot_id"].startswith("def-while-observation-grammar-"):
        raise ValueError("grammar_lot_namespace")
    # Verify pure pair construction without retaining prompts or sending them.
    for case in lot["cases"]:
        baseline, constrained = map(json.loads, wire.build_pair(case))
        grammar = constrained.pop("grammar")
        if baseline != constrained or wire.sha(grammar.encode()) != wire.PINNED_GRAMMAR:
            raise ValueError("private_pair_mismatch")
    return {"case_count": len(lot["cases"]), "visible": 8,
            "probes": sum(len(c["probes"]) for c in lot["cases"]),
            "lot_sha256": expected_sha, "generation_authorized": False}


def synthetic_cases():
    return [dict(id=f"wire_fixture_{i}", family="wire_rehearsal",
                 function=f"MaskFixture{i}", params=["n"],
                 instruction="Témoin public factice, ajoute treize à chaque tour.",
                 visible=[dict(args=[1], expected=13), dict(args=[3], expected=39)],
                 probes=[dict(args=[0], expected=0), dict(args=[2], expected=26),
                         dict(args=[4], expected=52)]) for i in range(4)]


def synthetic_text(case):
    name = case["function"]
    return (f"@UVI\nDEF {name}(n) ->\n    a = 0\n    %% n > 0 ->\n"
            f"        a = a + 13\n        n = n - 1\n    _retour = a\n"
            f"CALL {name}(1) -> x\n! x\nCALL {name}(3) -> y\n! y\n")


def file_sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class NativeMaskFixture:
    """Compiles exactly the checked-in native witness against pinned libraries."""
    def __init__(self, source, lib, directory):
        source, lib = Path(source).resolve(strict=True), Path(lib).resolve(strict=True)
        if (subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() != UPSTREAM
                or subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True).strip()):
            raise ValueError("native_source_identity")
        for name, digest in LIBS.items():
            if file_sha(lib / name) != digest:
                raise ValueError("native_library_identity")
        self.directory = Path(directory)
        self.binary = self.directory/"token-mask"
        subprocess.run(["c++", "-std=c++17", "-O2",
                        "-I"+str(source/"include"), "-I"+str(source/"ggml/include"),
                        "-I"+str(source/"src"), str(ROOT/"tests/native/def_while_token_mask.cpp"),
                        "-L"+str(lib), "-Wl,-rpath,"+str(lib), "-lllama", "-lggml-base",
                        "-o", str(self.binary)], check=True, timeout=30)
        self.calls = 0

    def verify(self, grammar):
        """Pass the exact bytes received by HTTP into the native witness."""
        if type(grammar) is not str or wire.sha(grammar.encode()) != wire.PINNED_GRAMMAR:
            raise ValueError("native_received_grammar_identity")
        path = self.directory/f"received-{self.calls}.gbnf"
        with path.open("xb") as f:
            f.write(grammar.encode("utf-8"))
        p = subprocess.run([str(self.binary), str(path)], text=True,
                           capture_output=True, timeout=15, check=True)
        if p.stdout.strip() != "224/224 native token-piece checks passed; no model, no real vocab.":
            raise ValueError("native_verdict")
        self.calls += 1


@contextmanager
def synthetic_http(schedule, mask):
    """Only an OS-assigned loopback fixture; no configurable remote endpoint."""
    if type(mask) is not NativeMaskFixture or mask.calls:
        raise TypeError("fresh_native_fixture_required")
    state = {"received": 0, "native_verified": 0}
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                i = state["received"]
                if self.path != wire.PATH or i >= 8 or self.headers.get("Authorization") != "Bearer "+FIXTURE_KEY:
                    raise ValueError("unexpected_http_request")
                n = int(self.headers["Content-Length"])
                if not 0 < n <= 65536:
                    raise ValueError("request_size")
                data = json.loads(self.rfile.read(n))
                case, arm, body = schedule[i]
                if wire.canonical(data) != body:
                    raise ValueError("http_pair_identity")
                state["received"] += 1
                if arm == "grammar":
                    mask.verify(data["grammar"])
                    state["native_verified"] += 1
                elif "grammar" in data:
                    raise ValueError("baseline_leaked_grammar")
                text = synthetic_text(case)
                # Synthetic baseline failures demonstrate the measured vs
                # nonmeasured distinction, not a result of a language model.
                if case["id"] == "wire_fixture_0" and arm == "baseline":
                    text = text.removeprefix("@UVI\n")
                payload = wire.SyntheticReply.from_text(text).body
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(payload)))
                self.end_headers();self.wfile.write(payload)
            except (KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError):
                self.send_error(400)
        def log_message(self, *_): pass
    with HTTPServer(("127.0.0.1",0),Endpoint) as server:
        t=Thread(target=server.serve_forever,daemon=True);t.start()
        try:
            yield server.server_port, state
        finally:
            server.shutdown();t.join(timeout=5)


def rehearsal(box, mask):
    """8 synthetic requests max; exact historical mailbox and scorer unchanged."""
    if not PREPARATION_ONLY:
        raise ValueError("unexpected_mode")
    schedule = wire.paired_schedule(synthetic_cases())
    pins = {
        "manifest_sha256": wire.sha(wire.canonical(synthetic_cases())),
        "protocol_sha256": old.digest_json({p:file_sha(ROOT/p) for p in
           ("shion_data/def_while_grammar_integration_preflight.py",
            "shion_data/def_while_grammar_wire_prep.py",
            "shion_data/while_backup_mailbox.py","shion_data/library-supervisor.js",
            "tests/native/def_while_token_mask.cpp")}),
        "scorer_sha256": old.digest_json({p:file_sha(ROOT/p) for p in
           ("uvi_engine.py","shion_data/contract_runtime.py","shion_data/contract_verifier.py",
            "shion_data/def_while_diagnostic_runner.py","shion_data/def_while_observability.py")}),
        "settings_sha256": old.digest_json(old.SETTINGS),
    }
    rows=[]; state={"received":0,"native_verified":0}; start=time.monotonic()
    def report(phase, inflight=None):
        data = {**pins, "mode":"while_lock_diagnostic_real", # supervisor's envelope discriminator
                "fake_backend":True, "generation_authorized":False,
                "partial":phase!="final","generations_in_flight":int(inflight is not None),
                "per_case_timeout_seconds":180, "grammar_sha256":wire.PINNED_GRAMMAR,
                "rows":list(rows),"inflight":inflight, "received":state["received"],
                "native_mask_calls":state["native_verified"],
                "summary":wire.summarize(rows) if phase=="final" else None}
        data["report_sha256"]=old.digest_json(data)
        box.seal(phase,data)
    report("preflight")  # no fixture endpoint until verified ACK
    with synthetic_http(schedule,mask) as (port,state):
        for case,arm,body in schedule:
            if time.monotonic()-start >= 2700: break
            payload=json.loads(body)
            identity=dict(id=case["id"],arm=arm,request_sha256=wire.sha(body),
                          prompt_sha256=wire.sha(wire.canonical(payload["messages"])))
            report("before_request",identity)
            remaining=2700-(time.monotonic()-start)
            if remaining <= 0: break
            try:
                response=old.curl_json(port,wire.PATH,FIXTURE_KEY,payload,min(180,remaining))
                row=wire.classify(case,wire.SyntheticReply(wire.canonical(response)))
                if time.monotonic()-start >= 2700:
                    row={"status":"wall_clock_overrun","measured":False}
            except (ValueError,TypeError,OSError,subprocess.SubprocessError):
                row={"status":"infra_failure","measured":False}
            rows.append({**identity,**row})
            report("after_entry")  # fail closed before next request
            if row.get("measured") is not True: break
    report("final")
    return {"fake_backend":True,"generation_authorized":False,
            "received":state["received"],"native_mask_calls":state["native_verified"],
            "summary":wire.summarize(rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source");parser.add_argument("--lib")
    parser.add_argument("--mailbox");parser.add_argument("--run-id")
    parser.add_argument("--check-lot");parser.add_argument("--lot-sha256")
    args=parser.parse_args()
    if args.check_lot:
        if args.dry_run or any((args.source,args.lib,args.mailbox,args.run_id)):
            parser.error("lot validation and synthetic HTTP are separate")
        print(json.dumps(private_lot_preflight(args.check_lot,args.lot_sha256)))
        return
    if not args.dry_run or not all((args.source,args.lib,args.mailbox,args.run_id)) or not FAKE_RUN.fullmatch(args.run_id) or args.lot_sha256:
        parser.error("preparation only; explicit synthetic run required")
    with tempfile.TemporaryDirectory() as tmp:
        mask=NativeMaskFixture(args.source,args.lib,tmp)
        box=BackupMailbox(args.mailbox,args.run_id,ack_timeout=90)
        print(json.dumps(rehearsal(box,mask)))


if __name__=="__main__":
    main()
