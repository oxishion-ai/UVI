/*
 * Hosted tool template, not a standalone Node client.
 * Invoke in the trusted orchestration session with an independently
 * verified owned, unshared Library folder. Never run on a public repo.
 */
const SNAPSHOT_WAIT_SECONDS = 300;
const MAX_SNAPSHOTS = 50;
const superviseWhile = async ({
  runId, workspaceRoot, folderId, base, expectedFakeBackend,
  generationTimeoutSeconds = 180, snapshotWaitSeconds = SNAPSHOT_WAIT_SECONDS,
}, host = tools) => {
  const root = workspaceRoot;
  if (!/^\/workspace\/(scratch\/[a-z0-9]+|shared)(\/[a-zA-Z0-9_-]+)*$/.test(root)
      || !/^libdir_[a-zA-Z0-9_~-]+$/.test(folderId)
      || !/^[a-z0-9][a-z0-9-]{7,63}$/.test(runId)
      || !/^[a-z0-9-]+$/.test(base)
      || typeof expectedFakeBackend !== "boolean"
      || !Number.isInteger(generationTimeoutSeconds)
      || generationTimeoutSeconds < 180
      || !Number.isInteger(snapshotWaitSeconds)
      || snapshotWaitSeconds > 900
      || snapshotWaitSeconds <= generationTimeoutSeconds) {
    throw Error("Invalid private destination, run identity or snapshot wait");
  }
  const readback = root + "/" + base + "/readback-" + runId;
  const dir = root + "/" + base + "/mailbox/" + runId;
  const mkdir = await host.exec_command({cmd:"mkdir -m 700 " + readback});
  if (mkdir.exit_code !== 0) throw Error("Readback directory unavailable");
  const unwrap = r => r.structuredContent?.structuredContent ?? r.structuredContent ?? r.content;
  const pins = ["manifest_sha256", "protocol_sha256", "scorer_sha256", "settings_sha256"];
  let verifiedIdentity;
  for (let n = 0; n < MAX_SNAPSHOTS; n++) {
    const file = "WHILE-" + runId + "-" + String(n).padStart(3, "0") + ".json";
    const p = dir + "/" + file;
    const q = readback + "/" + file;
    let wait = await host.exec_command({
      cmd: "for ((i=0;i<" + snapshotWaitSeconds*4 + ";i++)); do "
         + "if test -f " + p + "; then sha256sum " + p
         + "; exit 0; fi; sleep .25; done; exit 1",
      yield_time_ms:1000,
    });
    let logs = wait.output ?? "";
    while (wait.session_id) {
      wait = await host.write_stdin({session_id:wait.session_id, chars:"", yield_time_ms:1000});
      logs += wait.output ?? "";
    }
    const hash = logs.match(/^[a-f0-9]{64}(?=\s)/m)?.[0];
    if (wait.exit_code !== 0 || !hash) throw Error("No staged snapshot " + n);
    const v = await host.exec_command({
      cmd: "python - " + [p, runId, n, expectedFakeBackend ? 1 : 0].join(" ")
        + " <<'PY'\n"
        + "import json,pathlib,sys\n"
        + "x=json.loads(pathlib.Path(sys.argv[1]).read_bytes()); n=int(sys.argv[3])\n"
        + "assert x['run_id']==sys.argv[2] and type(x['sequence']) is int and x['sequence']==n and x['schema']==1\n"
        + "phase=x['phase']; r=x['report']; assert r['fake_backend'] is (sys.argv[4]=='1')\n"
        + "if n==0: assert phase=='preflight' and type(r['per_case_timeout_seconds']) is int\n"
        + "else:\n"
        + " assert phase in ('before_request','after_entry','final') and r['mode']=='while_lock_diagnostic_real'\n"
        + " assert r['partial'] is (phase!='final') and r['generations_in_flight']==int(phase=='before_request')\n"
        + "print(json.dumps(dict(phase=phase, timeout=r.get('per_case_timeout_seconds'), "
        + "pins=[r[k] for k in ('manifest_sha256','protocol_sha256','scorer_sha256','settings_sha256')])))\nPY",
    });
    if (v.exit_code !== 0) throw Error("Invalid snapshot envelope " + n);
    const meta = JSON.parse(v.output);
    if (!Array.isArray(meta.pins) || meta.pins.length !== pins.length
        || !meta.pins.every(x => typeof x === "string" && /^[a-f0-9]{64}$/.test(x))) {
      throw Error("Invalid snapshot identities " + n);
    }
    if (n === 0) {
      if (meta.phase !== "preflight" || meta.timeout !== generationTimeoutSeconds) {
        throw Error("Snapshot wait does not match pinned generation timeout");
      }
      verifiedIdentity = JSON.stringify(meta.pins);
    } else if (JSON.stringify(meta.pins) !== verifiedIdentity) {
      throw Error("Snapshot provenance changed " + n);
    }
    const receipt = await host.mcp__codex_apps__library_create_library_file({file:p,directory_id:folderId});
    const uploaded = unwrap(receipt);
    if (receipt.isError || uploaded.status !== "succeeded" || uploaded.file_name !== file
        || !/^libfile[_-][a-zA-Z0-9_~-]{1,250}$/.test(uploaded.library_file_id)
        || !/^file_[a-zA-Z0-9]+$/.test(uploaded.file_id)) {
      throw Error("Unconfirmed upload " + n);
    }
    const result = await host.mcp__codex_apps__library_prepare_materialize({
      items:[{file_id:uploaded.file_id,file_name:file,library_file_id:uploaded.library_file_id}],
      destination:{directory:readback},
    });
    const back = unwrap(result);
    const t = back.transfers?.[0];
    if (result.isError || back.warnings?.length || back.unavailable_items?.length
        || back.transfers?.length !== 1 || t.workspace_path !== q
        || t.file_id !== uploaded.file_id || t.library_file_id !== uploaded.library_file_id) {
      throw Error("Unconfirmed pinned readback " + n);
    }
    const check = await host.exec_command({
      cmd:"cmp " + p + " " + q + " && python - "
        + [p,q,hash,uploaded.library_file_id].join(" ")
        + " <<'PY'\n"
        + "import hashlib,json,os,pathlib,sys,tempfile\n"
        + "p,q=map(pathlib.Path,sys.argv[1:3]); digest=sys.argv[3]\n"
        + "if any(hashlib.sha256(f.read_bytes()).hexdigest()!=digest for f in (p,q)): raise SystemExit(2)\n"
        + "a=p.with_suffix('.ack'); fd,tmp=tempfile.mkstemp(prefix='.proof-',dir=a.parent)\n"
        + "try:\n"
        + " with os.fdopen(fd,'wb') as h:\n"
        + "  h.write(json.dumps(dict(sha256=digest,library_file_id=sys.argv[4])).encode()); h.flush(); os.fsync(h.fileno())\n"
        + " os.link(tmp,a); d=os.open(a.parent,os.O_RDONLY|os.O_DIRECTORY)\n"
        + " try: os.fsync(d)\n"
        + " finally: os.close(d)\n"
        + "finally: os.unlink(tmp)\nPY",
    });
    if (check.exit_code !== 0) throw Error("Readback mismatch/ack failure " + n);
    if (meta.phase === "final") return {runId, confirmed:n + 1};
  }
  throw Error("No acknowledged final snapshot");
};
if (typeof module !== "undefined") module.exports = {superviseWhile, SNAPSHOT_WAIT_SECONDS};
