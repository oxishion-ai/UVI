const {test} = require("node:test");
const assert = require("node:assert/strict");
const {superviseWhile, SNAPSHOT_WAIT_SECONDS} = require("../shion_data/library-supervisor.js");

const cfg = {runId:"fake-run", workspaceRoot:"/workspace/scratch/synthetic",
  folderId:"libdir_synthetic", base:"synthetic", expectedFakeBackend:true};
const phases = ["preflight", "before_request", "after_entry", "final"];
const hash = "1".repeat(64);
function stub({lateSeconds=0, mismatch=false, changePin=false}={}) {
  let seq = 0, pending, uploads = 0;
  let elapsed = 0;
  const root = cfg.workspaceRoot + "/" + cfg.base;
  const file = () => "WHILE-fake-run-00" + seq + ".json";
  return {
    ackCount:()=>seq, uploads:()=>uploads, elapsed:()=>elapsed,
    exec_command({cmd}) {
      if (cmd.startsWith("mkdir ")) return {exit_code:0};
      if (cmd.startsWith("for ((")) {
        const loops = Number(cmd.match(/i<(\d+)/)[1]);
        assert.equal(loops/4, SNAPSHOT_WAIT_SECONDS);
        if (seq === 2) {
          pending = loops / 4 >= lateSeconds;
          return {session_id:72,output:""};
        }
        return {exit_code:0,output:hash+"  "+file()};
      }
      if (cmd.startsWith("python - ")) {
        const pins = Array(4).fill(hash);
        if (changePin && seq === 2) pins[0] = "2".repeat(64);
        return {exit_code:0,output:JSON.stringify({phase:phases[seq],timeout:180,pins})};
      }
      assert.ok(cmd.startsWith("cmp "));
      if (mismatch && seq === 2) return {exit_code:1};
      seq++;
      return {exit_code:0};
    },
    write_stdin({session_id}) {
      assert.equal(session_id,72);
      elapsed += lateSeconds;
      return pending ? {exit_code:0,output:hash+"  "+file()}
        : {exit_code:1,output:""};
    },
    mcp__codex_apps__library_create_library_file({directory_id}) {
      assert.equal(directory_id,cfg.folderId);
      uploads++;
      return {structuredContent:{status:"succeeded",file_name:file(),
        file_id:"file_synthetic",library_file_id:"libfile_synthetic"}};
    },
    mcp__codex_apps__library_prepare_materialize({items}) {
      assert.equal(items[0].file_id,"file_synthetic");
      return {structuredContent:{transfers:[{...items[0],
        workspace_path:root+"/readback-"+cfg.runId+"/"+file()}]}};
    },
  };
}

test("survives a 180-second synthetic candidate before next checkpoint", async () => {
  const host=stub({lateSeconds:180});
  assert.equal(SNAPSHOT_WAIT_SECONDS,300);
  assert.deepEqual(await superviseWhile(cfg,host),{runId:cfg.runId,confirmed:4});
  assert.equal(host.elapsed(),180);
  assert.equal(host.ackCount(),4);
});
test("rejects supervisor wait no higher than pinned transport timeout", async () => {
  await assert.rejects(superviseWhile({...cfg,snapshotWaitSeconds:180},stub()),
    /Invalid private destination, run identity or snapshot wait/);
});
test("expiration and mismatched readback emit no ACK for the pending result", async () => {
  for (const [options,reason] of [
    [{lateSeconds:301},/No staged snapshot/],
    [{mismatch:true},/Readback mismatch/],
    [{changePin:true},/Snapshot provenance changed/],
  ]) {
    const host=stub(options);
    await assert.rejects(superviseWhile(cfg,host),reason);
    assert.equal(host.ackCount(),2);
    assert.equal(host.uploads(),options.mismatch ? 3 : 2);
  }
});
