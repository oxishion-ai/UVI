import json
from pathlib import Path
import subprocess
import sys

import pytest

from shion_gpu import checkpoints as C


def _payload(directory, step, *, scaler=True):
    path=directory/f"checkpoint-{step}"
    path.mkdir(parents=True)
    for name in C._REQUIRED | ({"scaler.pt"} if scaler else set()):
        (path/name).write_bytes((name+str(step)).encode())
    (path/"trainer_state.json").write_text(json.dumps({"global_step":step,"max_steps":100}))
    return path


def test_preflight_cli(tmp_path):
    archive=tmp_path/"private"
    result=subprocess.run([sys.executable,"-m","shion_gpu.checkpoints","--probe",str(archive)],
                          check=True,text=True,capture_output=True)
    assert "aucun poids chargé" in result.stdout
    assert archive.is_dir() and not list(archive.iterdir())


def test_complete_checkpoint_fingerprints_and_resume(tmp_path):
    identity={"steps":100,"checkpoint_every":25,"require_scaler":True,"train_sha256":"a"*64}
    archive=C.probe(tmp_path/"drive")
    for step in (25,50,75,100):
        src=_payload(tmp_path/"trainer",step)
        saved=C.save(src,archive,identity)
        assert C.save(src,archive,identity)==saved
    (archive/".shion-copy-interrupted").mkdir()
    last=C.latest(archive,identity)
    assert last.name=="checkpoint-100"
    local=C.restore(last,tmp_path/"new-trainer",identity)
    assert C.verify(local,identity)==C.verify(last,identity)
    assert (local/"optimizer.pt").read_bytes()==b"optimizer.pt100"
    with pytest.raises(ValueError,match="Provenance"):
        C.latest(archive,{**identity,"train_sha256":"b"*64})
    (last/"optimizer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError,match="SHA-256"):
        C.latest(archive,identity)


def test_refuse_partial_scaler_and_wrong_step(tmp_path):
    identity={"steps":100,"checkpoint_every":25,"require_scaler":True}
    archive=C.probe(tmp_path/"drive")
    local=_payload(tmp_path/"trainer",25,scaler=False)
    with pytest.raises(ValueError,match="scaler.pt"):
        C.save(local,archive,identity)
    assert C.latest(archive,identity) is None
    local=_payload(tmp_path/"trainer",30)
    with pytest.raises(ValueError,match="jalon"):
        C.save(local,archive,identity)
    (archive/"checkpoint-25").mkdir()
    with pytest.raises(ValueError,match="Marqueur"):
        C.latest(archive,identity)


def test_symlink_cannot_substitute_checkpoint_file(tmp_path):
    archive=C.probe(tmp_path/"drive")
    identity={"steps":100,"checkpoint_every":25,"require_scaler":True}
    remote=C.save(_payload(tmp_path/"trainer",25),archive,identity)
    source=remote/"optimizer.pt"
    elsewhere=tmp_path/"elsewhere"
    elsewhere.write_bytes(source.read_bytes())
    source.unlink()
    source.symlink_to(elsewhere)
    with pytest.raises(ValueError,match="réguliers"):
        C.verify(remote,identity)


def test_fp32_checkpoint_requires_five_effective_steps(tmp_path):
    identity={"steps":100,"checkpoint_every":25,"require_scaler":False,"require_smoke":True}
    archive=C.probe(tmp_path/"drive")
    local=_payload(tmp_path/"trainer",25,scaler=False)
    with pytest.raises(ValueError,match="shion-smoke.json"):
        C.save(local,archive,identity)
    proof=[dict(step=i, loss_min=0.4, loss_max=0.6, learning_rate=0.0001,
                grad_norm=0.2, adapter_max_delta=0.01) for i in range(1,6)]
    path=local/"shion-smoke.json"
    proof[4]["adapter_max_delta"]=0
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError,match="variation|delta"):
        C.save(local,archive,identity)
    proof[4]["adapter_max_delta"]=0.01
    path.write_text(json.dumps(proof))
    saved=C.save(local,archive,identity)
    assert "scaler.pt" not in C.verify(saved,identity)
    assert "shion-smoke.json" in C.verify(saved,identity)


def test_early_checkpoint_preserves_periodic_schedule_and_requires_proof(tmp_path):
    identity = {"steps": 100, "checkpoint_every": 25, "first_checkpoint": 5,
                "require_scaler": False, "require_smoke": True}
    assert [i for i in range(102) if C.is_checkpoint_step(i, identity)] == [5, 25, 50, 75, 100]
    archive = C.probe(tmp_path / "private")
    local = _payload(tmp_path / "trainer", 5, scaler=False)
    with pytest.raises(ValueError, match="shion-smoke.json"):
        C.save(local, archive, identity)
    (local / "shion-smoke.json").write_text(json.dumps([
        dict(step=i, loss_min=0.4, loss_max=0.6, learning_rate=0.0001,
             grad_norm=0.2, adapter_max_delta=0.01) for i in range(1, 6)
    ]))
    saved = C.save(local, archive, identity)
    restored = C.restore(C.latest(archive, identity), tmp_path / "fresh", identity)
    assert restored.name == "checkpoint-5"
    assert C.verify(restored, identity) == C.verify(saved, identity)
    with pytest.raises(ValueError, match="Provenance"):
        C.verify(restored, {**identity, "first_checkpoint": 6})
    (saved / "scheduler.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="SHA-256"):
        C.latest(archive, identity)
