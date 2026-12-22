"""Public synthetic tests: all authorization records in memory are fictitious.
No real approval file, private lot, server, weights, or model call.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, mock_open

import pytest

from shion_data import def_while_diagnostic_runner as r

RUN="obs-real-fixture-only"
def fixture():
    # Deliberately impossible runner/checkout/lot/server pins.
    return dict(purpose=r.APPROVAL_PURPOSE,run_id=RUN,max_requests=8,retries=0,
                runner_sha256="1"*64,lot_sha256="2"*64,checkout_sha="3"*40,
                server_sha256="4"*64,model_sha256=r.MODEL_SHA,
                runner_go=True,lot_go=True,real_generation_go=True)

def test_missing_record_before_any_other_action():
    with patch.object(r,"load_and_validate") as load,patch.object(r,"claim_once") as claim,patch.object(r,"local_server") as server:
        with pytest.raises(ValueError,match="final_approval_required"): r.run(SimpleNamespace())
        load.assert_not_called();claim.assert_not_called();server.assert_not_called()

def test_missing_file_before_other_actions(tmp_path):
    with patch.object(r,"load_and_validate") as load,patch.object(r,"local_server") as server:
        with pytest.raises(ValueError,match="final_approval_unreadable"):
            r.run(SimpleNamespace(approval=tmp_path/"absent.json",run_id=RUN))
        load.assert_not_called();server.assert_not_called()

@pytest.mark.parametrize("changes,why",[
    ({"real_generation_go":False},"final_go_missing"),
    ({"runner_go":False},"final_go_missing"),
    ({"lot_go":False},"final_go_missing"),
    ({"real_generation_go":1},"final_go_missing"),
    ({"purpose":"old"},"final_approval_purpose"),
    ({"run_id":"obs-real-other"},"final_run_id"),
    ({"max_requests":9},"final_request_limits"),
    ({"retries":1},"final_request_limits"),
    ({"retries":False},"final_request_limits"),
    ({"runner_sha256":"a"*63},"final_sha256_format"),
    ({"lot_sha256":None},"final_sha256_format"),
    ({"server_sha256":"G"*64},"final_sha256_format"),
    ({"model_sha256":"5"*64},"wrong_external_7b"),
    ({"checkout_sha":"6"*64},"final_checkout_format"),
    ({"extra":"forbidden"},"final_approval_schema"),
])
def test_reject_invalid_approval_before_lot_or_server(changes,why):
    approved={**fixture(),**changes}
    with patch.object(Path,"open",mock_open(read_data=json.dumps(approved).encode())),patch.object(r,"load_and_validate") as load,patch.object(r,"claim_once") as claim,patch.object(r,"local_server") as server:
        with pytest.raises(ValueError,match=why):
            r.run(SimpleNamespace(approval="mock-only",run_id=RUN))
        load.assert_not_called();claim.assert_not_called();server.assert_not_called()

def test_old_schema_rejected():
    old={k:v for k,v in fixture().items() if k not in ("purpose","run_id","max_requests","retries")}
    with pytest.raises(ValueError,match="final_approval_schema"): r.validate_signed_approval(old,RUN)

def test_duplicate_approval_keys_rejected():
    approved=json.dumps(fixture())[:-1]+',"real_generation_go":true}'
    with patch.object(Path,"open",mock_open(read_data=approved.encode())):
        with pytest.raises(ValueError,match="final_approval_duplicate_key"): r.read_signed_approval("mock-only",RUN)

def test_oversize_approval_rejected():
    with patch.object(Path,"open",mock_open(read_data=b" "*4097)):
        with pytest.raises(ValueError,match="final_approval_size"): r.read_signed_approval("mock-only",RUN)

def test_valid_shape_in_memory_is_not_authorization():
    assert r.validate_signed_approval(fixture(),RUN)==fixture()

def test_runner_pin_rejected_before_git():
    with patch.object(r,"digest_file",return_value="0"*64),patch.object(r,"git") as git:
        with pytest.raises(ValueError,match="runner_identity"): r.verify_signed_checkout(fixture())
        git.assert_not_called()

def test_checkout_pin_rejected_before_other_files():
    with patch.object(r,"digest_file",return_value=fixture()["runner_sha256"]),patch.object(r,"git",return_value="0"*40):
        with pytest.raises(ValueError,match="checkout_identity"): r.verify_signed_checkout(fixture())

def test_dirty_checkout_rejected():
    with patch.object(r,"digest_file",return_value=fixture()["runner_sha256"]),patch.object(r,"git",side_effect=[fixture()["checkout_sha"]," M tracked"]):
        with pytest.raises(ValueError,match="dirty_checkout"): r.verify_signed_checkout(fixture())

def fake_lot():
    cases=[]
    for i in range(4):
        cases.append(dict(id=f"dummy{i}",family="synthetic",function=f"F{i}",params=["n"],
                         instruction="Synthetic fixture.",visible=[dict(args=[2],expected=2),dict(args=[3],expected=3)],
                         probes=[dict(args=[0],expected=0),dict(args=[1],expected=1),dict(args=[4],expected=4),dict(args=[5],expected=5)]))
    return dict(schema=1,lot_id="def-while-observation-fixture",cases=cases)

def test_wrong_lot_pin_before_assets(tmp_path):
    lot=tmp_path/"lot-fixture.json";lot.write_text(json.dumps(fake_lot()))
    with patch.object(r,"verify_signed_checkout",return_value=fixture()["checkout_sha"]),patch.object(r,"digest_file") as hashfile:
        with pytest.raises(ValueError,match="lot_identity"): r.load_and_validate(lot,fixture(),None,None,RUN)
        hashfile.assert_not_called()

@pytest.mark.parametrize("change,why",[("server","server_identity"),("model","wrong_external_7b")])
def test_wrong_asset_pin(tmp_path,change,why):
    lot=tmp_path/"lot-fixture.json";lot.write_text(json.dumps(fake_lot()))
    server=tmp_path/"dummy-server";model=tmp_path/"dummy-model"
    server.write_bytes(b"synthetic-not-executable");model.write_bytes(b"synthetic-not-weights")
    a=fixture();a["lot_sha256"]=r.digest_bytes(lot.read_bytes())
    vals={server.resolve():a["server_sha256"],model.resolve():a["model_sha256"]};vals[{"server":server,"model":model}[change].resolve()]="0"*64
    with patch.object(r,"verify_signed_checkout",return_value=a["checkout_sha"]),patch.object(r,"digest_file",side_effect=lambda p:vals[p]):
        with pytest.raises(ValueError,match=why): r.load_and_validate(lot,a,server,model,RUN)

def test_once_marker_is_exclusive_even_if_approval_name_changes(tmp_path):
    # Not authorization records: arbitrary file used only to resolve directory.
    a=tmp_path/"fixture-a";b=tmp_path/"fixture-b"
    a.write_text("not an approval");b.write_text("not an approval")
    r.claim_once(a,RUN,fixture())
    with pytest.raises(ValueError,match="final_approval_already_consumed"):
        r.claim_once(b,RUN,fixture())
    assert (tmp_path/(RUN+".consumed")).read_text().strip()==r.digest_json(fixture())

@pytest.mark.parametrize("fail_phase,expected_calls",[(None,8),("preflight",0),("after_entry",1)])
def test_run_entirely_in_memory_no_server_or_backup_files(fail_phase,expected_calls,monkeypatch):
    """Simulated execution path: all external endpoints replaced in memory.
    No approval record or actual generation is created. ACK failure stops early.
    """
    import contextlib,copy
    from shion_data import while_backup_mailbox as transport
    events=[]; snapshots=[]; calls=[]
    a=fixture()
    class FakeMailbox:
        def __init__(self,*args,**kwargs): events.append("mailbox")
        def seal(self,phase,report):
            events.append(phase)
            if phase==fail_phase: raise transport.BackupFailure("synthetic acknowledgement failure")
            snapshots.append((phase,copy.deepcopy(report)))
    @contextlib.contextmanager
    def fake_endpoint(server,model):
        assert events[-1]=="preflight"
        events.append("fake_endpoint")
        yield 12345,"dummy-key"
    def fake_response(port,path,key,payload,timeout):
        assert events[-1]=="before_request"
        assert path=="/v1/chat/completions" and 0<timeout<=180
        calls.append(payload); events.append("fake_request")
        return {"model":r.MODEL_ALIAS,"choices":[{"message":{"content":"SYNTHETIC_RAW_SENTINEL"},"finish_reason":"stop"}]}
    monkeypatch.setattr(r,"read_signed_approval",lambda *args:a)
    monkeypatch.setattr(r,"load_and_validate",lambda *args:(fake_lot(),a["checkout_sha"],Path("not-a-server"),Path("not-weights")))
    monkeypatch.setattr(r,"claim_once",lambda *args:events.append("consumed"))
    monkeypatch.setattr(transport,"BackupMailbox",FakeMailbox)
    monkeypatch.setattr(r,"local_server",fake_endpoint)
    monkeypatch.setattr(r,"curl_json",fake_response)
    monkeypatch.setattr(r,"digest_file",lambda _: "9"*64)
    monkeypatch.setattr(r,"bounded_score",lambda *_:dict(vm_faithful_dev=False,first_gap="raw_format",observation={"format_code":"FORMAT_HEADER_MISSING"}))
    args=SimpleNamespace(approval="mock-only",run_id=RUN,lot="mock-only",server="mock-only",model="mock-only",mailbox="mock-only")
    if fail_phase is not None:
        with pytest.raises(transport.BackupFailure): r.run(args)
    else:
        r.run(args)
        assert len(snapshots)==18 and snapshots[-1][0]=="final"
        assert snapshots[-1][1]["summary"]["complete_pairs"]==4
        assert snapshots[-1][1]["attempted"]==snapshots[-1][1]["measured"]==8
        assert snapshots[-1][1]["settings"]["retries"]==0
        assert "SYNTHETIC_RAW_SENTINEL" not in json.dumps(snapshots)
    assert len(calls)==expected_calls and events[0]=="consumed"
    if fail_phase=="preflight": assert "fake_endpoint" not in events
