import contextlib
import copy
import json
from types import SimpleNamespace
import pytest
from shion_data import def_while_grammar_launch as launch
from shion_data import def_while_grammar_integration_preflight as prep
from shion_data import def_while_grammar_wire_prep as wire
from shion_data.while_backup_mailbox import BackupFailure

RUN="grammar-real-test-000"
def approval():
    return dict(purpose=launch.PURPOSE,run_id=RUN,max_requests=8,retries=0,
                runner_go=True,lot_go=True,real_generation_go=True,
                runner_sha256="1"*64,lot_sha256="2"*64,checkout_sha="3"*40,
                server_sha256=launch.SERVER_SHA,model_sha256=launch.old.MODEL_SHA,
                grammar_sha256=wire.PINNED_GRAMMAR,protocol_sha256="4"*64)

@pytest.mark.parametrize("key,value",[
    ("purpose","def_while_observation_real_v1"),("run_id","obs-real-retired"),
    ("max_requests",True),("max_requests",9),("retries",1),
    ("runner_go",1),("lot_go",False),("real_generation_go",False),
    ("runner_sha256","1"*63),("lot_sha256","2"*65),("checkout_sha","3"*39),
    ("server_sha256","0"*64),("model_sha256","0"*64),
    ("grammar_sha256","0"*64),("protocol_sha256","4"*63)])
def test_invalid_approval(key,value):
    a=approval();a[key]=value
    with pytest.raises(ValueError): launch.validate_approval(a,RUN)

def test_closed_schema_duplicate_and_missing(tmp_path):
    a=approval();assert launch.validate_approval(a,RUN)==a
    a["extra"]=True
    with pytest.raises(ValueError):launch.validate_approval(a,RUN)
    p=tmp_path/"approval.json";p.write_text('{"run_id":"a","run_id":"b"}')
    with pytest.raises(ValueError,match="duplicate_key"):launch.read_approval(p,RUN)

def test_no_asset_access_before_approval(monkeypatch,tmp_path):
    def forbidden(*a):pytest.fail("access before approval")
    monkeypatch.setattr(launch,"identities",forbidden)
    with pytest.raises(FileNotFoundError):
        launch.run(SimpleNamespace(approval=tmp_path/"missing",run_id=RUN))

@pytest.mark.parametrize("key",launch.PIN_KEYS)
def test_all_pins_must_match(monkeypatch,tmp_path,key):
    a=approval();p=tmp_path/"approval.json";p.write_text(json.dumps(a))
    pins={k:a[k] for k in launch.PIN_KEYS};pins[key]="f"*len(a[key])
    monkeypatch.setattr(launch,"identities",lambda *a:(pins,None,None,None))
    monkeypatch.setattr(launch,"claim",lambda *a:pytest.fail("claim before identity check"))
    with pytest.raises(ValueError,match="signed_identity_mismatch"):
        launch.run(SimpleNamespace(approval=p,run_id=RUN,lot=None,server=None,model=None))

def test_consumption_is_exclusive(tmp_path):
    # Synthetic unit-test record only; no actual asset identifiers beyond
    # published static reference pins, no runnable checkout or real lot.
    p=tmp_path/"test-record.json";p.write_text(json.dumps(approval()))
    launch.claim(p,RUN,approval())
    with pytest.raises(ValueError,match="already_consumed"):launch.claim(p,RUN,approval())

def test_reject_legacy_and_fake_lot(tmp_path):
    p=tmp_path/"lot.json"
    for label in ("def-while-observation-retired","def-while-observation-grammar-fixture"):
        p.write_text(json.dumps(dict(schema=1,lot_id=label,cases=prep.synthetic_cases())))
        with pytest.raises(ValueError,match="grammar_lot_namespace"):launch.verify_lot(p)

class Box:
    def __init__(self,fail=None):
        self.events=[];self.fail=fail
    def seal(self,phase,r):
        self.events.append((phase,copy.deepcopy(r)))
        if self.fail==phase:raise BackupFailure("simulated failure")

def fake_chain(monkeypatch, mode="normal"):
    cases=prep.synthetic_cases();schedule=launch.schedule_for(cases);calls=[]
    @contextlib.contextmanager
    def endpoint():yield 1,"fake"
    def exchange(port,key,payload,timeout):
        case,arm,body=schedule[len(calls)];assert body==payload
        calls.append(arm)
        if mode=="infra":return b'{"a":1,"a":2}'
        return wire.SyntheticReply.from_text(prep.synthetic_text(case),
                              reason="length" if mode=="length" else "stop").body
    monkeypatch.setattr(launch,"exchange",exchange)
    return schedule,endpoint,calls

def test_full_loop_pairing(monkeypatch):
    schedule,endpoint,calls=fake_chain(monkeypatch)
    box=Box();a=approval()
    result=launch.run_loop(schedule,box,{k:a[k] for k in launch.PIN_KEYS},endpoint,fake_backend=True)
    assert calls==list("baseline grammar grammar baseline baseline grammar grammar baseline".split())
    assert result["summary"]["complete_pairs"]==4 and result["summary"]["gains"]==0
    assert [p for p,_ in box.events]==["preflight"]+["before_request","after_entry"]*8+["final"]
    assert all(r["fake_backend"] is True and r["generation_authorized"] is False for _,r in box.events)
    assert "MaskFixture" not in json.dumps(box.events)

@pytest.mark.parametrize("phase,attempted",[("preflight",0),("before_request",0),("after_entry",1)])
def test_ack_failure_stops(monkeypatch,phase,attempted):
    schedule,endpoint,calls=fake_chain(monkeypatch);box=Box(phase)
    with pytest.raises(BackupFailure):
        launch.run_loop(schedule,box,approval(),endpoint,fake_backend=True)
    assert len(calls)==attempted and box.events[-1][0]==phase

def test_infra_failure_stops(monkeypatch):
    schedule,endpoint,calls=fake_chain(monkeypatch,"infra")
    result=launch.run_loop(schedule,Box(),approval(),endpoint,fake_backend=True)
    assert len(calls)==1 and result["summary"]["not_sent"]==7 and result["summary"]["complete_pairs"]==0

def test_length_never_vm_credit(monkeypatch):
    schedule,endpoint,calls=fake_chain(monkeypatch,"length")
    monkeypatch.setattr(launch.old,"bounded_score",lambda *_:pytest.fail("VM called on length"))
    result=launch.run_loop(schedule,Box(),approval(),endpoint,fake_backend=True)
    assert len(calls)==8
    for arm in wire.ARMS:
        assert result["summary"]["arms"][arm]["length"]==4
        assert result["summary"]["arms"][arm]["vm_faithful"]==0

def test_unmeasured_stops(monkeypatch):
    schedule,endpoint,calls=fake_chain(monkeypatch)
    monkeypatch.setattr(launch.old,"bounded_score",lambda *_:dict(vm_faithful_dev=None))
    result=launch.run_loop(schedule,Box(),approval(),endpoint,fake_backend=True)
    assert len(calls)==1 and result["termination"]=="unmeasured_response"

def test_preflight_no_model_or_start(monkeypatch):
    monkeypatch.setattr(launch,"identities",lambda *_:({k:approval()[k] for k in launch.PIN_KEYS},{"cases":[1,2,3,4]},None,None))
    monkeypatch.setattr(launch.old,"local_server",lambda *_:pytest.fail("server started"))
    monkeypatch.setattr("sys.argv",["launch","--preflight","--lot","lot","--server","server",
                                   "--model","model","--run-id",RUN])
    # Returned pins in mock cannot grant true generation authorization.
    launch.main()
