import copy
import json
import pytest
from shion_data import def_while_grammar_integration_preflight as prep
from shion_data import def_while_grammar_wire_prep as wire
from shion_data.while_backup_mailbox import BackupFailure


def fake_mask(monkeypatch, fails=False):
    # The real native compile/execute is independently rehearsed through HTTP
    # and Library; unit tests substitute only the native method.
    m=object.__new__(prep.NativeMaskFixture);m.calls=0
    def verify(grammar):
        assert wire.sha(grammar.encode())==wire.PINNED_GRAMMAR
        if fails: raise ValueError("synthetic native failure")
        m.calls+=1
    monkeypatch.setattr(m,"verify",verify)
    return m


class Mailbox:
    def __init__(self,fail=None):
        self.events=[];self.fail=fail
    def seal(self,phase,r):
        self.events.append((phase,copy.deepcopy(r)))
        if phase==self.fail: raise BackupFailure("synthetic ACK failed")


def test_full_fixture_http_chain_and_snapshots(monkeypatch):
    box=Mailbox();m=fake_mask(monkeypatch)
    result=prep.rehearsal(box,m)
    assert result["generation_authorized"] is False
    assert result["received"]==8 and result["native_mask_calls"]==4
    assert m.calls==4
    assert [p for p,_ in box.events]==["preflight"]+["before_request","after_entry"]*8+["final"]
    assert all(r["fake_backend"] is True and not r["generation_authorized"] for _,r in box.events)
    assert result["summary"]["complete_pairs"]==4
    assert result["summary"]["gains"]==1 and result["summary"]["losses"]==0
    assert "MaskFixture" not in json.dumps(box.events)
    for i,(_,r) in enumerate(box.events):
        assert r["per_case_timeout_seconds"]==180
        assert r["native_mask_calls"]<=4


@pytest.mark.parametrize("phase,expected", [("preflight",0),("before_request",0),("after_entry",0)])
def test_bad_ack_stops_before_next_request(monkeypatch,phase,expected):
    m=fake_mask(monkeypatch);box=Mailbox(phase)
    with pytest.raises(BackupFailure):prep.rehearsal(box,m)
    assert m.calls==expected
    assert box.events[-1][0]==phase
    assert not any(p=="final" for p,_ in box.events)


def test_native_mask_failure_stops_and_never_credits(monkeypatch):
    m=fake_mask(monkeypatch,True);box=Mailbox()
    result=prep.rehearsal(box,m)
    assert result["received"]==2
    assert result["native_mask_calls"]==0 and result["summary"]["not_sent"]==6
    assert result["summary"]["complete_pairs"]==0
    assert box.events[-1][1]["rows"][-1]["status"]=="infra_failure"


def test_reject_real_cli_before_assets(monkeypatch):
    monkeypatch.setattr("sys.argv",["preflight","--run","--approval","not-real"])
    with pytest.raises(SystemExit):prep.main()


def test_pair_identity_private_preflight(tmp_path):
    import json
    cases=prep.synthetic_cases()
    # synthetic only, with grammar namespace and distinct probes
    data=json.dumps(dict(schema=1,lot_id="def-while-observation-grammar-fixture",cases=cases)).encode()
    p=tmp_path/"lot.json";p.write_bytes(data)
    assert prep.private_lot_preflight(p,wire.sha(data))["generation_authorized"] is False
    with pytest.raises(ValueError,match="lot_identity"):prep.private_lot_preflight(p,"0"*64)
    old=data.replace(b"grammar-fixture",b"retired-fixture");p.write_bytes(old)
    with pytest.raises(ValueError,match="grammar_lot_namespace"):prep.private_lot_preflight(p,wire.sha(old))
