import contextlib
import hashlib
import json

import pytest

from shion_data.while_backup_mailbox import BackupFailure, BackupMailbox, atomic_create
from shion_data.while_lock_diagnostic_dry_run import load_while_panel
from shion_data.while_lock_diagnostic_real import expected_while_provenance, main


def seal_ack(path, payload):
    atomic_create(path.with_suffix(".ack"), json.dumps({
        "sha256": hashlib.sha256(payload).hexdigest(),
        "library_file_id": "libfile-synthetic",
    }).encode())


def test_initialization_exclusive_and_ack_hash_checked(tmp_path):
    ticks = [0]
    def wrong_digest(_):
        path = next((tmp_path / "test-run").glob("*.json"))
        seal_ack(path, b"different")
        ticks[0] += 1
    box = BackupMailbox(tmp_path, "test-run", monotonic=lambda: ticks[0],
                        sleep=wrong_digest)
    with pytest.raises(FileExistsError):
        BackupMailbox(tmp_path, "test-run")
    with pytest.raises(BackupFailure, match="accusé"):
        box.seal("preflight", {})
    assert box.sequence == 0


def test_rejects_live_cli_without_mailbox_before_loading_any_model(tmp_path):
    with pytest.raises(SystemExit, match="superviseur de sauvegarde"):
        main(["--run-qwen-while", "--confirm-real-generation",
              "--gguf", "nonexistent", "--llama-server", "nonexistent",
              "--out", str(tmp_path / "report.json")])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fail_at", [None, 0, 2, 3])
def test_cli_ack_each_boundary_before_next_inference(
        tmp_path, monkeypatch, fail_at):
    from shion_data import while_lock_diagnostic_real
    records, anchor = load_while_panel()
    seen = []
    calls = []
    wall = [0]

    def supervisor_tick(_):
        wall[0] += 1
        path = sorted((tmp_path / "test-run").glob("*.json"))[-1]
        if len(seen) == fail_at:
            return  # remote write failed: do not acknowledge
        payload = path.read_bytes()
        value = json.loads(payload)
        assert value["sequence"] == len(seen)
        assert b"private-raw-marker" not in payload
        seen.append(value["phase"])
        seal_ack(path, payload)

    def fake_mailbox(root, run_id, *, ack_timeout):
        return BackupMailbox(root, run_id, ack_timeout=ack_timeout,
                             monotonic=lambda: wall[0], sleep=supervisor_tick)
    monkeypatch.setattr(while_lock_diagnostic_real, "BackupMailbox", fake_mailbox)

    def backend(request, settings):
        assert seen[-1] == "before_request"
        assert seen.count("after_entry") == len(calls)
        calls.append(request["id"])
        return {"text": "private-raw-marker", "stop_reason": "stop", "tokens": 7}

    backend.provenance = expected_while_provenance(fake_backend=True)

    @contextlib.contextmanager
    def factory(*args, **kwargs):
        assert seen == ["preflight"]
        yield backend

    args = ["--run-qwen-while", "--confirm-real-generation",
            "--gguf", "fake", "--llama-server", "fake",
            "--out", str(tmp_path / "report.json"),
            "--backup-mailbox", str(tmp_path), "--backup-run-id", "test-run",
            "--backup-ack-timeout", "3"]
    kwargs = dict(backend_factory=factory, panel_loader=lambda: (records, anchor))
    if fail_at is not None:
        with pytest.raises(SystemExit, match="stockage non confirmé"):
            main(args, **kwargs)
        assert len(calls) == int(fail_at > 0)
        assert len(seen) == fail_at
        staged = tmp_path / "test-run" / f"WHILE-test-run-{fail_at:03d}.json"
        assert staged.is_file() and not staged.with_suffix(".ack").exists()
        if fail_at > 0:
            report = json.loads((tmp_path / "report.json").read_bytes())
            assert report["generations_measured"] == 1
    else:
        assert main(args, **kwargs) == 0
        assert len(calls) == 24
        assert seen == ["preflight"] + ["before_request", "after_entry"] * 24 + ["final"]
        final = json.loads((tmp_path / "test-run" / "WHILE-test-run-049.json").read_bytes())
        assert final["report"]["generations_measured"] == 24


def test_published_report_guard_checks_bytes_and_digest(tmp_path):
    from shion_data.while_lock_diagnostic_real import (
        _canonical_sha256, _confirm_published_report)
    out = tmp_path / "report.json"
    original = {"partial": True, "generations_measured": 1}
    original["report_sha256"] = _canonical_sha256(original)
    out.write_text(json.dumps(original))
    assert _confirm_published_report(original, out) == original
    altered = dict(original, generations_measured=2)
    out.write_text(json.dumps(altered))
    with pytest.raises(BackupFailure, match="divergente"):
        _confirm_published_report(altered, out)
