"""Synthetic IPC witnesses; no diagnostic panel, model, or external service."""
import hashlib
import json

import pytest

from shion_data.while_backup_mailbox import BackupFailure, BackupMailbox, atomic_create


def _clock():
    ticks = [0.0]
    return ticks, lambda: ticks[0]


def _snapshot(box):
    return box.directory / f"WHILE-{box.run_id}-{box.sequence:03}.json"


def _ack(path, **overrides):
    data = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "library_file_id": "libfile-synthetic"}
    data.update(overrides)
    atomic_create(path.with_suffix(".ack"), json.dumps(data).encode())


def test_four_phases_confirm_exact_bytes_in_order(tmp_path):
    ticks, now = _clock()
    seen = []
    def tick(delay):
        ticks[0] += delay
        path = _snapshot(box)
        envelope = json.loads(path.read_bytes())
        assert envelope["schema"] == 1
        assert envelope["sequence"] == len(seen)
        assert envelope["run_id"] == box.run_id
        seen.append(envelope["phase"])
        _ack(path)
    box = BackupMailbox(tmp_path, "wire-test", monotonic=now, sleep=tick)
    assert box.ack_timeout == 90
    for phase in ("preflight", "before_request", "after_entry", "final"):
        box.seal(phase, {"synthetic": True})
    assert box.sequence == 4
    assert seen == ["preflight", "before_request", "after_entry", "final"]
    assert len(list(box.directory.glob("*.ack"))) == 4


@pytest.mark.parametrize("overrides", [
    {"sha256": "0"*64},
    {"library_file_id": "not-a-library-id"},
    {"extra": True},
])
def test_bad_ack_does_not_advance(tmp_path, overrides):
    ticks, now = _clock()
    def tick(delay):
        ticks[0] += delay
        _ack(_snapshot(box), **overrides)
    box = BackupMailbox(tmp_path, "wire-test", monotonic=now, sleep=tick)
    with pytest.raises(BackupFailure):
        box.seal("preflight", {})
    assert box.sequence == 0


def test_missing_ack_at_90_seconds_leaves_staged_snapshot_without_next_step(tmp_path):
    ticks, now = _clock()
    box = BackupMailbox(tmp_path, "wire-test", monotonic=now,
                        sleep=lambda _: ticks.__setitem__(0, ticks[0]+30))
    with pytest.raises(BackupFailure, match="non confirmée"):
        box.seal("preflight", {})
    assert ticks[0] == 90
    assert box.sequence == 0
    assert _snapshot(box).is_file()
    assert not _snapshot(box).with_suffix(".ack").exists()
    assert len(list(box.directory.glob("*.json"))) == 1


def test_run_id_exclusive_and_atomic_create_does_not_overwrite(tmp_path):
    box = BackupMailbox(tmp_path, "wire-test")
    with pytest.raises(FileExistsError):
        BackupMailbox(tmp_path, "wire-test")
    path = _snapshot(box)
    atomic_create(path, b"first")
    with pytest.raises(FileExistsError):
        atomic_create(path, b"second")
    assert path.read_bytes() == b"first"


@pytest.mark.parametrize("run_id", ["../outside", "short", "UPPER-CASE"])
def test_invalid_run_id_rejected(tmp_path, run_id):
    with pytest.raises(BackupFailure):
        BackupMailbox(tmp_path, run_id)
    assert not list(tmp_path.iterdir())
