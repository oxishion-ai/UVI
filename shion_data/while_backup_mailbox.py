"""Fail-closed bridge to the trusted off-host WHILE report supervisor.

The supervisor must independently retrieve the saved Library revision and
compare its bytes before acknowledging it. This module has no Library
credentials and treats its 0700 directory as a local trusted IPC boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

_RUN_ID = re.compile(r"[a-z0-9][a-z0-9-]{7,63}")
_LIBRARY_ID = re.compile(r"libfile[_-][a-zA-Z0-9_~-]{1,250}")
_MAX_ACK_BYTES = 4096


class BackupFailure(RuntimeError):
    """No off-host acknowledgement; no next request may be dispatched."""


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_create(path, data):
    """Publish a complete file exclusively, without replacing an old one."""
    fd, temp = tempfile.mkstemp(prefix=".staging-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        _sync_directory(path.parent)
    finally:
        os.unlink(temp)


class BackupMailbox:
    def __init__(self, root, run_id, *, ack_timeout=90,
                 monotonic=time.monotonic, sleep=time.sleep):
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise BackupFailure("identifiant de sauvegarde invalide")
        if type(ack_timeout) is not int or not 1 <= ack_timeout <= 300:
            raise BackupFailure("délai de sauvegarde invalide")
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise BackupFailure("dossier de sauvegarde invalide")
        self.directory = root / run_id
        self.directory.mkdir(mode=0o700, exist_ok=False)
        _sync_directory(root)
        self.run_id = run_id
        self.ack_timeout = ack_timeout
        self.monotonic = monotonic
        self.sleep = sleep
        self.sequence = 0

    def seal(self, phase, report):
        """Block this process until the exact snapshot is read back off-host."""
        sequence = self.sequence
        basename = f"WHILE-{self.run_id}-{sequence:03d}"
        payload = (json.dumps({
            "schema": 1, "run_id": self.run_id, "sequence": sequence,
            "phase": phase, "report": report,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                   + "\n").encode("utf-8")
        expected = hashlib.sha256(payload).hexdigest()
        try:
            atomic_create(self.directory / (basename + ".json"), payload)
            ack = self.directory / (basename + ".ack")
            until = self.monotonic() + self.ack_timeout
            while self.monotonic() < until:
                try:
                    with ack.open("rb") as stream:
                        raw = stream.read(_MAX_ACK_BYTES + 1)
                except FileNotFoundError:
                    self.sleep(0.1)
                    continue
                value = json.loads(raw) if len(raw) <= _MAX_ACK_BYTES else {}
                if (not isinstance(value, dict)
                        or set(value) != {"sha256", "library_file_id"}
                        or value["sha256"] != expected
                        or not isinstance(value["library_file_id"], str)
                        or not _LIBRARY_ID.fullmatch(value["library_file_id"])):
                    raise BackupFailure("accusé de sauvegarde invalide")
                self.sequence += 1
                return
        except (OSError, ValueError) as exc:
            raise BackupFailure("écriture/lecture de sauvegarde impossible") from exc
        raise BackupFailure("sauvegarde hors hôte non confirmée")
