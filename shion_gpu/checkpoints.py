"""Private, resumable Trainer snapshots. Never unpickle files for verification."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import secrets
import shutil
import tempfile

from .data import digest

_NAME = re.compile(r"checkpoint-([1-9][0-9]*)\Z")
_MARKER = "SHION-COMPLETE.json"
_REQUIRED = {"adapter_config.json","adapter_model.safetensors","optimizer.pt",
             "scheduler.pt","rng_state.pth","trainer_state.json","training_args.bin"}


def probe(directory):
    """Verify unique write and byte-for-byte read; filesystem privacy is external."""
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    data = secrets.token_bytes(128)
    with tempfile.NamedTemporaryFile(prefix=".shion-probe-",dir=directory,delete=False) as file:
        path=Path(file.name)
        try:
            file.write(data)
            file.flush()
            if path.read_bytes() != data:
                raise OSError("Vérification lecture/écriture différente.")
        finally:
            path.unlink(missing_ok=True)
    return directory


def _files(path):
    children=list(path.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in children):
        raise ValueError(f"Fichiers de checkpoint non réguliers : {path.name}")
    return {p.name:{"size":p.stat().st_size,"sha256":digest(p)} for p in sorted(children)
            if p.name != _MARKER}


def is_checkpoint_step(step, identity):
    """The early save is additive; it must not shift periodic saves."""
    return 0 < step <= identity["steps"] and (
        step == identity.get("first_checkpoint") or step % identity["checkpoint_every"] == 0
    )


def log_event(event, **details):
    row = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **details}
    print(event + " " + json.dumps(row, allow_nan=False, sort_keys=True), flush=True)


class PrivateCheckpoint:
    """Trainer callback mixin, kept importable without ML dependencies."""

    def __init__(self, archive, identity, gate):
        self.archive, self.identity, self.gate = archive, identity, gate

    def on_step_end(self, args, state, control, **kwargs):
        if is_checkpoint_step(state.global_step, self.identity):
            self.gate.require(state.global_step)
            log_event("SHION_CHECKPOINT_START", step=state.global_step)
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        self.gate.require(step)
        output = Path(args.output_dir)
        local = output / f"checkpoint-{step}"
        proof = output / "shion-smoke.json"
        (local / proof.name).write_bytes(proof.read_bytes())
        saved = save(local, self.archive, self.identity)
        log_event("SHION_CHECKPOINT_OK", step=step, checkpoint=saved.name)


def _validate_payload(path, step, identity, files):
    required=_REQUIRED | ({"scaler.pt"} if identity["require_scaler"] else set())
    if identity.get("require_smoke"):
        required.add("shion-smoke.json")
    if not required <= files.keys() or any(files[name]["size"] <= 0 for name in required):
        raise ValueError("État complet Trainer absent : "+str(sorted(required-files.keys())))
    if identity.get("require_smoke"):
        from .numerics import SMOKE_STEPS
        name = "shion-smoke.json"
        if files[name]["size"] > 16384:
            raise ValueError("Preuve numérique trop volumineuse.")
        smoke = json.loads((path / name).read_text(encoding="utf-8"))
        if not isinstance(smoke, list) or len(smoke) != SMOKE_STEPS:
            raise ValueError("Preuve des cinq pas absente.")
        for index, row in enumerate(smoke, 1):
            if not isinstance(row, dict) or row.get("step") != index:
                raise ValueError("Pas du smoke test incohérent.")
            for key in ("loss_min", "loss_max", "learning_rate", "grad_norm", "adapter_max_delta"):
                value = row.get(key)
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Preuve numérique invalide : {key}.")
                if key not in ("loss_min", "loss_max") and value <= 0:
                    raise ValueError(f"Preuve numérique non positive : {key}.")
    state=json.loads((path/"trainer_state.json").read_text(encoding="utf-8"))
    if state.get("global_step") != step or state.get("max_steps") != identity["steps"]:
        raise ValueError("Numéro de pas Trainer ou budget incohérent.")
    if not is_checkpoint_step(step, identity):
        raise ValueError("Checkpoint hors jalon déclaré.")


def verify(path, identity):
    path=Path(path)
    name=_NAME.fullmatch(path.name)
    if not name or path.is_symlink():
        raise ValueError("Nom de checkpoint invalide.")
    step=int(name[1])
    marker=path/_MARKER
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 256000:
        raise ValueError("Marqueur absent ou invalide.")
    declared=json.loads(marker.read_text(encoding="utf-8"))
    if (declared.get("format") != "shion-trainer-checkpoint-v1" or declared.get("step") != step
            or declared.get("identity") != identity):
        raise ValueError("Provenance du checkpoint incompatible.")
    found=_files(path)
    if found != declared.get("files"):
        raise ValueError("Intégrité SHA-256 du checkpoint non vérifiée.")
    _validate_payload(path,step,identity,found)
    return found


def save(local, archive, identity):
    local,archive=Path(local),Path(archive)
    name=_NAME.fullmatch(local.name)
    if not name:
        raise ValueError("Checkpoint Trainer sans pas explicite.")
    step=int(name[1])
    files=_files(local)
    _validate_payload(local,step,identity,files)
    destination=archive/local.name
    if destination.exists():
        if verify(destination,identity) != files:
            raise ValueError("Un checkpoint différent existe déjà pour ce pas.")
        return destination
    with tempfile.TemporaryDirectory(prefix=".shion-copy-",dir=archive) as tmp:
        stage=Path(tmp)/local.name
        stage.mkdir()
        for filename in files:
            shutil.copyfile(local/filename,stage/filename)
        (stage/_MARKER).write_text(json.dumps({"format":"shion-trainer-checkpoint-v1",
             "step":step,"identity":identity,"files":files},sort_keys=True),encoding="utf-8")
        verify(stage,identity)
        if destination.exists():
            raise ValueError("Un autre processus écrit déjà ce jalon.")
        stage.rename(destination)
        # Read again at the actual durable location; a damaged copy must
        # fail this training run rather than be presented as resumable.
        verify(destination,identity)
    return destination


def latest(archive, identity):
    matches=[]
    for path in Path(archive).iterdir():
        name=_NAME.fullmatch(path.name)
        if name:
            matches.append((int(name[1]),path))
    if not matches:
        return None
    _,path=max(matches)
    verify(path,identity)  # fail closed for corrupt final-named objects
    return path


def restore(remote, local_parent, identity):
    remote,local_parent=Path(remote),Path(local_parent)
    files=verify(remote,identity)
    local_parent.mkdir(parents=True,exist_ok=True)
    destination=local_parent/remote.name
    with tempfile.TemporaryDirectory(prefix=".shion-restore-",dir=local_parent) as tmp:
        stage=Path(tmp)/remote.name
        stage.mkdir()
        for filename in (*files,_MARKER):
            shutil.copyfile(remote/filename,stage/filename)
        verify(stage,identity)
        if destination.exists():
            raise ValueError("La destination de reprise doit être neuve.")
        stage.rename(destination)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",required=True)
    args=parser.parse_args()
    probe(args.probe)
    print("Probe Shion lecture/écriture vérifiée ; aucun poids chargé.")


if __name__=="__main__":
    main()
