"""Start Shion conversation on loopback using a local llama-server binary."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import urllib.request

NAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/" + NAME
SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
SIZE = 1117320736
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "models" / NAME
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from shion.assistant import local_key_path, local_server_key


def download(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"{path} existe déjà ; aucun écrasement.")
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(URL, timeout=60) as source, partial.open("xb") as target:
        digest, n = hashlib.sha256(), 0
        try:
            while data := source.read(1024 * 1024):
                n += len(data)
                if n > SIZE:
                    raise ValueError("Poids téléchargés plus volumineux qu'attendu.")
                digest.update(data)
                target.write(data)
            if n != SIZE or digest.hexdigest() != SHA256:
                raise ValueError("Taille ou SHA-256 des poids incorrect.")
        except BaseException:
            target.close()
            partial.unlink(missing_ok=True)
            raise
    # Link then unlink to refuse a destination created concurrently.
    os.link(partial, path)
    partial.unlink()


def ensure_key():
    path = local_key_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(secrets.token_urlsafe(32) + "\n")
    if not local_server_key():
        raise ValueError("Clé locale Shion illisible ou invalide.")
    return path.resolve()


def command(model=None, *, alias="shion-local", port=8000):
    binary = os.environ.get("SHION_LLAMA_SERVER") or shutil.which("llama-server")
    if not binary:
        raise ValueError("llama-server est introuvable. Installe llama.cpp ou renseigne SHION_LLAMA_SERVER.")
    gguf = Path(model or os.environ.get("SHION_GGUF_PATH", DEFAULT)).expanduser().resolve()
    if not gguf.is_file():
        raise ValueError("Poids GGUF manquants : python server/serve_llamacpp.py --download.")
    return [binary, "-m", str(gguf), "--alias", alias,
            "--host", "127.0.0.1", "--port", str(port),
            "-c", "8192", "-np", "1", "-ngl", "0", "--no-webui",
            "--api-key-file", str(ensure_key())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--alias", default=os.environ.get("SHION_LOCAL_MODEL", "shion-local"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--download", action="store_true", help="Télécharge uniquement les poids officiels et vérifie leur SHA-256.")
    args = parser.parse_args()
    try:
        if args.download:
            download(args.model or DEFAULT)
            print("Poids vérifiés. Relance la commande sans --download pour démarrer Shion.")
            return 0
        argv = command(args.model, alias=args.alias, port=args.port)
        if os.name == "nt":
            return subprocess.call(argv)
        os.execvp(argv[0], argv)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Shion : {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
