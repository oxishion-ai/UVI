"""Authenticated loopback inference for native Shion checkpoints only."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT
DEFAULT = APP_ROOT / "shion-checkpoints" / "shion.pt"
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from shion.assistant import DEFAULT_MODEL, NATIVE_PROTOCOL, local_key_path, local_server_key

_MAX_BODY = 128 * 1024
_TASKS = {"chat", "explain", "diagnose", "repair", "generate", "optimize"}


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
    key = local_server_key()
    if not key:
        raise ValueError("Clé locale Shion illisible ou invalide.")
    return key


def checkpoint_path(checkpoint=None):
    path = Path(checkpoint or os.environ.get("SHION_CHECKPOINT", DEFAULT)).expanduser().resolve()
    if not path.is_file() or path.suffix != ".pt":
        raise ValueError("Checkpoint natif Shion (.pt) manquant. Voir docs/SERVEUR_LOCAL_CPU.md.")
    return path


def command(model=None, *, alias=DEFAULT_MODEL, port=8000):
    path = checkpoint_path(model)
    if getattr(sys, "frozen", False):
        raise ValueError("L'IDE empaqueté se connecte au serveur démarré depuis Python. Voir docs/SERVEUR_LOCAL_CPU.md.")
    return [sys.executable, "-m", "server.serve_shion", "--checkpoint", str(path),
            "--alias", alias, "--port", str(port)]


def _prompt_payload(payload, alias):
    if (not isinstance(payload, dict) or payload.get("model") != alias
            or payload.get("stream") is not False):
        raise ValueError("Modèle natif ou mode de réponse incorrect.")
    task, text = payload.get("uvi_task"), payload.get("uvi_text")
    if task not in _TASKS or not isinstance(text, str) or not text.strip() or len(text) > 24_000:
        raise ValueError("Tâche Shion ou texte invalide.")
    history = payload.get("uvi_history")
    if not isinstance(history, list) or len(history) > 8:
        raise ValueError("Historique invalide.")
    for row in history:
        if (not isinstance(row, list) or len(row) != 2 or row[0] not in ("user", "assistant")
                or not isinstance(row[1], str) or len(row[1]) > 2000):
            raise ValueError("Historique invalide.")
    max_tokens, temperature = payload.get("max_tokens"), payload.get("temperature")
    if (type(max_tokens) is not int or not 16 <= max_tokens <= 1024
            or type(temperature) not in (int, float)
            or not 0 <= temperature <= 1):
        raise ValueError("Budget de génération invalide.")
    return task, text, history, max_tokens, temperature


def build_server(model, alias, key, port, prompt_builder):
    """Provide one inference slot and a small bounded request pool."""
    if not key:
        raise ValueError("Une clé locale est obligatoire.")
    bearer = ("Bearer " + key).encode("ascii")
    generation = threading.Lock()

    class Server(ThreadingHTTPServer):
        request_slots = threading.BoundedSemaphore(8)

        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(8)
            return sock, address

        def process_request(self, request, client_address):
            if not self.request_slots.acquire(blocking=False):
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                self.request_slots.release()
                raise

        def process_request_thread(self, request, client_address):
            try:
                super().process_request_thread(request, client_address)
            finally:
                self.request_slots.release()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # The request and source must not enter service logs.

        def _json(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-Shion-Protocol", NATIVE_PROTOCOL)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            # Browser-origin requests (including malicious local web pages)
            # are not a supported transport. No CORS or unauthenticated routes.
            auth = self.headers.get("Authorization", "").encode("latin-1")
            if self.headers.get("Origin") is not None or not hmac.compare_digest(auth, bearer):
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "Clé locale Shion requise."})
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            if self.path != "/v1/models":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "Route inconnue."})
            self._json(HTTPStatus.OK, {"data": [{"id": alias}]})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/v1/chat/completions":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "Route inconnue."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= _MAX_BODY or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Requête trop volumineuse ou taille invalide.")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Requête tronquée.")
                task, text, history, max_tokens, temperature = _prompt_payload(json.loads(body), alias)
                prompt = prompt_builder(task, text, history=history)
            except (ValueError, TypeError, RecursionError, OSError):
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "Requête Shion invalide."})
            if not generation.acquire(blocking=False):
                return self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Génération locale en cours."})
            try:
                answer = model.generate(prompt, max_tokens=max_tokens, temperature=temperature)
                if not isinstance(answer, str) or not answer.strip() or len(answer) > 32_000:
                    raise ValueError("Réponse locale vide ou trop longue.")
            except Exception:
                return self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Génération Shion indisponible."})
            finally:
                generation.release()
            self._json(HTTPStatus.OK, {"choices": [{"message": {"content": answer}}]})

    return Server(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--alias", default=os.environ.get("SHION_LOCAL_MODEL", DEFAULT_MODEL))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                        help="Limite de threads PyTorch pour le calcul.")
    parser.add_argument("--allow-experimental", action="store_true",
                        help="Autorise explicitement le checkpoint pilote non validé.")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.port <= 65535 or not args.alias.strip() or len(args.alias) > 160:
            raise ValueError("Port ou nom de modèle invalide.")
        if not 1 <= args.threads <= 32:
            raise ValueError("Nombre de threads attendu : 1 à 32.")
        path = checkpoint_path(args.checkpoint)
        import torch
        from shion_native.data import make_prompt
        from shion_native.model import load_model

        torch.set_num_threads(args.threads)
        model = load_model(path, device=args.device)
        if getattr(model, "experimental", True) is not False and not args.allow_experimental:
            raise ValueError("Checkpoint expérimental : pour un essai explicite, ajoute --allow-experimental.")
        with build_server(model, args.alias, ensure_key(), args.port, make_prompt) as server:
            print(f"Shion natif prêt sur 127.0.0.1:{server.server_port} ({args.device}).", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        parser.exit(1, f"Shion : {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
