"""Opt-in scoring of local merged HF and standalone GGUF checkpoints."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request
from uuid import uuid4

from shion_native.intent_eval import evaluate_contracts
from shion_native.pilot_intent import benchmarks, BASE_SUITE_SHA, CONFIRMATION_SUITE_SHA

LIMIT = 192
CONTEXT = 4096
FIXED = {"reference": BASE_SUITE_SHA, "confirmation": CONFIRMATION_SUITE_SHA}


def messages(prompt):
    from shion_gpu.corpus import prompt_messages
    first = prompt.split("\n", 1)[0]
    task = "chat" if first.startswith("Conversation") else "generate"
    return prompt_messages(task, prompt)


def local_file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Fichier local attendu : {path}")
    return path


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_generator(path, *, device):
    path = Path(path).resolve(strict=True)
    if (not path.is_dir() or not (path / "config.json").is_file()
            or (path / "adapter_config.json").exists()):
        raise ValueError("Un modèle local fusionné est requis, pas un adaptateur.")
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise ValueError("Poids SafeTensors locaux requis.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(path), **opts)
    model = AutoModelForCausalLM.from_pretrained(
        str(path), use_safetensors=True, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map={"": device}, **opts).eval()

    def generate(prompt):
        ids = tokenizer.apply_chat_template(messages(prompt), tokenize=True,
                                            add_generation_prompt=True, return_tensors="pt")
        if ids.shape[-1] + LIMIT > CONTEXT:
            raise ValueError("Contexte du banc dépassé.")
        with torch.inference_mode():
            ids = ids.to(device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                                    max_new_tokens=LIMIT, do_sample=False)
        return tokenizer.decode(output[0, ids.shape[-1]:], skip_special_tokens=True)

    files = sorted(f for f in path.iterdir() if f.is_file() and
                   (f.suffix in {".json", ".safetensors", ".jinja", ".model"}
                    or f.name in {"merges.txt", "vocab.txt"}))
    return generate, {f.name: file_hash(f) for f in files}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_json(port, endpoint, payload=None, *, api_key):
    if not 1 <= port <= 65535 or endpoint not in ("/v1/models", "/v1/chat/completions"):
        raise ValueError("Destination locale non valide.")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(f"http://127.0.0.1:{port}{endpoint}", data=body,
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
    with opener.open(request, timeout=120) as response:
        data = response.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("Réponse locale trop grande.")
    return json.loads(data)


@contextmanager
def gguf_generator(path, *, executable, threads, gpu_layers):
    model = local_file(path)
    executable = local_file(executable)
    if model.suffix.lower() != ".gguf":
        raise ValueError("Fichier GGUF requis.")
    with model.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Signature GGUF absente.")
    if not 1 <= threads <= 128 or not 0 <= gpu_layers <= 999:
        raise ValueError("Budget d’exécution non valide.")
    alias = "shion-offline-" + uuid4().hex
    api_key = uuid4().hex
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(executable), "--model", str(model), "--host", "127.0.0.1",
               "--port", str(port), "--alias", alias, "--ctx-size", str(CONTEXT),
               "--threads", str(threads), "--n-gpu-layers", str(gpu_layers),
               "--offline", "--jinja", "--api-key", api_key]
    # Do not let inherited llama.cpp flags select a different model or service.
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    child = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 180
        while True:
            if child.poll() is not None or time.monotonic() >= until:
                raise RuntimeError("Impossible de démarrer le llama-server local.")
            try:
                index = request_json(port, "/v1/models", api_key=api_key)
            except URLError:
                time.sleep(.25)
            else:
                if [row.get("id") for row in index.get("data", [])] != [alias]:
                    raise RuntimeError("Le serveur local n’annonce pas le modèle démarré.")
                break

        def generate(prompt, *, message_builder=messages):
            if child.poll() is not None:
                raise RuntimeError("Le llama-server s’est arrêté.")
            reply = request_json(port, "/v1/chat/completions",
                                 {"model": alias, "messages": message_builder(prompt),
                                  "max_tokens": LIMIT, "temperature": 0, "stream": False}, api_key=api_key)
            content = reply["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Le modèle n’a pas rendu de contenu textuel.")
            return content

        yield generate, {model.name: file_hash(model), "llama-server": file_hash(executable)}
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def score(generate, *, backend, fingerprints, native=None, settings=None):
    reports = {name: evaluate_contracts(generate, fixtures)
               for name, fixtures in benchmarks().items()}
    if {key: value["suite_sha256"] for key, value in reports.items()} != FIXED:
        raise ValueError("Les deux empreintes du banc sont obligatoires.")
    result = {"backend": backend, "model_files_sha256": fingerprints,
              "decode": {"temperature": 0, "max_new_tokens": LIMIT, "context": CONTEXT},
              "runtime": settings or {}, "reports": reports}
    if native:
        # Descriptive comparison only; native plan search uses a different decoder.
        result["native_comparison"] = {}
        for label, saved in native.items():
            paired = saved.get("reports", saved)
            if set(paired) != set(FIXED):
                raise ValueError("Rapport natif incomplet.")
            changes = {}
            for key, report in reports.items():
                reference = paired[key]
                if reference["suite_sha256"] != FIXED[key]:
                    raise ValueError("Empreinte du rapport natif différente.")
                totals = reference["totals"]
                if any(totals[k] != report["totals"][k]
                       for k in ("code_programs", "cases", "dialogue")):
                    raise ValueError("Dénominateurs du rapport natif différents.")
                changes[key] = {k: report["totals"][k] - totals[k] for k in
                                ("intent_programs", "dialogue_passes", "executed_cases")}
            result["native_comparison"][label] = changes
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("hf", "gguf"), required=True)
    parser.add_argument("--llama-server", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--compare-c6", type=Path)
    parser.add_argument("--compare-pilot", type=Path)
    args = parser.parse_args(argv)
    if args.backend == "gguf" and not args.llama_server:
        parser.error("--llama-server est requis pour GGUF.")
    native = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in
              (("c6", args.compare_c6), ("pilote", args.compare_pilot)) if p}
    with ExitStack() as stack:
        if args.backend == "hf":
            generate, fingerprints = hf_generator(args.model, device=args.device)
            settings = {"device": args.device}
        else:
            generate, fingerprints = stack.enter_context(gguf_generator(
                args.model, executable=args.llama_server,
                threads=args.threads, gpu_layers=args.gpu_layers))
            settings = {"threads": args.threads, "gpu_layers": args.gpu_layers}
        result = score(generate, backend=args.backend, fingerprints=fingerprints,
                       native=native, settings=settings)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
