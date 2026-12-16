
import pytest

from shion_gpu import evaluate as E
from shion_native.data import make_prompt


def test_true_fixed_suites_score_bad_generation_without_oracle():
    seen = []
    result = E.score(lambda prompt: seen.append(prompt) or "?", backend="mock", fingerprints={})
    assert {k: v["suite_sha256"] for k, v in result["reports"].items()} == E.FIXED
    assert len(seen) == len(set(seen)) == 24
    for report in result["reports"].values():
        assert report["totals"]["intent_programs"] == 0
        assert report["totals"]["dialogue_passes"] == 0
        assert report["totals"]["executed_cases"] == 0


def test_gguf_loopback_with_mock_server(monkeypatch, tmp_path):
    model = tmp_path / "test.gguf"
    model.write_bytes(b"GGUFdummy")
    executable = tmp_path / "llama-server"
    executable.write_bytes(b"dummy")
    settings = {}
    prompt = make_prompt("generate", "énoncé")

    class Process:
        def poll(self):
            return 0 if settings.get("ended") else None
        def terminate(self):
            settings["ended"] = True
        def wait(self, timeout=None):
            return 0

    def start(command, **kwargs):
        settings["command"] = command
        assert command[command.index("--host") + 1] == "127.0.0.1"
        assert "--offline" in command
        return Process()

    def request(port, endpoint, payload=None, *, api_key):
        command = settings["command"]
        alias = command[command.index("--alias") + 1]
        assert api_key == command[command.index("--api-key") + 1]
        assert port == int(command[command.index("--port") + 1])
        if endpoint == "/v1/models":
            return {"data": [{"id": alias}]}
        assert payload["model"] == alias and payload["messages"] == E.messages(prompt)
        assert payload["temperature"] == 0 and payload["max_tokens"] == E.LIMIT
        return {"choices": [{"message": {"content": "réponse"}}]}

    monkeypatch.setattr(E.subprocess, "Popen", start)
    monkeypatch.setattr(E, "request_json", request)
    with E.gguf_generator(model, executable=executable, threads=1, gpu_layers=0) as (generate, hashes):
        assert generate(prompt) == "réponse"
        assert hashes == {"test.gguf": E.file_hash(model), "llama-server": E.file_hash(executable)}
    assert settings["ended"]


def test_hf_rejects_adapter_or_remote_without_importing_model(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="fusionné"):
        E.hf_generator(tmp_path, device="cpu")
    with pytest.raises(FileNotFoundError):
        E.hf_generator(tmp_path / "remote-name", device="cpu")


def test_optional_native_comparison_checks_suite_identity_and_counts():
    base = E.score(lambda _: "?", backend="mock", fingerprints={})
    compared = E.score(lambda _: "?", backend="mock", fingerprints={}, native={"c6": base})
    assert all(v == 0 for row in compared["native_comparison"]["c6"].values() for v in row.values())
    base["reports"]["reference"]["suite_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Empreinte"):
        E.score(lambda _: "?", backend="mock", fingerprints={}, native={"c6": base})
