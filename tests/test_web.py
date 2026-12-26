"""Tests for the local AnyNPU web console (stdlib HTTP server and assets)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from anynpu.web import create_web_server


def _write_tiny_model(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model_dir = tmp_path / "tiny-hf-llama"
    model_dir.mkdir()
    config = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    model.save_pretrained(model_dir)
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(
        models.WordLevel(vocab={"[UNK]": 0, "Hello": 1, "world": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]"
    ).save_pretrained(model_dir)
    return model_dir


def _start_server(**kwargs):
    server = create_web_server(port=0, quiet=True, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]
    return server, thread, f"http://{host}:{port}"


def _get(url):
    with urllib.request.urlopen(url) as response:
        return response.headers.get("Content-Type", ""), response.read().decode("utf-8")


def test_web_console_serves_assets_and_benchmarks():
    repo_benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
    server, thread, base = _start_server(benchmarks_dir=str(repo_benchmarks))
    try:
        content_type, html = _get(f"{base}/")
        assert content_type.startswith("text/html")
        assert "anynpu console" in html
        assert 'id="generate-form"' in html
        assert 'id="chat-form"' in html

        content_type, css = _get(f"{base}/app.css")
        assert content_type.startswith("text/css")
        assert "Hallmark" in css

        content_type, js = _get(f"{base}/app.js")
        assert "javascript" in content_type
        assert "api/generate" in js
        assert "api/chat" in js

        _, overview_text = _get(f"{base}/api/overview")
        overview = json.loads(overview_text)
        assert overview["version"]
        assert "llm" in overview
        assert "torch_backend" in overview
        assert overview["web"]["max_cached_engines"] == 3

        _, benchmark_text = _get(f"{base}/api/benchmarks")
        benchmarks = json.loads(benchmark_text)
        assert "t4" in benchmarks["files"]
        assert benchmarks["files"]["t4"]["anynpu_torch"]["single"]["median_tokens_per_s"] > 0
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)


def test_web_console_generate_with_tiny_torch_model(tmp_path):
    model_dir = _write_tiny_model(tmp_path)
    server, thread, base = _start_server(benchmarks_dir=str(tmp_path))
    try:
        request = urllib.request.Request(
            f"{base}/api/generate",
            data=json.dumps(
                {"model": str(model_dir), "prompt": "Hello", "max_tokens": 2, "backend": "torch"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["backend"] == "torch"
        assert payload["generated_tokens"] == 2
        assert len(payload["tokens"]) == 2
        assert isinstance(payload.get("text"), str)
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)


def test_web_console_reports_missing_benchmarks_and_generate_errors(tmp_path):
    server, thread, base = _start_server(benchmarks_dir=str(tmp_path))
    try:
        _, benchmark_text = _get(f"{base}/api/benchmarks")
        benchmarks = json.loads(benchmark_text)
        assert benchmarks["files"] == {}
        assert benchmarks["note"]

        request = urllib.request.Request(
            f"{base}/api/generate",
            data=json.dumps({"model": str(tmp_path / "missing"), "prompt": "Hello"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request)
        assert exc.value.code == 400
        payload = json.loads(exc.value.read().decode("utf-8"))
        assert "not found" in payload["error"].lower()

        bad_request = urllib.request.Request(
            f"{base}/api/generate",
            data=b"not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_request)
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)

def test_web_console_live_bench_and_validation(tmp_path):
    model_dir = _write_tiny_model(tmp_path)
    server, thread, base = _start_server(benchmarks_dir=str(tmp_path))
    try:
        request = urllib.request.Request(
            f"{base}/api/bench",
            data=json.dumps(
                {
                    "model": str(model_dir),
                    "prompt": "Hello",
                    "batch_sizes": "1, 2",
                    "max_tokens": 2,
                    "runs": 1,
                    "warmup": 0,
                    "backend": "torch",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["backend"] == "torch"
        assert payload["live"] is True
        assert [row["batch"] for row in payload["results"]] == [1, 2]
        assert payload["single"]["batch"] == 1
        assert payload["max_tokens"] == 2
        assert payload["runs"] == 1

        bad_batch = urllib.request.Request(
            f"{base}/api/bench",
            data=json.dumps(
                {"model": str(model_dir), "prompt": "Hello", "batch_sizes": "0"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_batch)
        assert exc.value.code == 400
        assert "between 1 and 2048" in json.loads(
            exc.value.read().decode("utf-8")
        )["error"]

        missing = urllib.request.Request(
            f"{base}/api/bench",
            data=json.dumps(
                {"model": str(tmp_path / "missing"), "prompt": "Hello"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(missing)
        assert exc.value.code == 400
        assert "not found" in json.loads(
            exc.value.read().decode("utf-8")
        )["error"].lower()
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)


def test_find_benchmarks_dir_uses_packaged_web_benchmarks(tmp_path, monkeypatch):
    from anynpu import web as web_module

    package_dir = tmp_path / "anynpu"
    packaged = package_dir / "web_benchmarks"
    packaged.mkdir(parents=True)
    (packaged / "smollm-135m-m1-cpu.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(web_module, "__file__", str(package_dir / "web.py"))
    monkeypatch.chdir(tmp_path)
    assert web_module.find_benchmarks_dir() == packaged.resolve()


def test_web_console_chat_with_tiny_torch_model(tmp_path):
    model_dir = _write_tiny_model(tmp_path)
    server, thread, base = _start_server(benchmarks_dir=str(tmp_path))
    try:
        request = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps(
                {
                    "model": str(model_dir),
                    "system": "Be brief",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 2,
                    "backend": "torch",
                    "temperature": 0.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["reply"]["role"] == "assistant"
        assert isinstance(payload["reply"]["content"], str)
        assert payload["generated_tokens"] == 2
        assert payload["backend"] == "torch"
        assert payload["chat"]["system"] == "Be brief"
        assert payload["chat"]["context_limit"] == 64
        assert payload["chat"]["truncated_messages"] == 0

        bad_last = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps(
                {
                    "model": str(model_dir),
                    "messages": [{"role": "assistant", "content": "Hi"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_last)
        assert exc.value.code == 400
        assert "last message must be from the user" in json.loads(
            exc.value.read().decode("utf-8")
        )["error"]

        bad_role = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps(
                {
                    "model": str(model_dir),
                    "messages": [{"role": "system", "content": "Hi"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_role)
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)


def test_web_console_chat_truncates_old_turns(tmp_path):
    from anynpu.web import WebConsole

    model_dir = _write_tiny_model(tmp_path)
    console = WebConsole(model=str(model_dir), benchmarks_dir=str(tmp_path))
    try:
        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(char) % 256 for char in text]

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "world"},
            {"role": "user", "content": "Hello again"},
        ]
        _rendered, tokens, truncated, limit = console._prepare_chat_input(
            FakeTokenizer(), model_dir, "Be brief", messages, 2
        )
        assert limit == 64
        assert truncated >= 1
        assert len(tokens) <= 46
    finally:
        console.close()


def test_web_console_detects_local_models(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYNPU_MODELS_DIRS", "")
    models_root = tmp_path / "models"
    good = models_root / "SmolLM-135M"
    good.mkdir(parents=True)
    (good / "config.json").write_text(
        '{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}',
        encoding="utf-8",
    )
    (good / "model.safetensors").write_bytes(b"weights")
    (good / "tokenizer.json").write_text("{}", encoding="utf-8")
    incomplete = models_root / "not-a-model"
    incomplete.mkdir()
    (incomplete / "config.json").write_text("{}", encoding="utf-8")

    hub = tmp_path / "hub"
    snapshot = hub / "models--org--demo" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (snapshot / "pytorch_model.bin").write_bytes(b"weights")

    server, thread, base = _start_server(
        benchmarks_dir=str(tmp_path),
        models_dirs=[str(models_root), str(hub)],
    )
    try:
        _, body = _get(f"{base}/api/models")
        payload = json.loads(body)
        by_path = {item["path"]: item for item in payload["models"]}
        good_path = str(good.resolve())
        snapshot_path = str(snapshot.resolve())
        assert good_path in by_path
        assert snapshot_path in by_path
        assert str(incomplete.resolve()) not in by_path
        assert by_path[good_path]["format"] == "safetensors"
        assert by_path[good_path]["model_type"] == "LlamaForCausalLM"
        assert by_path[good_path]["has_tokenizer"] is True
        assert by_path[snapshot_path]["name"] == "org/demo"
        assert by_path[snapshot_path]["format"] == "pytorch"
        assert by_path[snapshot_path]["source"] == "huggingface-cache"
        assert payload["count"] >= 2
        assert str(models_root.resolve()) in payload["roots"]
    finally:
        server.shutdown()
        server.server_close()
        server.console.close()
        thread.join(timeout=2)


def test_model_discovery_reads_env_and_skips_duplicates(tmp_path, monkeypatch):
    from anynpu.model_discovery import discover_local_models

    root = tmp_path / "models"
    model = root / "tiny"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("ANYNPU_MODELS_DIRS", str(root))
    first = discover_local_models()
    second = discover_local_models([str(root)])
    paths = [item["path"] for item in first["models"]]
    assert paths.count(str(model.resolve())) == 1
    assert str(model.resolve()) in [item["path"] for item in second["models"]]
