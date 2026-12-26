"""Tests for the local AnyNPU web console (stdlib HTTP server and assets)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from anynpu.web import create_web_server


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

        content_type, css = _get(f"{base}/app.css")
        assert content_type.startswith("text/css")
        assert "Hallmark" in css

        content_type, js = _get(f"{base}/app.js")
        assert "javascript" in content_type
        assert "api/generate" in js

        _, overview_text = _get(f"{base}/api/overview")
        overview = json.loads(overview_text)
        assert overview["version"]
        assert "llm" in overview
        assert "torch_backend" in overview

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
    torch = pytest.importorskip("torch")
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
