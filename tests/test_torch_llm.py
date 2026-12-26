"""Tests for the PyTorch accelerator LLM backend (CPU path in CI)."""

from __future__ import annotations

import json

import pytest


def _write_tiny_hf_model(directory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    directory.mkdir(parents=True, exist_ok=True)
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
    model.save_pretrained(directory)
    return directory


def test_torch_llm_info_reports_backend_capabilities():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from anynpu.torch_llm import torch_llm_info

    info = torch_llm_info()
    assert info["backend"] == "torch"
    assert info["available"] is True
    assert info["features"]["batched_greedy_decode"] == "implemented_and_verified"
    assert info["features"]["rust_engine_gpu_offload"] == "not_implemented"


def test_torch_llm_engine_generates_and_benchmarks_on_cpu(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from anynpu.torch_llm import TorchLlmEngine

    model_dir = _write_tiny_hf_model(tmp_path / "tiny-hf-llama")
    with TorchLlmEngine(
        model_dir,
        device="cpu",
        dtype="float32",
        attn_implementation="eager",
    ) as engine:
        stats = engine.stats()
        assert stats["backend"] == "torch"
        assert stats["device_type"] == "cpu"
        assert stats["parameter_dtype"] == "float32"
        assert stats["decode_mode"] == "eager-manual"
        assert "quantization" not in stats
        first = engine.generate_tokens([1, 2, 3], 3, temperature=0.0)
        assert len(first["tokens"]) == 3
        assert first["generated_tokens"] == 3
        assert first["prompt_tokens"] == 3
        assert first["finish_reason"] == "length"
        assert first["error"] is None
        second = engine.generate_tokens([1, 2, 3], 3, temperature=0.0)
        assert second["tokens"] == first["tokens"]
        report = engine.benchmark_batches(
            [1, 2, 3],
            [1, 2],
            2,
            runs=1,
            warmup=0,
            sample_gpu=False,
        )
        assert report["backend"] == "torch"
        assert report["mode"] == "decode-only"
        assert [row["batch"] for row in report["results"]] == [1, 2]
        assert all(row["median_tokens_per_s"] > 0 for row in report["results"])
        assert report["best"] is not None
        assert report["single"]["batch"] == 1


def test_cli_llm_torch_backend(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from anynpu.cli import main

    model_dir = _write_tiny_hf_model(tmp_path / "tiny-hf-llama")
    code = main(
        [
            "llm",
            "bench",
            str(model_dir),
            "--backend",
            "torch",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--batch-sizes",
            "1,2",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["backend"] == "torch"
    assert payload["stats"]["device_type"] == "cpu"
    assert payload["max_new_tokens"] == 2
    assert [row["batch"] for row in payload["results"]] == [1, 2]
    assert payload["best"]["median_tokens_per_s"] > 0

    code = main(
        [
            "llm",
            "generate",
            str(model_dir),
            "--backend",
            "torch",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["backend"] == "torch"
    assert payload["generated_tokens"] == 2
    assert len(payload["tokens"]) == 2
