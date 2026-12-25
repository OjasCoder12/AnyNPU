"""Python integration with the Rust `anynpu-llm` engine (real native execution)."""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


def _require_llm_runtime():
    from anynpu.llm import llm_info

    info = llm_info()
    if not info.get("available"):
        pytest.skip("Rust LLM engine not built (cargo build --release --workspace)")
    return info


def _write_tiny_llama_model(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": True,
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rng = np.random.default_rng(7)

    def weights(name: str, shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": weights("embed", (256, 32)),
        "model.norm.weight": (1.0 + np.arange(32, dtype=np.float32) * 0.001),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        for suffix, shape in [
            ("self_attn.q_proj.weight", (32, 32)),
            ("self_attn.k_proj.weight", (16, 32)),
            ("self_attn.v_proj.weight", (16, 32)),
            ("self_attn.o_proj.weight", (32, 32)),
            ("mlp.gate_proj.weight", (64, 32)),
            ("mlp.up_proj.weight", (64, 32)),
            ("mlp.down_proj.weight", (32, 64)),
        ]:
            tensors[f"{prefix}.{suffix}"] = weights(suffix, shape)
        tensors[f"{prefix}.input_layernorm.weight"] = (
            1.0 + np.arange(32, dtype=np.float32) * 0.001
        )
        tensors[f"{prefix}.post_attention_layernorm.weight"] = (
            1.0 + np.arange(32, dtype=np.float32) * 0.001
        )

    header = {}
    data = bytearray()
    for name, array in tensors.items():
        raw = np.asarray(array, dtype=np.float32).tobytes()
        start = len(data)
        data.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [start, len(data)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    model_path = directory / "model.safetensors"
    model_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(data))
    return directory


def test_llm_info_reports_honest_feature_statuses():
    info = _require_llm_runtime()
    assert info["available"] is True
    assert "llama" in info["supported_architectures"]
    assert "smollm" in info["supported_architectures"]
    features = info["features"]
    assert features["llama_style_prefill_and_decode"] == "implemented_and_verified"
    assert features["paged_kv_cache_fixed_blocks"] == "implemented_and_verified"
    assert features["prefix_caching_reference_counted"] == "implemented_and_verified"
    assert features["continuous_batching_scheduler"] == "implemented_and_verified"
    assert features["chunked_prefill"] == "implemented_and_verified"
    assert features["streaming_generation"] == "implemented_and_verified"
    assert features["cancellation"] == "implemented_and_verified"
    assert features["q8_quantized_weight_execution"] == "implemented_and_verified"
    assert features["q4_quantized_weight_execution"] == "implemented_and_verified"
    assert features["simd_optimized_cpu_kernels"] == "implemented_and_verified"
    assert features["multithreaded_cpu_execution"] == "implemented_and_verified"
    assert features["flash_attention"] == "not_implemented"
    assert features["gpt2_family_execution"] == "not_implemented"
    assert features["gpu_offload_and_hybrid_execution"] == "not_implemented"
    assert "q4_block64" in info["quantization_formats"]
    assert "q8_block64" in info["quantization_formats"]
    assert "rather than claimed" in info["notes"]


def test_native_llm_engine_generates_deterministically_and_reports_stats(tmp_path):
    _require_llm_runtime()
    from anynpu.errors import LLMError
    from anynpu.llm import RustLlmEngine

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")
    with RustLlmEngine(
        model_dir, kv_blocks=16, kv_block_size=4, max_batch_tokens=32
    ) as engine:
        stats = engine.stats()
        assert stats["model"] == "tiny-llama"
        assert stats["quantized"] is False
        assert stats["tokenizer"] == "byte"
        assert stats["kv_cache"]["total_blocks"] == 16
        assert stats["kv_cache"]["used_blocks"] == 0

        first = engine.generate_tokens([1, 2, 3], 4, seed=0)
        assert len(first["tokens"]) == 4
        assert first["finish_reason"] == "length"
        assert first["generated_tokens"] == 4
        assert first["prompt_tokens"] == 3
        assert first["error"] is None
        assert first["prefill_ms"] >= 0.0 and first["decode_ms"] >= 0.0
        second = engine.generate_tokens([1, 2, 3], 4, seed=0)
        assert first["tokens"] == second["tokens"]
        after = engine.stats()
        assert after["finished_sequences"] == 2
        assert after["kv_cache"]["used_blocks"] == 0
        assert after["kv_cache"]["prefix_hits"] >= 0

        # Text generation with the native byte tokenizer (no HF tokenizer files).
        text_output = engine.generate(
            "ab", 2, seed=0, use_hf_tokenizer=False
        )
        assert text_output["tokenizer"] == "byte"
        assert len(text_output["tokens"]) == 2
        assert text_output["finish_reason"] == "length"
    with pytest.raises(LLMError):
        engine.stats()


def test_native_llm_tokenizer_streaming_and_cancellation(tmp_path):
    _require_llm_runtime()
    from anynpu.llm import RustLlmEngine

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")

    class MockTokenizer:
        name_or_path = "mock-tokenizer"

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return {"hello": [1, 2, 3], "world": [4, 5]}.get(text, [9])

        def decode(self, tokens, skip_special_tokens=False):
            return "decoded:" + ",".join(str(t) for t in tokens)

    tokenizer = MockTokenizer()
    with RustLlmEngine(model_dir, kv_blocks=16, kv_block_size=4) as engine:
        streamed = []
        output = engine.generate(
            "hello",
            3,
            tokenizer=tokenizer,
            seed=1,
            on_token=streamed.append,
        )
        assert output["tokenizer"] == "mock-tokenizer"
        assert output["prompt_tokens"] == 3
        assert output["tokens"] == streamed
        assert len(output["tokens"]) == 3
        assert output["text"] == tokenizer.decode(output["tokens"])
        # Deterministic when repeated.
        repeat = engine.generate("hello", 3, tokenizer=tokenizer, seed=1)
        assert repeat["tokens"] == output["tokens"]

        # Cancellation before generation starts still returns a clean partial result.
        cancel = threading.Event()
        cancel.set()
        cancelled = engine.generate(
            "hello",
            5,
            tokenizer=tokenizer,
            seed=0,
            cancel_event=cancel,
        )
        assert cancelled["finish_reason"] == "cancelled"
        assert cancelled["tokens"] == []
        assert cancelled["generated_tokens"] == 0
        assert cancelled["prompt_tokens"] == 3

        # Engine stays usable after cancellation.
        after = engine.generate("world", 2, tokenizer=tokenizer, seed=0)
        assert after["finish_reason"] == "length"
        assert len(after["tokens"]) == 2
        assert engine.stats()["kv_cache"]["used_blocks"] == 0


def test_native_llm_q8_weights_reduce_storage_and_run(tmp_path):
    _require_llm_runtime()
    from anynpu.llm import RustLlmEngine

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")
    f32_engine = RustLlmEngine(model_dir, kv_blocks=16, kv_block_size=4)
    q8_engine = RustLlmEngine(
        model_dir, kv_blocks=16, kv_block_size=4, quantize_q8=True
    )
    try:
        f32_stats = f32_engine.stats()
        q8_stats = q8_engine.stats()
        assert f32_stats["quantized"] is False
        assert q8_stats["quantized"] is True
        assert q8_stats["model_weight_bytes"] < f32_stats["model_weight_bytes"]
        out = q8_engine.generate_tokens([1, 2, 3], 3, seed=0)
        assert len(out["tokens"]) == 3
        assert out["finish_reason"] == "length"
        assert out["error"] is None
    finally:
        f32_engine.close()
        q8_engine.close()


def test_native_llm_q4_threads_and_repeat_penalty_options(tmp_path):
    _require_llm_runtime()
    from anynpu.errors import LLMError
    from anynpu.llm import RustLlmEngine

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")
    with RustLlmEngine(
        model_dir,
        quantize_q4=True,
        threads=2,
        repeat_penalty=1.1,
        kv_blocks=16,
        kv_block_size=4,
        max_batch_tokens=32,
    ) as engine:
        stats = engine.stats()
        assert stats["quantized"] is True
        assert stats["quantization"] == "q4_block64"
        assert stats["threads"] == 2
        out = engine.generate_tokens([1, 2, 3], 3, seed=0)
        assert len(out["tokens"]) == 3
        assert out["finish_reason"] == "length"
        assert out["error"] is None
    with pytest.raises(LLMError):
        RustLlmEngine(model_dir, quantize_q8=True, quantize_q4=True)


def test_native_llm_benchmark_generation_measures_repeated_runs(tmp_path):
    _require_llm_runtime()
    from anynpu.llm import RustLlmEngine, benchmark_generation

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")
    with RustLlmEngine(model_dir, kv_blocks=16, kv_block_size=4) as engine:
        report = benchmark_generation(
            engine, [1, 2, 3], 2, runs=2, warmup=1, seed=0
        )
        assert report["runs"] == 2
        assert report["warmup"] == 1
        assert report["prompt_tokens"] == 3
        assert len(report["results"]) == 2
        assert report["median_decode_ms"] >= 0.0
        assert report["median_tokens_per_s"] >= 0.0
        assert len(report["last_output"]["tokens"]) == 2
        assert report["engine"]["finished_sequences"] == 3
    with pytest.raises(ValueError):
        benchmark_generation(engine, [1], 1, runs=0)


def test_cli_llm_commands(tmp_path, capsys):
    _require_llm_runtime()
    from anynpu.cli import main

    model_dir = _write_tiny_llama_model(tmp_path / "tiny-llama")
    code = main(["llm", "info", "--json"])
    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out)["available"] is True

    code = main(["llm", "info"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Rust LLM runtime: available" in out
    assert "flash_attention: not_implemented" in out

    code = main(
        [
            "llm",
            "generate",
            str(model_dir),
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--kv-blocks",
            "16",
            "--kv-block-size",
            "4",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["finish_reason"] == "length"
    assert len(payload["tokens"]) == 2
    assert payload["generated_tokens"] == 2

    code = main(
        [
            "llm",
            "generate",
            str(model_dir),
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--quantize-q4",
            "--threads",
            "2",
            "--repeat-penalty",
            "1.1",
            "--kv-blocks",
            "16",
            "--kv-block-size",
            "4",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["finish_reason"] == "length"
    assert len(payload["tokens"]) == 2

    code = main(
        [
            "llm",
            "bench",
            str(model_dir),
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--kv-blocks",
            "16",
            "--kv-block-size",
            "4",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["runs"] == 1
    assert payload["median_decode_ms"] >= 0.0
    assert len(payload["last_output"]["tokens"]) == 2

    code = main(
        [
            "llm",
            "bench",
            str(model_dir),
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "2",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--kv-blocks",
            "16",
            "--kv-block-size",
            "4",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "median decode=" in out
    assert "tokens/s=" in out
