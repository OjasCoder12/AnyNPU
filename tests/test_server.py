"""Persistent NPU server + client tests (real HTTP on an ephemeral port)."""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

import numpy as np
import pytest

from anynpu import cli
from anynpu.cli import main
from anynpu.driver import NPUDriver
from anynpu.errors import NPUClientError
from anynpu.server import (
    NPUClient,
    NPUServer,
    NPUService,
    create_server,
    parse_model_specs,
)

from conftest import FakeOrt, make_hardware, make_runtime


def _require_ort():
    pytest.importorskip("onnxruntime")


@pytest.fixture
def server_factory(tiny_model, dynamic_model, tmp_path, monkeypatch):
    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    started = []

    def _start(models=None, token=None, driver=None, **kwargs):
        if models is None:
            models = {"tiny": tiny_model, "dyn": dynamic_model}
        service = NPUService(models, token=token, quiet=True, driver=driver, **kwargs)
        server = NPUServer(("127.0.0.1", 0), service)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        started.append((server, thread))
        return server, f"http://127.0.0.1:{server.server_address[1]}", service

    yield _start
    for server, thread in started:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _raw_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict, bytes]:
    request = urlrequest.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urlrequest.urlopen(request, timeout=timeout) as response:
            return int(response.status), {k.lower(): v for k, v in response.headers.items()}, response.read()
    except urlerror.HTTPError as exc:
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, exc.read()


# -- model spec parsing / constructor validation -----------------------------


def test_parse_model_specs_bare_and_named(tiny_model, dynamic_model, tmp_path):
    models = parse_model_specs([tiny_model, f"other={dynamic_model}"])
    assert models["tiny_mlp"] == str(Path(tiny_model).resolve())
    assert models["other"] == str(Path(dynamic_model).resolve())

    with pytest.raises(ValueError) as info:
        parse_model_specs([tiny_model, f"tiny_mlp={dynamic_model}"])
    assert "Duplicate model name" in str(info.value)

    with pytest.raises(ValueError) as info:
        parse_model_specs([str(tmp_path / "missing.onnx")])
    assert "not found" in str(info.value)

    with pytest.raises(ValueError):
        parse_model_specs([])
    with pytest.raises(ValueError):
        parse_model_specs(["   "])


def test_service_constructor_validation(tiny_model):
    with pytest.raises(ValueError):
        NPUService({})
    with pytest.raises(ValueError):
        NPUService({"missing": "/definitely/not/here.onnx"})
    with pytest.raises(ValueError):
        NPUService({"tiny": tiny_model}, default_mode="turbo")
    with pytest.raises(ValueError):
        NPUService({"tiny": tiny_model}, max_sessions=0)
    with pytest.raises(ValueError):
        NPUService({"tiny": tiny_model}, max_body_bytes=100)
    with pytest.raises(ValueError):
        NPUService({"tiny": tiny_model}, token=123)  # type: ignore[arg-type]


# -- basic endpoints, auth, status -------------------------------------------


def test_health_models_status_and_auth(server_factory):
    _require_ort()
    _, url, _ = server_factory(token="s3cret-token")
    client = NPUClient(url, token="s3cret-token", timeout=10)

    # /health is intentionally public.
    status, _, body = _raw_request(url + "/health")
    assert status == 200
    health = json.loads(body)
    assert health["status"] == "ok"
    assert health["anynpu_version"] == "0.4.0"
    assert health["models"] == 2 and health["sessions_loaded"] == 0

    # /v1/* requires the bearer token.
    status, headers, body = _raw_request(url + "/v1/models")
    assert status == 401
    assert "bearer" in headers.get("www-authenticate", "").lower()
    assert json.loads(body)["type"] == "Unauthorized"

    wrong = NPUClient(url, token="wrong", timeout=10)
    with pytest.raises(NPUClientError) as info:
        wrong.models()
    assert info.value.status == 401

    listing = client.models()
    assert [m["name"] for m in listing["models"]] == ["tiny", "dyn"]
    for item in listing["models"]:
        assert item["exists"] is True and item["loaded_sessions"] == 0
        assert item["size_bytes"] > 0

    status_payload = client.status()
    assert status_payload["server"]["auth_required"] is True
    assert status_payload["server"]["max_sessions"] == 8
    assert status_payload["server"]["stats"]["requests_total"] >= 1
    assert status_payload["server"]["stats"]["sessions_loaded"] == 0
    assert any(p["id"] == "cpu" for p in status_payload["providers"])
    assert "hardware" in status_payload and "runtime" in status_payload


def test_health_is_public_when_no_token_configured(server_factory):
    _require_ort()
    _, url, _ = server_factory(token=None)
    client = NPUClient(url, timeout=10)
    assert client.health()["status"] == "ok"
    assert client.models()["models"]


# -- run: JSON, warm cache, NPZ, random inputs --------------------------------


def test_run_json_warm_cache_and_npz(server_factory, tiny_model):
    _require_ort()
    ort = pytest.importorskip("onnxruntime")
    _, url, _ = server_factory()
    client = NPUClient(url, timeout=10)

    inputs = {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}
    first = client.run("tiny", inputs, provider="cpu")
    assert first["model"] == "tiny"
    assert first["warm"] is False
    assert first["provider"]["id"] == "cpu"
    assert first["provider"]["tier"] == "cpu"
    assert first["provider"]["ep_used"] == ["CPUExecutionProvider"]
    assert first["cache_retry"] is False
    assert first["random_inputs"] == []
    assert first["outputs"]["logits"]["shape"] == [1, 4]
    assert first["outputs"]["logits"]["dtype"] == "float32"
    data = np.asarray(first["outputs"]["logits"]["data"])
    assert data.shape == (1, 4)
    assert np.all(np.isfinite(data))
    assert first["session_load_ms"] >= 0 and first["inference_ms"] >= 0 and first["queue_ms"] >= 0
    assert [a["provider_id"] for a in first["attempts"]] == ["cpu"]

    # Compare with direct ONNX Runtime execution to prove real inference.
    direct = ort.InferenceSession(tiny_model, providers=["CPUExecutionProvider"]).run(
        None, {"input": np.asarray(inputs["input"], dtype=np.float32)}
    )[0]
    np.testing.assert_allclose(data, direct, rtol=1e-6, atol=1e-6)

    second = client.run("tiny", inputs, provider="cpu")
    assert second["warm"] is True
    np.testing.assert_allclose(
        np.asarray(second["outputs"]["logits"]["data"]), direct, rtol=1e-6, atol=1e-6
    )

    arrays, headers = client.run_npz("tiny", inputs, provider="cpu")
    assert set(arrays) == {"logits"}
    np.testing.assert_allclose(arrays["logits"], direct, rtol=1e-6, atol=1e-6)
    assert headers["x-anynpu-provider"] == "cpu"
    assert headers["x-anynpu-tier"] == "cpu"
    assert headers["x-anynpu-warm"] == "1"
    assert headers["x-anynpu-mode"] == "latency"
    assert headers["content-type"] == "application/x-npz"

    health = client.health()
    assert health["sessions_loaded"] == 1
    assert health["requests_total"] == 3
    status = client.status()
    stats = status["server"]["stats"]
    assert stats["cache_misses"] == 1 and stats["cache_hits"] == 2
    assert stats["runs_total"] == 3 and stats["errors_total"] == 0


def test_run_npz_via_accept_header(server_factory, tiny_model):
    _require_ort()
    _, url, _ = server_factory(models={"tiny": tiny_model})
    body = json.dumps(
        {"provider": "cpu", "inputs": {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}}
    ).encode()
    status, headers, raw = _raw_request(
        url + "/v1/run",
        method="POST",
        body=body,
        headers={"Content-Type": "application/json", "Accept": "application/x-npz"},
    )
    assert status == 200
    assert headers["content-type"] == "application/x-npz"
    assert headers["x-anynpu-provider"] == "cpu"
    with np.load(io.BytesIO(raw)) as data:
        assert data["logits"].shape == (1, 4)


def test_run_random_inputs_dynamic_batch_and_default_model(server_factory, tiny_model):
    _require_ort()
    _, url, _ = server_factory()
    client = NPUClient(url, timeout=10)

    random_run = client.run("dyn", provider="cpu", batch_size=3, seed=5)
    assert random_run["random_inputs"] == ["x"]
    assert random_run["outputs"]["y"]["shape"] == [3, 4]

    warm = client.warm("dyn", provider="cpu")
    assert warm["warm"] is True
    assert warm["inputs"][0]["name"] == "x" and warm["inputs"][0]["shape"] == ["N", 8]
    assert warm["outputs"][0]["name"] == "y"

    # model may be omitted only when exactly one model is configured.
    _, single_url, _ = server_factory(models={"tiny": tiny_model})
    single = NPUClient(single_url, timeout=10)
    result = single.run(provider="cpu", inputs={"input": [[1, 2, 3, 4, 5, 6, 7, 8]]})
    assert result["model"] == "tiny"
    with pytest.raises(NPUClientError) as info:
        client.run(provider="cpu")
    assert info.value.status == 400
    assert "model" in str(info.value).lower()


# -- error handling -----------------------------------------------------------


def test_http_error_mapping_and_malformed_requests(server_factory):
    _require_ort()
    _, url, _ = server_factory(token="tok")
    auth = {"Authorization": "Bearer tok", "Content-Type": "application/json"}

    status, _, raw = _raw_request(url + "/v1/run", "POST", b"{not json", auth)
    assert status == 400 and "valid JSON" in json.loads(raw)["error"]
    status, _, raw = _raw_request(url + "/v1/run", "POST", b"[1,2,3]", auth)
    assert status == 400 and "JSON object" in json.loads(raw)["error"]
    status, _, raw = _raw_request(url + "/v1/nope", "POST", b"{}", auth)
    assert status == 404
    status, _, raw = _raw_request(
        url + "/v1/run", "POST", b"{}", {"Content-Type": "application/json"}
    )
    assert status == 401 and json.loads(raw)["type"] == "Unauthorized"

    client = NPUClient(url, token="tok", timeout=10)
    with pytest.raises(NPUClientError) as info:
        client.run("nope", provider="cpu")
    assert info.value.status == 404 and "Unknown model" in str(info.value)
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", {"nope": [[1, 2, 3, 4]]}, provider="cpu")
    assert info.value.status == 400 and info.value.payload["type"] == "InvalidInputs"
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", {"input": [[1, 2, 3]]}, provider="cpu")
    assert info.value.status == 400
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider="cpu", mode="turbo")  # type: ignore[arg-type]
    assert info.value.status == 400 and "mode" in str(info.value)
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider="mystery-provider")
    assert info.value.status == 400 and "Unknown provider" in str(info.value)
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", inputs="not-an-object", provider="cpu")  # type: ignore[arg-type]
    assert info.value.status == 400
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider="cpu", seed="abc")  # type: ignore[arg-type]
    assert info.value.status == 400
    with pytest.raises(NPUClientError) as info:
        client.bench("tiny", provider="cpu", runs=0)
    assert info.value.status == 400 and "runs" in str(info.value)
    with pytest.raises(NPUClientError) as info:
        client.tune("tiny", provider="cpu", warmup=-1)
    assert info.value.status == 400


def test_request_body_limit(server_factory, tiny_model):
    _require_ort()
    _, url, _ = server_factory(models={"tiny": tiny_model}, max_body_bytes=1024)
    client = NPUClient(url, timeout=10)
    big_inputs = {"input": [[0.0] * 8] * 200}
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", big_inputs, provider="cpu")
    assert info.value.status == 413
    assert "limit" in str(info.value).lower()


def test_client_connection_error_is_wrapped():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    client = NPUClient(f"http://127.0.0.1:{port}", timeout=1.0)
    with pytest.raises(NPUClientError) as info:
        client.health()
    assert info.value.status is None
    assert "Could not reach AnyNPU server" in str(info.value)


# -- fallback, strict NPU, cache behaviour -----------------------------------


def test_fallback_with_fake_driver_reports_attempts(server_factory, tiny_model):
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    runtime = make_runtime(eps, ort=FakeOrt(eps=eps, fail_eps=["QNNExecutionProvider"]))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    _, url, _ = server_factory(models={"tiny": tiny_model}, driver=driver)
    client = NPUClient(url, timeout=10)

    first = client.run("tiny", provider=None)
    assert first["provider"]["id"] == "cpu"
    assert first["attempts"][0]["provider_id"] == "qnn" and first["attempts"][0]["success"] is False
    assert first["attempts"][1]["provider_id"] == "cpu" and first["attempts"][1]["success"] is True
    assert first["warm"] is False
    second = client.run("tiny")
    assert second["warm"] is True
    stats = client.status()["server"]["stats"]
    assert stats["fallbacks"] == 1
    assert stats["cache_misses"] == 1 and stats["cache_hits"] == 1

    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider=None, allow_fallback=False)
    assert info.value.status == 500 and info.value.payload["type"] == "SessionCreationError"


def test_unavailable_provider_and_strict_npu_errors(server_factory, tiny_model):
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    _, url, _ = server_factory(models={"tiny": tiny_model}, driver=driver)
    client = NPUClient(url, timeout=10)
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider="openvino", allow_fallback=False)
    assert info.value.status == 503
    assert "not available" in str(info.value)
    assert "onnxruntime-ep-openvino" in str(info.value)
    with pytest.raises(NPUClientError) as info:
        client.run("tiny", provider=None, strict_npu=True)
    assert info.value.status == 503
    assert "No NPU execution provider" in str(info.value)


def test_lru_eviction_warm_and_unload(server_factory):
    _require_ort()
    _, url, _ = server_factory(max_sessions=1)
    client = NPUClient(url, timeout=10)
    a = client.run("tiny", provider="cpu")
    assert a["warm"] is False
    b = client.run("dyn", provider="cpu", batch_size=2, seed=0)
    assert b["warm"] is False
    stats = client.status()["server"]["stats"]
    assert stats["evictions"] == 1 and stats["sessions_loaded"] == 1
    a2 = client.run("tiny", provider="cpu")
    assert a2["warm"] is False  # evicted by dyn
    assert client.warm("tiny", provider="cpu")["warm"] is True
    assert client.unload("tiny") == {"unloaded": 1, "remaining": 0}
    assert client.status()["server"]["stats"]["unloaded_total"] == 1
    assert client.unload() == {"unloaded": 0, "remaining": 0}


def test_model_file_change_invalidates_warm_sessions(server_factory, tiny_model, tmp_path):
    _require_ort()
    model_copy = tmp_path / "mutable.onnx"
    shutil.copyfile(tiny_model, model_copy)
    _, url, _ = server_factory(models={"mutable": str(model_copy)})
    client = NPUClient(url, timeout=10)
    assert client.run("mutable", provider="cpu")["warm"] is False
    assert client.run("mutable", provider="cpu")["warm"] is True
    future = time.time() + 10
    os.utime(model_copy, (future, future))
    assert client.run("mutable", provider="cpu")["warm"] is False
    assert client.run("mutable", provider="cpu")["warm"] is True
    stats = client.status()["server"]["stats"]
    assert stats["invalidations"] >= 1
    assert stats["sessions_loaded"] == 1


def test_bench_and_tune_endpoints_update_cache(server_factory):
    _require_ort()
    _, url, _ = server_factory()
    client = NPUClient(url, timeout=10)

    bench = client.bench("tiny", provider="cpu", runs=1, warmup=0)
    assert bench["model"] == "tiny"
    assert [r["provider_id"] for r in bench["results"]] == ["cpu"]
    assert bench["results"][0]["parity"]["ok"] is True

    tuned = client.tune("tiny", provider="cpu", runs=1, warmup=0)
    assert tuned["selected_provider_id"] == "cpu"
    assert tuned["cache_written"] is True
    assert Path(tuned["cache_path"]).is_file()
    assert tuned["results"][0]["selected"] is True

    stats = client.status()["server"]["stats"]
    assert stats["benches_total"] == 1 and stats["tunes_total"] == 1

    run = client.run("tiny")
    assert run["provider"]["id"] == "cpu"
    assert run["warm"] is False  # tune dropped warm sessions for this model
    assert client.run("tiny")["warm"] is True

    before = Path(tuned["cache_path"]).read_text()
    tuned2 = client.tune("tiny", provider="cpu", runs=1, warmup=0, write_cache=False)
    assert tuned2["selected_provider_id"] == "cpu"
    assert tuned2["cache_written"] is False
    assert Path(tuned["cache_path"]).read_text() == before


def test_concurrent_requests_are_serialized_and_all_succeed(server_factory):
    _require_ort()
    _, url, _ = server_factory()
    results = []
    errors = []

    def worker(index: int):
        client = NPUClient(url, timeout=20)
        try:
            for _ in range(3):
                results.append(client.run("dyn", provider="cpu", batch_size=2, seed=index))
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not errors
    assert len(results) == 12
    assert all(r["outputs"]["y"]["shape"] == [2, 4] for r in results)
    stats = NPUClient(url, timeout=10).status()["server"]["stats"]
    assert stats["runs_total"] == 12
    assert stats["sessions_loaded"] == 1
    assert stats["cache_misses"] == 1
    assert stats["cache_hits"] == 11
    assert stats["errors_total"] == 0


# -- CLI integration ----------------------------------------------------------


def test_cli_serve_preloads_and_starts(monkeypatch, capsys, tiny_model, tmp_path):
    _require_ort()
    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    calls = {}

    def fake_serve_forever(self, poll_interval=0.5):
        calls["port"] = self.server_address[1]
        calls["service"] = self.service
        return

    monkeypatch.setattr(cli.NPUServer, "serve_forever", fake_serve_forever)
    code = main(
        [
            "serve", tiny_model, "--port", "0", "--provider", "cpu", "--preload",
            "--quiet", "--max-sessions", "3",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert f"listening on http://127.0.0.1:{calls['port']}" in captured.out
    assert "Preloaded tiny_mlp: cpu (cpu)" in captured.out
    assert "Endpoints: GET /health" in captured.out
    assert "Authentication:" not in captured.out
    service = calls["service"]
    assert service.max_sessions == 3
    assert service.health()["sessions_loaded"] == 1


def test_cli_serve_duplicate_model_name_errors(capsys, tiny_model, dynamic_model):
    code = main(["serve", f"t={tiny_model}", f"t={dynamic_model}", "--quiet"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Duplicate model name" in captured.err


def test_create_server_helper_starts_and_stops(tiny_model, tmp_path, monkeypatch):
    _require_ort()
    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    server = create_server("127.0.0.1", 0, {"tiny": tiny_model}, quiet=True, token="abc")
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        client = NPUClient(url, token="abc", timeout=10)
        assert client.health()["status"] == "ok"
        assert client.run("tiny", provider="cpu")["outputs"]["logits"]["shape"] == [1, 4]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
