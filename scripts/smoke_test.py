#!/usr/bin/env python3
"""End-to-end smoke test for an installed AnyNPU package.

Exercises the public CLI/API surface without needing external models: doctor,
bundled demo, ONNX bundle import/run/tune, warm HTTP server, universal
AutoModel paths for TorchScript/scikit-learn and (when installed) model
preparation and Hugging Face pipeline inference.

Usage:
    python scripts/smoke_test.py
Exit code 0 means every non-skipped check passed.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def skip(name, reason):
    RESULTS.append((name, "SKIP", reason))
    print(f"[SKIP] {name} - {reason}", flush=True)


def main() -> int:
    temp = tempfile.TemporaryDirectory(prefix="anynpu-smoke-")
    home = Path(temp.name) / "home"
    os.environ["ANYNPU_HOME"] = str(home)

    import anynpu
    from anynpu.cli import main as cli
    from anynpu.utils import tiny_features_model_path, tiny_model_path

    print(f"AnyNPU {anynpu.__version__} | Python {sys.version.split()[0]} | {sys.platform}", flush=True)
    check("import package", callable(anynpu.NPUDriver) and anynpu.AutoModel is not None)

    tiny = str(tiny_model_path())
    features = str(tiny_features_model_path())
    check("bundled models exist", Path(tiny).is_file() and Path(features).is_file())

    # CLI: doctor / demo / inspect
    import contextlib
    import io

    def run_cli(args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = cli(list(args))
        return code, buf.getvalue()

    code, out = run_cli(["doctor", "--json", "--no-training"])
    doctor = json.loads(out) if code == 0 else {}
    check("anynpu doctor --json", code == 0 and "providers" in doctor and "hardware" in doctor)

    code, out = run_cli(["run", tiny, "--provider", "cpu", "--json"])
    run_payload = json.loads(out) if code == 0 else {}
    check(
        "anynpu run (cpu, random input)",
        code == 0 and run_payload.get("provider", {}).get("id") == "cpu",
        "provider=" + str(run_payload.get("provider", {}).get("id")),
    )

    # Import -> bundle -> run/infer/tune
    bundle = Path(temp.name) / "bundle.anynpu"
    code, out = run_cli(["import", tiny, "-o", str(bundle), "--json"])
    imported = json.loads(out) if code == 0 else {}
    check("anynpu import (onnx bundle)", code == 0 and imported.get("framework") == "onnx")
    code, out = run_cli(
        ["run", str(bundle), "--provider", "cpu", "--input", "input=[[1,2,3,4,5,6,7,8]]", "--json"]
    )
    check("anynpu run bundle", code == 0 and json.loads(out)["provider"]["id"] == "cpu")
    code, out = run_cli(["inspect", str(bundle), "--json"])
    check("anynpu inspect bundle", code == 0 and json.loads(out)["inputs"][0]["name"] == "input")
    code, out = run_cli(["infer", str(bundle), "--input", "input=[[1,2,3,4,5,6,7,8]]", "--provider", "cpu", "--json"])
    check("anynpu infer onnx bundle", code == 0 and json.loads(out)["framework"] == "onnx")
    code, out = run_cli(["tune", str(bundle), "--provider", "cpu", "--runs", "2", "--warmup", "1", "--json"])
    tuned = json.loads(out) if code == 0 else {}
    check("anynpu tune bundle (cpu)", code == 0 and tuned.get("selected_provider_id") == "cpu")

    # Server + client with warm sessions
    from anynpu.server import NPUClient, NPUServer, NPUService

    service = NPUService({"tiny": str(bundle)}, token="smoke-token", quiet=True)
    server = NPUServer(("127.0.0.1", 0), service)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        client = NPUClient(f"http://127.0.0.1:{server.server_address[1]}", token="smoke-token", timeout=20)
        health = client.health()
        check("server /health", health.get("status") == "ok")
        first = client.run("tiny", {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}, provider="cpu")
        second = client.run("tiny", {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}, provider="cpu")
        check("server warm session reuse", first["warm"] is False and second["warm"] is True)
        arrays, headers = client.run_npz("tiny", provider="cpu")
        check("server NPZ response", arrays["logits"].shape == (1, 4) and headers.get("x-anynpu-provider") == "cpu")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Server rejects missing token
    service2 = NPUService({"tiny": str(bundle)}, token="required", quiet=True)
    server2 = NPUServer(("127.0.0.1", 0), service2)
    thread2 = threading.Thread(target=server2.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread2.start()
    try:
        from anynpu.errors import NPUClientError

        unauth = NPUClient(f"http://127.0.0.1:{server2.server_address[1]}", timeout=10)
        try:
            unauth.models()
            rejected = False
        except NPUClientError as exc:
            rejected = exc.status == 401
        check("server bearer auth", rejected)
    finally:
        server2.shutdown()
        server2.server_close()
        thread2.join(timeout=5)

    # Universal: scikit-learn + TorchScript when installed
    try:
        import joblib  # type: ignore
        import numpy as np
        import sklearn  # type: ignore
        from sklearn.linear_model import LogisticRegression

        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2], [2, 3], [3, 2], [3, 3]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        model_path = Path(temp.name) / "clf.joblib"
        joblib.dump(LogisticRegression().fit(X, y), str(model_path))
        sk_bundle = Path(temp.name) / "sk.anynpu"
        code, out = run_cli(["import", str(model_path), "-o", str(sk_bundle), "--json"])
        check("anynpu import (sklearn)", code == 0 and json.loads(out)["framework"] == "sklearn")
        code, out = run_cli(["infer", str(sk_bundle), "[[0,0],[3,3]]", "--json"])
        check("anynpu infer (sklearn)", code == 0 and json.loads(out)["outputs"] == [0, 1])
    except ImportError:
        skip("sklearn universal path", "scikit-learn/joblib not installed")

    try:
        import torch  # type: ignore

        class ScaleAdd(torch.nn.Module):
            def forward(self, x):
                return x * 2.0 + 1.0

        ts_path = Path(temp.name) / "scale_add.pt"
        torch.jit.save(torch.jit.trace(ScaleAdd(), (torch.randn(1, 4),)), str(ts_path))
        ts_bundle = Path(temp.name) / "ts.anynpu"
        code, out = run_cli(["import", str(ts_path), "-o", str(ts_bundle), "--json"])
        check("anynpu import (torchscript)", code == 0 and json.loads(out)["framework"] == "torchscript")
        code, out = run_cli(["infer", str(ts_bundle), "--input", "x=[[1,2,3,4]]", "--device", "cpu", "--json"])
        check("anynpu infer (torchscript)", code == 0 and json.loads(out)["outputs"] == [[3.0, 5.0, 7.0, 9.0]])
    except ImportError:
        skip("torchscript universal path", "PyTorch not installed")

    # Optional: model preparation + low-RAM staging
    try:
        import onnx  # type: ignore
        import onnxruntime.quantization  # type: ignore  # noqa: F401

        prepared = Path(temp.name) / "tiny_qdq.onnx"
        code, out = run_cli(
            ["prepare", tiny, "-o", str(prepared), "--format", "qdq", "--samples", "4", "--json"]
        )
        check("anynpu prepare (qdq)", code == 0 and json.loads(out)["quantized"] is True and prepared.is_file())

        plan_dir = Path(temp.name) / "tiny.lowram"
        code, out = run_cli(
            ["lowram", "prepare", tiny, "-o", str(plan_dir), "--stage-bytes", "300", "--json"]
        )
        plan_payload = json.loads(out) if code == 0 else {}
        check(
            "anynpu lowram prepare",
            code == 0 and plan_payload.get("stage_count", 0) >= 2 and plan_payload.get("format") == "anynpu-lowram-plan-v1",
        )
        code, out = run_cli(["lowram", "info", str(plan_dir), "--json"])
        check("anynpu lowram info", code == 0 and json.loads(out)["stage_count"] >= 2)
        code, out = run_cli(
            ["run", str(plan_dir), "--provider", "cpu", "--input", "input=[[1,2,3,4,5,6,7,8]]", "--json"]
        )
        low_payload = json.loads(out) if code == 0 else {}
        check(
            "anynpu run low-RAM plan",
            code == 0
            and low_payload.get("low_memory", {}).get("mode") == "low-memory-staged"
            and low_payload.get("low_memory", {}).get("peak_loaded_stages") == 1,
        )
        code, out = run_cli(
            [
                "infer",
                tiny,
                "--provider",
                "cpu",
                "--low-memory",
                "--stage-mb",
                "0.0003",
                "--input",
                "input=[[1,2,3,4,5,6,7,8]]",
                "--json",
            ]
        )
        check(
            "anynpu infer --low-memory",
            code == 0 and json.loads(out).get("low_memory", {}).get("mode") == "low-memory-staged",
        )
    except ImportError:
        skip("anynpu prepare + lowram", "onnx package not installed")

    # Optional: training demo, Adaptive Training Engine search + head training
    try:
        import torch  # noqa: F401

        code, out = run_cli(["train", "--demo", "--device", "cpu", "--epochs", "2", "--steps", "2", "--json"])
        check("anynpu train --demo", code == 0 and json.loads(out)["total_steps"] == 4)
        code, out = run_cli(
            [
                "train",
                "--demo",
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--steps",
                "1",
                "--trials",
                "8",
                "--trial-steps",
                "1",
                "--finalist-steps",
                "1",
                "--json",
            ]
        )
        tuned_payload = json.loads(out) if code == 0 else {}
        check(
            "anynpu train --demo --trials (Adaptive Training Engine)",
            code == 0
            and tuned_payload.get("autotune", {}).get("trials_requested") == 8
            and tuned_payload.get("autotune", {}).get("trials_evaluated", 0) >= 1
            and bool(tuned_payload.get("autotune", {}).get("bottleneck")),
        )
        code, out = run_cli(["train-head", "--demo", "--provider", "cpu", "--epochs", "10", "--json"])
        check("anynpu train-head --demo", code == 0 and json.loads(out)["extraction"]["samples"] == 384)
    except ImportError:
        skip("training paths", "PyTorch not installed")

    failed = [name for name, ok, _ in RESULTS if ok is False]
    passed = sum(1 for _, ok, _ in RESULTS if ok is True)
    skipped = sum(1 for _, ok, _ in RESULTS if ok == "SKIP")
    print(f"\nSmoke test summary: {passed} passed, {len(failed)} failed, {skipped} skipped", flush=True)
    temp.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
