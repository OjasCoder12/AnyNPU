"""End-to-end CLI tests (in-process) across commands and error paths."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from anynpu import cli
from anynpu.cli import main
from anynpu.driver import NPUDriver

from conftest import FakeOrt, make_hardware, make_runtime


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "anynpu-home"
    monkeypatch.setenv("ANYNPU_HOME", str(home))
    for key in ("ANYNPU_TRAINING_DEVICE", "ANYNPU_DEVICE", "ANYNPU_TRAINING_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    return home


def _run(capsys, argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _require_ort():
    ort = pytest.importorskip("onnxruntime")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU EP is not available in this ONNX Runtime build")
    return ort


def _require_torch():
    return pytest.importorskip("torch")


# -- meta / diagnostics ------------------------------------------------------


def test_no_command_prints_help(capsys):
    code, out, err = _run(capsys, [])
    assert code == 0
    assert "usage: anynpu" in out.lower()
    for command in ("doctor", "tune", "train", "train-head", "prepare", "serve", "import", "infer"):
        assert command in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert out.strip() == "anynpu 0.5.0"


def test_doctor_json_without_training(capsys):
    code, out, err = _run(capsys, ["doctor", "--json", "--no-training"])
    assert code == 0
    payload = json.loads(out)
    assert payload["anynpu_version"] == "0.5.0"
    assert "platform" in payload and "hardware" in payload and "runtime" in payload
    provider_ids = [row["id"] for row in payload["providers"]]
    assert "coreml" in provider_ids and "cpu" in provider_ids and "openvino" in provider_ids
    assert payload["training"] is None


def test_doctor_text_sections(capsys):
    code, out, err = _run(capsys, ["doctor", "--no-training"])
    assert code == 0
    for heading in ("SYSTEM", "NPU HARDWARE", "EXECUTION PROVIDERS", "RECOMMENDED FOR INFERENCE"):
        assert heading in out


def test_devices_json(capsys):
    code, out, err = _run(capsys, ["devices", "--json"])
    assert code == 0
    payload = json.loads(out)
    assert "npus" in payload and "devices" in payload and "system" in payload


def test_devices_text(capsys):
    code, out, err = _run(capsys, ["devices"])
    assert code == 0
    assert "NPU" in out


def test_providers_json(capsys):
    code, out, err = _run(capsys, ["providers", "--json"])
    assert code == 0
    payload = json.loads(out)
    by_id = {p["id"]: p for p in payload["providers"]}
    assert "cpu" in by_id and "coreml" in by_id
    assert isinstance(by_id["cpu"]["available"], bool)
    assert "install_hint" in by_id["openvino"]


def test_providers_text(capsys):
    code, out, err = _run(capsys, ["providers"])
    assert code == 0
    assert "Provider" in out and "Tier" in out
    assert "openvino" in out


# -- inspect ----------------------------------------------------------------


def test_inspect_static_model_json(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(capsys, ["inspect", tiny_model, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["inputs"] == [{"name": "input", "shape": [1, 8], "type": "tensor(float)"}]
    assert payload["outputs"][0]["name"] == "logits"
    assert payload["dynamic_inputs"] == []
    assert len(payload["sha256"]) == 64


def test_inspect_dynamic_model_warns(capsys, dynamic_model):
    _require_ort()
    code, out, err = _run(capsys, ["inspect", dynamic_model, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["dynamic_inputs"] == ["x"]
    assert any("Dynamic input shapes" in note for note in payload["notes"])


def test_inspect_text_output(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(capsys, ["inspect", tiny_model])
    assert code == 0
    assert "Inputs:" in out and "Outputs:" in out and "tensor(float)" in out


def test_inspect_missing_model_errors(capsys, tmp_path):
    code, out, err = _run(capsys, ["inspect", str(tmp_path / "missing.onnx"), "--json"])
    assert code == 1
    assert "not found" in json.loads(out)["error"].lower()


# -- run ---------------------------------------------------------------------


def test_run_json_cpu_with_explicit_input(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(
        capsys,
        ["run", tiny_model, "--provider", "cpu", "--json", "--input", "input=[[1,2,3,4,5,6,7,8]]"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["provider"]["id"] == "cpu"
    assert payload["provider"]["ep_name"] == "CPUExecutionProvider"
    assert payload["random_inputs"] == []
    assert payload["outputs"][0]["name"] == "logits"
    assert payload["outputs"][0]["shape"] == [1, 4]
    assert payload["cache_retry"] is False
    assert payload["attempts"][-1]["success"] is True


def test_run_saves_npz_and_uses_random_inputs(capsys, tiny_model, tmp_path):
    _require_ort()
    target = tmp_path / "result"
    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "cpu", "--json", "--output", str(target)])
    assert code == 0
    payload = json.loads(out)
    assert payload["random_inputs"] == ["input"]
    saved = Path(payload["saved_output"])
    assert saved == target.with_suffix(".npz")
    assert saved.is_file()
    with np.load(saved) as data:
        assert list(data.keys()) == ["logits"]
        assert data["logits"].shape == (1, 4)


def test_run_dynamic_model_uses_batch_size(capsys, dynamic_model):
    _require_ort()
    code, out, err = _run(capsys, ["run", dynamic_model, "--provider", "cpu", "--json", "--batch-size", "3"])
    assert code == 0
    payload = json.loads(out)
    assert payload["outputs"][0]["shape"] == [3, 4]


def test_run_text_output(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "cpu", "--input", "input=[[1,2,3,4,5,6,7,8]]"])
    assert code == 0
    assert "Provider: cpu" in out
    assert "Synthetic random inputs" not in out
    assert "logits" in out and "preview" in out


def test_lowram_prepare_info_and_run_json(capsys, tiny_model, tmp_path):
    _require_ort()
    pytest.importorskip("onnx")
    plan_dir = tmp_path / "tiny.lowram"
    code, out, err = _run(
        capsys,
        [
            "lowram",
            "prepare",
            tiny_model,
            "-o",
            str(plan_dir),
            "--stage-bytes",
            "300",
            "--json",
        ],
    )
    assert code == 0
    plan = json.loads(out)
    assert plan["format"] == "anynpu-lowram-plan-v1"
    assert plan["stage_count"] >= 2
    assert plan["directory"] == str(plan_dir)
    assert plan["stage_count"] == len(plan["stages"])
    assert all((plan_dir / stage["file"]).is_file() for stage in plan["stages"])

    code, out, err = _run(capsys, ["lowram", "info", str(plan_dir), "--json"])
    assert code == 0
    info = json.loads(out)
    assert info["stage_count"] == plan["stage_count"]
    assert info["inputs"][0]["name"] == "input"

    code, out, err = _run(
        capsys,
        [
            "run",
            str(plan_dir),
            "--provider",
            "cpu",
            "--input",
            "input=[[1,2,3,4,5,6,7,8]]",
            "--json",
        ],
    )
    assert code == 0
    staged = json.loads(out)
    assert staged["low_memory"]["mode"] == "low-memory-staged"
    assert staged["low_memory"]["stage_count"] == plan["stage_count"]
    assert staged["low_memory"]["peak_loaded_stages"] == 1
    assert staged["outputs"][0]["shape"] == [1, 4]
    staged_values = staged["outputs"][0]["preview"]

    code, out, err = _run(
        capsys,
        [
            "run",
            tiny_model,
            "--provider",
            "cpu",
            "--input",
            "input=[[1,2,3,4,5,6,7,8]]",
            "--json",
        ],
    )
    assert code == 0
    normal = json.loads(out)
    assert "low_memory" not in normal
    assert normal["outputs"][0]["preview"] == staged_values

    code, out, err = _run(
        capsys,
        [
            "run",
            tiny_model,
            "--provider",
            "cpu",
            "--low-memory",
            "--stage-mb",
            "0.0003",
            "--input",
            "input=[[1,2,3,4,5,6,7,8]]",
            "--json",
        ],
    )
    assert code == 0
    low = json.loads(out)
    assert low["low_memory"]["stage_count"] >= 2
    assert low["low_memory"]["peak_loaded_stages"] == 1
    assert low["outputs"][0]["preview"] == staged_values

    code, out, err = _run(
        capsys,
        [
            "infer",
            tiny_model,
            "--provider",
            "cpu",
            "--low-memory",
            "--stage-mb",
            "0.0003",
            "--input",
            "input=[[1,2,3,4,5,6,7,8]]",
            "--json",
        ],
    )
    assert code == 0
    inferred = json.loads(out)
    assert inferred["low_memory"]["mode"] == "low-memory-staged"
    assert inferred["low_memory"]["stage_count"] >= 2


def test_lowram_text_outputs(capsys, tiny_model, tmp_path):
    _require_ort()
    pytest.importorskip("onnx")
    plan_dir = tmp_path / "tiny.lowram"
    code, out, err = _run(capsys, ["lowram", "prepare", tiny_model, "-o", str(plan_dir), "--stage-bytes", "300"])
    assert code == 0
    assert "Low-RAM plan:" in out
    assert "stages: 2" in out or "stages:" in out
    assert "Next: anynpu run" in out
    code, out, err = _run(capsys, ["run", str(plan_dir), "--provider", "cpu", "--input", "input=[[1,2,3,4,5,6,7,8]]"])
    assert code == 0
    assert "Low-RAM:" in out
    assert "stage(s)" in out
    code, out, err = _run(capsys, ["lowram"])
    assert code == 1
    assert "lowram prepare" in err


def test_run_unknown_provider_json_error(capsys, tiny_model):
    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "nope", "--json"])
    assert code == 1
    assert err == ""
    assert "Unknown provider" in json.loads(out)["error"]


def test_run_input_file_and_validation_errors(capsys, tiny_model, tmp_path):
    _require_ort()
    arr_path = tmp_path / "input.npy"
    np.save(arr_path, np.arange(8, dtype=np.float32).reshape(1, 8))
    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "cpu", "--json", "--input", f"input=@{arr_path}"])
    assert code == 0
    payload = json.loads(out)
    assert payload["outputs"][0]["shape"] == [1, 4]
    assert payload["outputs"][0]["dtype"] == "float32"

    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "cpu", "--json", "--input", "input=[[1,2,3]]"])
    assert code == 1
    assert "expects shape" in json.loads(out)["error"]

    code, out, err = _run(capsys, ["run", tiny_model, "--provider", "cpu", "--json", "--input", "nope=[[1,2,3,4,5,6,7,8]]"])
    assert code == 1
    assert "Unknown input" in json.loads(out)["error"]


def test_run_fallback_with_fake_driver(capsys, tiny_model, monkeypatch):
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    runtime = make_runtime(eps, ort=FakeOrt(eps=eps, fail_eps=["QNNExecutionProvider"]))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    monkeypatch.setattr(cli, "_load_driver", lambda: driver)
    code, out, err = _run(capsys, ["run", tiny_model, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["provider"]["id"] == "cpu"
    assert payload["attempts"][0]["provider_id"] == "qnn" and not payload["attempts"][0]["success"]
    assert payload["attempts"][1]["provider_id"] == "cpu" and payload["attempts"][1]["success"]


def test_run_fallback_text_reports_attempts(capsys, tiny_model, monkeypatch):
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    runtime = make_runtime(eps, ort=FakeOrt(eps=eps, fail_eps=["QNNExecutionProvider"]))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    monkeypatch.setattr(cli, "_load_driver", lambda: driver)
    code, out, err = _run(capsys, ["run", tiny_model])
    assert code == 0
    assert "Provider: cpu" in out
    assert "Selection attempts:" in out
    assert "failed qnn" in out
    assert "used cpu" in out


def test_run_no_fallback_error_with_fake_driver(capsys, tiny_model, monkeypatch):
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    runtime = make_runtime(eps, ort=FakeOrt(eps=eps, fail_eps=["QNNExecutionProvider"]))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    monkeypatch.setattr(cli, "_load_driver", lambda: driver)
    code, out, err = _run(capsys, ["run", tiny_model, "--no-fallback", "--json"])
    assert code == 1
    payload = json.loads(out)
    assert "Every candidate execution provider failed" in payload["error"]


def test_run_strict_npu_error_with_fake_driver(capsys, tiny_model, monkeypatch):
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    monkeypatch.setattr(cli, "_load_driver", lambda: driver)
    code, out, err = _run(capsys, ["run", tiny_model, "--strict-npu", "--json"])
    assert code == 1
    assert "No NPU execution provider" in json.loads(out)["error"]


# -- bench / tune / demo / tuning -------------------------------------------


def test_bench_json_cpu(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(
        capsys,
        ["bench", tiny_model, "--provider", "cpu", "--runs", "2", "--warmup", "1", "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert [r["provider_id"] for r in payload["results"]] == ["cpu"]
    result = payload["results"][0]
    assert result["mean_ms"] is not None and result["mean_ms"] > 0
    assert result["parity"]["ok"] is True
    assert result["error"] == ""


def test_bench_text_cpu(capsys, tiny_model):
    _require_ort()
    code, out, err = _run(capsys, ["bench", tiny_model, "--provider", "cpu", "--runs", "2", "--warmup", "1"])
    assert code == 0
    assert "Fastest verified provider: cpu" in out
    assert "vs CPU" in out


def test_bench_invalid_runs_errors(capsys, tiny_model):
    code, out, err = _run(capsys, ["bench", tiny_model, "--runs", "0", "--provider", "cpu"])
    assert code == 1
    assert "--runs must be at least 1" in err


def test_bench_unavailable_provider_errors(capsys, tiny_model, monkeypatch):
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    monkeypatch.setattr(cli, "_load_driver", lambda: driver)
    code, out, err = _run(capsys, ["bench", tiny_model, "--provider", "openvino", "--json"])
    assert code == 1
    payload = json.loads(out)
    assert "not available" in payload["error"]
    assert "onnxruntime-ep-openvino" in payload["error"]


def test_tune_json_cpu_writes_cache_and_run_uses_it(capsys, tiny_model, isolated_home):
    _require_ort()
    code, out, err = _run(
        capsys,
        ["tune", tiny_model, "--provider", "cpu", "--runs", "2", "--warmup", "1", "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["selected_provider_id"] == "cpu"
    assert payload["cache_written"] is True
    cache_file = isolated_home / "tuning.json"
    assert cache_file.is_file()
    assert Path(payload["cache_path"]) == cache_file

    code, out, err = _run(capsys, ["run", tiny_model, "--json"])
    assert code == 0
    run_payload = json.loads(out)
    assert run_payload["provider"]["id"] == "cpu"
    assert run_payload["tuned_provider_preference"] == "cpu"

    code, out, err = _run(capsys, ["tuning", "--json"])
    assert code == 0
    tuning_payload = json.loads(out)
    assert len(tuning_payload["entries"]) == 1

    code, out, err = _run(capsys, ["tuning", "--clear", "--json"])
    assert code == 0
    assert "cleared" in json.loads(out)
    assert not cache_file.exists()

    code, out, err = _run(capsys, ["tuning", "--json"])
    assert code == 0
    assert json.loads(out)["entries"] == {}


def test_tune_text_cpu(capsys, tiny_model, isolated_home):
    _require_ort()
    code, out, err = _run(capsys, ["tune", tiny_model, "--provider", "cpu", "--runs", "1", "--warmup", "0"])
    assert code == 0
    assert "Selected: cpu" in out
    assert "Saved tuning winner" in out


def test_tune_no_cache_write_flag(capsys, tiny_model, isolated_home):
    _require_ort()
    code, out, err = _run(
        capsys,
        ["tune", tiny_model, "--provider", "cpu", "--runs", "1", "--warmup", "0", "--no-cache-write", "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["cache_written"] is False
    assert not (isolated_home / "tuning.json").exists()


def test_tuning_empty_text(capsys):
    code, out, err = _run(capsys, ["tuning"])
    assert code == 0
    assert "No tuning entries" in out


def test_demo_json_cpu(capsys):
    _require_ort()
    code, out, err = _run(capsys, ["demo", "--provider", "cpu", "--runs", "1", "--warmup", "0", "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["results"][0]["provider_id"] == "cpu"
    assert "tiny_mlp" in payload["bundled_demo_model"]


def test_demo_text_cpu(capsys):
    _require_ort()
    code, out, err = _run(capsys, ["demo", "--provider", "cpu", "--runs", "1", "--warmup", "0"])
    assert code == 0
    assert "AnyNPU bundled demo" in out
    assert "cpu" in out
    assert "Next: anynpu doctor" in out


# -- train -------------------------------------------------------------------


def test_train_demo_json(capsys):
    _require_torch()
    code, out, err = _run(
        capsys,
        ["train", "--demo", "--device", "cpu", "--epochs", "2", "--steps", "2", "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["device_id"] == "cpu"
    assert payload["total_steps"] == 4
    assert payload["initial_loss"] is not None and payload["final_loss"] is not None
    assert 0.0 <= payload["val_accuracy"] <= 1.0


def test_train_demo_text(capsys):
    _require_torch()
    code, out, err = _run(capsys, ["train", "--demo", "--device", "cpu", "--epochs", "1", "--steps", "2"])
    assert code == 0
    assert "Training demo on cpu" in out
    assert "Demo result: cpu" in out


def test_train_report_text(capsys):
    code, out, err = _run(capsys, ["train"])
    assert code == 0
    assert "PyTorch" in out or "not installed" in out


def test_train_report_json(capsys):
    code, out, err = _run(capsys, ["train", "--json"])
    assert code == 0
    payload = json.loads(out)
    assert "torch_available" in payload


def test_train_script_via_cli(capsys, tmp_path):
    _require_torch()
    script = tmp_path / "job.py"
    script.write_text(
        "import os, sys\n"
        "import anynpu.training as t\n"
        "print('SCRIPT_DEVICE=' + str(t.torch_device()))\n"
        "print('SCRIPT_ARGS=' + '|'.join(sys.argv[1:]))\n"
    )
    code, out, err = _run(capsys, ["train", "--device", "cpu", str(script), "--lr", "0.1", "--flag"])
    assert code == 0
    assert "AnyNPU training device: cpu" in out
    assert "SCRIPT_DEVICE=cpu" in out
    assert "SCRIPT_ARGS=--lr|0.1|--flag" in out


def test_train_script_nonzero_exit_code(capsys, tmp_path):
    _require_torch()
    script = tmp_path / "job.py"
    script.write_text("import sys\nsys.exit(5)\n")
    code, out, err = _run(capsys, ["train", "--device", "cpu", str(script)])
    assert code == 5
    assert "exit code 5" in out


def test_train_missing_script_errors(capsys, tmp_path):
    _require_torch()
    code, out, err = _run(capsys, ["train", "--device", "cpu", str(tmp_path / "missing.py")])
    assert code == 1
    assert "Training script not found" in err


def test_train_demo_autotune_json_reports_search(capsys):
    _require_torch()
    code, out, err = _run(
        capsys,
        [
            "train",
            "--demo",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--steps",
            "1",
            "--batch-size",
            "64",
            "--trials",
            "100",
            "--trial-steps",
            "1",
            "--finalist-steps",
            "1",
            "--json",
        ],
    )
    assert code == 0
    payload = json.loads(out)
    autotune = payload["autotune"]
    assert autotune["trials_requested"] == 100
    assert 1 <= autotune["trials_evaluated"] <= 100
    assert autotune["speedup_vs_baseline"] is not None
    assert autotune["bottleneck"]
    assert autotune["diagnosis"]
    assert payload["policy"]["effective_batch_size"] == 64
    assert payload["policy_source"] in ("baseline", "search")
    assert payload["policy_label"] == payload["policy"]["label"]


def test_train_demo_save_and_reuse_policy_and_report(capsys, tmp_path):
    _require_torch()
    policy_file = tmp_path / "policy.json"
    report_file = tmp_path / "search.json"
    code, out, err = _run(
        capsys,
        [
            "train",
            "--demo",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--steps",
            "1",
            "--batch-size",
            "32",
            "--trials",
            "4",
            "--trial-steps",
            "1",
            "--finalist-steps",
            "1",
            "--save-policy",
            str(policy_file),
            "--search-report",
            str(report_file),
            "--json",
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["saved_policy"] == str(policy_file)
    assert payload["search_report"] == str(report_file)
    assert policy_file.is_file() and report_file.is_file()
    saved = json.loads(policy_file.read_text(encoding="utf-8"))
    assert saved["format"] == "anynpu-training-policy-v1"
    assert saved["policy"]["effective_batch_size"] == 32
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["format"] == "anynpu-training-search-report-v1"
    assert report["autotune"]["trials_requested"] == 4
    assert len(report["autotune"]["results"]) == report["autotune"]["trials_evaluated"]

    code, out, err = _run(
        capsys,
        [
            "train",
            "--demo",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--steps",
            "1",
            "--batch-size",
            "32",
            "--policy",
            str(policy_file),
            "--json",
        ],
    )
    assert code == 0
    reused = json.loads(out)
    assert reused["policy_source"] == "saved"
    assert reused["policy_label"] == payload["policy_label"]
    assert reused["autotune"]["trials_requested"] == 0

    code, out, err = _run(
        capsys,
        [
            "train",
            "--demo",
            "--device",
            "cpu",
            "--batch-size",
            "32",
            "--policy",
            str(policy_file),
            "--trials",
            "2",
        ],
    )
    assert code == 1
    assert "not both" in err

    code, out, err = _run(
        capsys,
        [
            "train",
            "--demo",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--steps",
            "1",
            "--batch-size",
            "16",
            "--policy",
            str(policy_file),
        ],
    )
    assert code == 1
    assert "batch size" in err


def test_train_demo_autotune_text(capsys):
    _require_torch()
    code, out, err = _run(
        capsys,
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
            "6",
            "--trial-steps",
            "1",
            "--finalist-steps",
            "1",
        ],
    )
    assert code == 0
    assert "Training demo on cpu" in out
    assert "Autotuning training acceleration" in out
    assert "Acceleration policy:" in out
    assert "bottleneck" in out
    assert "Demo result: cpu" in out


def test_train_report_json_includes_acceleration(capsys):
    _require_torch()
    code, out, err = _run(capsys, ["train", "--json", "--device", "cpu"])
    assert code == 0
    payload = json.loads(out)
    assert payload["torch_available"] is True
    assert payload["acceleration"]["device_type"] == "cpu"
    assert "fp32" in payload["acceleration"]["precision_options"]
    assert "supports_fused_optimizer" in payload["acceleration"]


def test_train_report_text_includes_acceleration(capsys):
    _require_torch()
    code, out, err = _run(capsys, ["train", "--device", "cpu"])
    assert code == 0
    assert "Acceleration (cpu)" in out
    assert "--trials 100" in out
