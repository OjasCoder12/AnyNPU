"""Adaptive Training Engine: profiling, policy search, diagnosis and execution."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from anynpu.errors import TrainingError
from anynpu.training_engine import (
    AcceleratedTrainer,
    DeviceProfile,
    TrainingPolicy,
    TrainingTask,
    autotune_training,
    baseline_policy,
    generate_candidates,
    heuristic_policy,
    load_policy,
    make_adamw_optimizer,
    probe_device_profile,
    save_policy,
    validate_policy,
)


def _require_torch():
    return pytest.importorskip("torch")


def _cpu_profile(**overrides):
    base = DeviceProfile(
        device_id="cpu",
        device_type="cpu",
        name="CPU (test)",
        backend="torch_cpu",
        kind="cpu",
        torch_version="2.0.0",
        accelerator=False,
        precision_options=("fp32", "bf16"),
        supports_bf16=True,
        supports_fp16=False,
        supports_tf32=False,
        supports_fused_optimizer=True,
        supports_optimizer_foreach=True,
        supports_mkldnn_control=True,
        supports_channels_last=True,
        supports_compile=True,
        supports_grad_scaler=False,
        supports_pin_memory=False,
        logical_cores=8,
        physical_cores=4,
        cpu_threads=4,
    )
    return replace(base, **overrides) if overrides else base


def _cuda_profile(**overrides):
    base = DeviceProfile(
        device_id="cuda:0",
        device_type="cuda",
        name="GPU (test)",
        backend="torch_cuda",
        kind="gpu",
        torch_version="2.0.0",
        accelerator=True,
        precision_options=("fp32", "bf16", "fp16"),
        supports_bf16=True,
        supports_fp16=True,
        supports_tf32=True,
        supports_fused_optimizer=True,
        supports_optimizer_foreach=True,
        supports_mkldnn_control=False,
        supports_channels_last=True,
        supports_compile=True,
        supports_grad_scaler=True,
        supports_pin_memory=True,
        logical_cores=16,
        physical_cores=8,
        cpu_threads=8,
    )
    return replace(base, **overrides) if overrides else base


# -- profiling and candidate generation (no torch needed) -------------------


def test_generate_candidates_cpu_respects_trials_and_batch():
    profile = _cpu_profile()
    policies, space = generate_candidates(profile, 64, trials=100, seed=3)
    assert len(policies) == 100
    assert space >= 100
    assert replace(policies[0], source="heuristic") == heuristic_policy(profile, 64)
    assert len({p.label for p in policies}) == 100
    assert all(p.effective_batch_size == 64 for p in policies)
    assert all(p.precision in profile.precision_options for p in policies)
    assert all(p.device_type == "cpu" for p in policies)
    assert {p.threads for p in policies} >= {1, 2, 4, 8}


def test_generate_candidates_cuda_includes_mixed_precision_and_tf32():
    profile = _cuda_profile()
    policies, space = generate_candidates(
        profile, 32, trials=10000, supports_channels_last=True, allow_compile=True
    )
    assert len(policies) == space
    assert len({p.label for p in policies}) == len(policies)
    assert all(p.effective_batch_size == 32 for p in policies)
    assert {p.precision for p in policies} == {"fp32", "bf16", "fp16"}
    assert any(p.allow_tf32 for p in policies)
    assert any(p.fp16_reduced_precision_reduction for p in policies)
    assert any(p.channels_last for p in policies)
    assert any(p.compile for p in policies)
    assert any(p.optimizer_mode == "fused" for p in policies)


def test_generate_candidates_precision_filter_and_limit():
    profile = _cpu_profile(precision_options=("fp32", "bf16"))
    policies, space = generate_candidates(profile, 16, trials=500, allowed_precisions=["bf16"])
    assert space > 0
    assert len(policies) == space
    assert all(p.precision == "bf16" for p in policies)
    with pytest.raises(TrainingError):
        generate_candidates(profile, 16, trials=4, allowed_precisions=["fp16"])
    assert generate_candidates(profile, 16, trials=0) == ([], 0)


def test_baseline_and_heuristic_policies():
    profile = _cpu_profile()
    base = baseline_policy(profile, 64)
    assert base.precision == "fp32" and base.optimizer_mode == "default"
    assert base.micro_batch_size == 64 and base.grad_accum_steps == 1

    heur = heuristic_policy(profile, 64, supports_channels_last=True)
    assert heur.precision == "fp32"
    assert heur.optimizer_mode == "fused"
    assert heur.threads == 4
    assert heur.mkldnn is True
    assert heur.channels_last is True

    cuda = heuristic_policy(_cuda_profile(), 32)
    assert cuda.precision == "bf16"
    assert cuda.allow_tf32 is True
    assert cuda.fp16_reduced_precision_reduction is True


# -- policy persistence and validation --------------------------------------


def test_policy_save_load_and_validation(tmp_path):
    profile = _cpu_profile()
    policy = TrainingPolicy(
        device_id="cpu",
        device_type="cpu",
        precision="bf16",
        micro_batch_size=16,
        grad_accum_steps=4,
        threads=2,
        optimizer_mode="fused",
        mkldnn=False,
        source="search",
    )
    target = tmp_path / "policy.json"
    saved = save_policy(target, policy)
    assert saved == target
    loaded = load_policy(target)
    assert loaded == policy
    assert loaded.effective_batch_size == 64
    validate_policy(loaded, profile, effective_batch_size=64)

    with pytest.raises(TrainingError):
        validate_policy(loaded, profile, effective_batch_size=32)
    with pytest.raises(TrainingError):
        validate_policy(replace(loaded, precision="fp16"), profile)
    with pytest.raises(TrainingError):
        validate_policy(replace(loaded, device_type="cuda"), profile)

    target.write_text(json.dumps({"format": "other", "policy": {}}), encoding="utf-8")
    with pytest.raises(TrainingError):
        load_policy(target)
    with pytest.raises(TrainingError):
        load_policy(tmp_path / "missing.json")


# -- real PyTorch execution --------------------------------------------------


def _xor_task(batch_size=64, hidden=16):
    torch = _require_torch()
    import torch.nn as nn

    rng = torch.Generator().manual_seed(11)
    data_x = torch.randn(256, 2, generator=rng)
    data_y = ((data_x[:, 0] > 0) ^ (data_x[:, 1] > 0)).long()

    def make_batches(micro, seed):
        micro = int(micro)
        pool = ((max(1024, micro * 16) + micro - 1) // micro) * micro
        gen = torch.Generator().manual_seed(int(seed) + 123)
        order = torch.randint(0, data_x.shape[0], (pool,), generator=gen)
        for start in range(0, pool, micro):
            idx = order[start : start + micro]
            yield data_x[idx], data_y[idx]

    def make_optimizer(model, policy):
        return make_adamw_optimizer(model, policy, lr=3e-3, strict=True, torch_module=torch)

    return TrainingTask(
        make_model=lambda: nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 2)),
        make_optimizer=make_optimizer,
        loss_fn=nn.CrossEntropyLoss(),
        make_batches=make_batches,
        effective_batch_size=batch_size,
        name="test-xor",
    )


def test_probe_device_profile_real_cpu():
    torch = _require_torch()
    profile = probe_device_profile("cpu", torch)
    assert profile.device_type == "cpu"
    assert profile.device_id == "cpu"
    assert "fp32" in profile.precision_options and "bf16" in profile.precision_options
    assert profile.logical_cores >= 1 and profile.physical_cores >= 1
    assert profile.cpu_threads >= 1
    data = profile.to_dict()
    assert data["device_type"] == "cpu"


def test_autotune_training_on_real_cpu_restores_runtime_and_diagnoses():
    torch = _require_torch()
    task = _xor_task(batch_size=32)
    before_threads = torch.get_num_threads()
    report = autotune_training(
        task,
        "cpu",
        trials=24,
        trial_steps=1,
        warmup_steps=0,
        finalist_steps=2,
        top_k=3,
        seed=5,
        torch_module=torch,
    )
    assert torch.get_num_threads() == before_threads
    assert report.trials_requested == 24
    assert report.trials_evaluated == 24
    assert len(report.results) == 24
    assert report.baseline.status == "ok"
    assert report.best.policy.effective_batch_size == 32
    assert report.speedup_vs_baseline >= 1.0
    assert report.candidate_space_size >= 24
    assert report.finalist_count >= 1
    assert report.failed_trials == 0
    assert report.diagnosis.bottleneck
    data = report.to_dict(include_results=True)
    assert data["trials_evaluated"] == 24
    assert "results" in data and "diagnosis" in data and "best" in data
    assert len(data["top_results"]) <= 8


def test_autotune_training_trials_budget_and_errors():
    _require_torch()
    task = _xor_task(batch_size=16)
    report = autotune_training(
        task, "cpu", trials=10, trial_steps=1, warmup_steps=0, finalist_steps=1, time_budget_s=1e-9
    )
    assert report.budget_exhausted is True
    assert report.trials_evaluated == 0
    assert any("time budget" in note for note in report.notes)
    with pytest.raises(TrainingError):
        autotune_training(task, "cpu", trials=0)
    with pytest.raises(TrainingError):
        autotune_training(task, "cpu", trials=2, trial_steps=0)
    with pytest.raises(TrainingError):
        autotune_training(task, "cpu", trials=2, time_budget_s=0)


def test_gradient_accumulation_matches_full_batch():
    torch = _require_torch()
    task = _xor_task(batch_size=8, hidden=8)
    full = TrainingPolicy(
        device_id="cpu", device_type="cpu", precision="fp32", micro_batch_size=8, grad_accum_steps=1
    )
    accum = TrainingPolicy(
        device_id="cpu", device_type="cpu", precision="fp32", micro_batch_size=4, grad_accum_steps=2
    )
    trainer_full = AcceleratedTrainer.from_task(task, "cpu", full, seed=3, strict=True, torch_module=torch)
    trainer_accum = AcceleratedTrainer.from_task(task, "cpu", accum, seed=3, strict=True, torch_module=torch)
    loss_full = trainer_full.step_once()
    loss_accum = trainer_accum.step_once()
    assert loss_full == pytest.approx(loss_accum, rel=1e-6, abs=1e-7)
    for (name, p_full), (_, p_accum) in zip(
        trainer_full.model.named_parameters(), trainer_accum.model.named_parameters()
    ):
        assert torch.allclose(p_full, p_accum, atol=1e-6, rtol=1e-5), name
    assert trainer_full.steps_done == trainer_accum.steps_done == 1
    assert trainer_full.samples_done == trainer_accum.samples_done == 8


def test_trainer_checkpoint_resume_and_metrics(tmp_path):
    torch = _require_torch()
    task = _xor_task(batch_size=16)
    policy = heuristic_policy(probe_device_profile("cpu", torch), 16)
    trainer = AcceleratedTrainer.from_task(task, "cpu", policy, seed=4, strict=True, torch_module=torch)
    metrics = trainer.train_steps(2)
    assert metrics["steps"] == 2
    assert metrics["samples"] == 32
    assert metrics["elapsed_s"] >= 0
    assert set(metrics) >= {"mean_loss", "first_loss", "last_loss", "samples_per_s"}
    checkpoint = trainer.save_checkpoint(tmp_path / "state.pt", epoch=1, extra={"tag": "x"})
    assert checkpoint.is_file()

    trainer.train_steps(2)
    assert trainer.steps_done == 4

    resumed = AcceleratedTrainer.from_task(task, "cpu", policy, seed=4, strict=True, torch_module=torch)
    info = resumed.load_checkpoint(checkpoint)
    assert info["epoch"] == 1
    assert info["extra"] == {"tag": "x"}
    assert resumed.steps_done == 2
    assert resumed.samples_done == 32
    resumed.train_steps(2)
    assert resumed.steps_done == 4
    for (_, p_orig), (_, p_resumed) in zip(trainer.model.named_parameters(), resumed.model.named_parameters()):
        assert torch.allclose(p_orig, p_resumed, atol=1e-6)

    with pytest.raises(TrainingError):
        resumed.load_checkpoint(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    torch.save({"format": "nope"}, bad)
    with pytest.raises(TrainingError):
        resumed.load_checkpoint(bad)


def test_make_adamw_optimizer_strict_failure_and_fallback():
    torch = _require_torch()
    from types import SimpleNamespace

    class _FakeAdamW:
        def __init__(self, params, **kwargs):
            if "fused" in kwargs:
                raise RuntimeError("fused unsupported")
            self.kwargs = kwargs

    fake_torch = SimpleNamespace(optim=SimpleNamespace(AdamW=_FakeAdamW))
    policy = TrainingPolicy(device_id="cpu", device_type="cpu", optimizer_mode="fused")
    with pytest.raises(TrainingError):
        make_adamw_optimizer([1], policy, lr=1e-2, strict=True, torch_module=fake_torch)
    fallback = make_adamw_optimizer([1], policy, lr=1e-2, strict=False, torch_module=fake_torch)
    assert "fused" not in fallback.kwargs and "foreach" not in fallback.kwargs

    model = torch.nn.Linear(2, 2)
    real = make_adamw_optimizer(model, policy, lr=1e-2, torch_module=torch)
    assert isinstance(real, torch.optim.AdamW)
