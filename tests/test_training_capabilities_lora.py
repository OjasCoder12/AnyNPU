"""Training capability verification, separation and LoRA/QLoRA adapters."""

from __future__ import annotations

import json

import pytest

from anynpu.errors import TrainingError
from anynpu.training_engine import (
    AcceleratedTrainer,
    TrainingTask,
    heuristic_policy,
    make_adamw_optimizer,
    probe_device_profile,
    probe_training_capabilities,
)


def _require_torch():
    return pytest.importorskip("torch")


def test_training_capabilities_probe_reports_verified_separate_declarations():
    _require_torch()
    caps = probe_training_capabilities("cpu")
    data = caps.to_dict()
    assert data["device_type"] == "cpu"
    assert data["inference_capable"] is True
    assert data["gradient_support_verified"] is True
    assert data["optimizer_support_verified"] is True
    assert data["training_mode"] == "cpu_training"
    assert data["accelerator_training"] is False
    assert "default" in data["optimizer_modes"]
    assert data["supports_lora"] is True
    assert data["supports_qlora"] is True
    assert data["lora_status"] == "implemented_and_verified"
    if data["mixed_precision_verified"]:
        assert data["mixed_precision_dtype"] in ("bf16", "fp16")
        assert "autocast" in data["mixed_precision_detail"]
    else:
        assert data["mixed_precision_dtype"] is None
        assert "probe failed" in data["mixed_precision_detail"] or "no reduced" in data["mixed_precision_detail"]
    joined = " ".join(data["notes"])
    assert "declared separately" in joined
    assert "train-head" in joined
    with pytest.raises(TrainingError):
        probe_training_capabilities("not-a-device")


def test_cli_train_report_includes_separate_training_capabilities(capsys):
    _require_torch()
    from anynpu.cli import main

    code = main(["train", "--json", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["torch_available"] is True
    assert "acceleration" in payload
    caps = payload["training_capabilities"]
    assert caps["device_type"] == "cpu"
    assert caps["gradient_support_verified"] is True
    assert caps["training_mode"] == "cpu_training"
    assert caps["supports_lora"] is True

    code = main(["train", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Training capabilities (cpu):" in out
    assert "gradients=verified" in out
    assert "declarations are separate" in out


# -- LoRA / NF4 / QLoRA --------------------------------------------------------


def _toy_model(torch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8)
            self.v_proj = torch.nn.Linear(8, 8)
            self.head = torch.nn.Linear(8, 2)

        def forward(self, x):
            h = torch.relu(self.q_proj(x))
            h = h + self.v_proj(x)
            return self.head(h)

    torch.manual_seed(0)
    return Toy()


def test_lora_config_validation_and_injection():
    torch = _require_torch()
    from anynpu.lora import LoRAConfig, LoRALinear, inject_lora, lora_parameters

    with pytest.raises(ValueError):
        LoRAConfig(r=0)
    with pytest.raises(ValueError):
        LoRAConfig(alpha=0)
    with pytest.raises(ValueError):
        LoRAConfig(dropout=1.0)

    model = _toy_model(torch)
    x = torch.randn(4, 8)
    with torch.no_grad():
        baseline = model(x).clone()
    config = LoRAConfig(r=4, alpha=8.0, target_modules=("q_proj", "v_proj"))
    inject_lora(model, config)
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert isinstance(model.head, torch.nn.Linear)
    assert len(model.anynpu_lora_replaced) == 2
    # Adapter is identity at initialization (B=0).
    with torch.no_grad():
        adapted = model(x)
    assert torch.allclose(baseline, adapted, atol=1e-5)
    base_params = [p for p in model.q_proj.base_layer.parameters()]
    assert all(not p.requires_grad for p in base_params)
    assert len(lora_parameters(model)) == 4
    assert model.q_proj.merged_weight().shape == (8, 8)
    with pytest.raises(TrainingError):
        inject_lora(torch.nn.Linear(2, 2), config)
    with pytest.raises(TrainingError):
        inject_lora(_toy_model(torch), LoRAConfig(target_modules=("does_not_exist",)))


def test_lora_gradients_merge_and_adapter_persistence(tmp_path):
    torch = _require_torch()
    from anynpu.lora import (
        LoRAConfig,
        inject_lora,
        load_lora_adapter,
        merge_lora,
        save_lora_adapter,
    )

    config = LoRAConfig(r=4, alpha=8.0, target_modules=("q_proj", "v_proj"))
    model = inject_lora(_toy_model(torch), config)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.05
    )
    x = torch.randn(4, 8)
    target = torch.randint(0, 2, (4,))
    loss = torch.nn.functional.cross_entropy(model(x), target)
    loss.backward()
    assert model.q_proj.base_layer.weight.grad is None
    assert model.q_proj.lora_A.grad is not None
    assert model.q_proj.lora_B.grad is not None
    optimizer.step()
    optimizer.zero_grad()
    with torch.no_grad():
        adapted = model(x).clone()
    adapter_path = save_lora_adapter(tmp_path / "adapter.pt", model, config, {"step": 1})
    assert adapter_path.is_file()

    fresh = inject_lora(_toy_model(torch), config)
    info = load_lora_adapter(adapter_path, fresh)
    assert info["metadata"] == {"step": 1}
    with torch.no_grad():
        reloaded = fresh(x)
    assert torch.allclose(adapted, reloaded, atol=1e-6)

    merged_model = merge_lora(fresh)
    assert isinstance(merged_model.q_proj, torch.nn.Linear)
    with torch.no_grad():
        merged = merged_model(x)
    assert torch.allclose(adapted, merged, atol=1e-5)

    with pytest.raises(TrainingError):
        load_lora_adapter(tmp_path / "missing.pt", fresh)
    bad = tmp_path / "bad.pt"
    torch.save({"format": "wrong"}, bad)
    with pytest.raises(TrainingError):
        load_lora_adapter(bad, fresh)


def test_lora_trains_with_accelerated_trainer_and_freezes_base():
    torch = _require_torch()
    from anynpu.lora import LoRAConfig, inject_lora, lora_parameters

    config = LoRAConfig(r=4, alpha=8.0, target_modules=("q_proj", "v_proj"))

    def make_model():
        return inject_lora(_toy_model(torch), config)

    def make_optimizer(model, policy):
        return make_adamw_optimizer(
            lora_parameters(model), policy, lr=0.05, strict=True, torch_module=torch
        )

    generator = torch.Generator().manual_seed(5)
    data_x = torch.randn(64, 8, generator=generator)
    data_y = (data_x[:, 0] + data_x[:, 1] > 0).long()

    def make_batches(micro, seed):
        for start in range(0, 64, micro):
            yield data_x[start : start + micro], data_y[start : start + micro]

    task = TrainingTask(
        make_model=make_model,
        make_optimizer=make_optimizer,
        loss_fn=torch.nn.CrossEntropyLoss(),
        make_batches=make_batches,
        effective_batch_size=8,
        name="lora-toy",
    )
    profile = probe_device_profile("cpu", torch)
    policy = heuristic_policy(profile, 8)
    trainer = AcceleratedTrainer.from_task(task, "cpu", policy, seed=1, strict=True, torch_module=torch)
    base_before = trainer.model.q_proj.base_layer.weight.detach().clone()
    metrics = trainer.train_steps(12)
    assert metrics["last_loss"] < metrics["first_loss"]
    assert torch.allclose(base_before, trainer.model.q_proj.base_layer.weight, atol=1e-7)


def test_nf4_quantization_and_qlora_adapter():
    torch = _require_torch()
    from anynpu.lora import (
        NF4_CODEBOOK,
        LoRAConfig,
        QLoRALinear,
        inject_qlora,
        nf4_quantize,
    )

    # Exact reconstruction of codebook-scaled values.
    codebook = torch.tensor(NF4_CODEBOOK)
    codes = torch.arange(16).repeat(4)  # 64 values = one block
    values = (codebook[codes].reshape(2, 32) * 0.5).contiguous()
    quantized = nf4_quantize(values, block_size=32)
    reconstructed = quantized.dequantize()
    assert reconstructed.shape == values.shape
    assert torch.allclose(reconstructed, values, atol=1e-5)

    torch.manual_seed(2)
    matrix = torch.randn(96, 128)
    weight = nf4_quantize(matrix, block_size=64)
    restored = weight.dequantize()
    rmse = float(torch.sqrt(torch.mean((matrix - restored) ** 2)).item())
    baseline_rmse = float(torch.sqrt(torch.mean(matrix**2)).item())
    assert rmse / baseline_rmse < 0.15
    assert weight.storage_bytes() < weight.f32_bytes()

    config = LoRAConfig(r=8, alpha=16.0, target_modules=("*",))
    model = _toy_model(torch)
    inject_qlora(model, config, target_modules=("*",), block_size=64)
    assert isinstance(model.q_proj, QLoRALinear)
    assert isinstance(model.head, QLoRALinear)
    large = torch.nn.Linear(128, 128)
    large_qlora = QLoRALinear(large, LoRAConfig(r=8, alpha=16.0), block_size=64)
    assert large_qlora.storage_bytes() < large_qlora.base_f32_bytes()
    # Only LoRA parameters are trainable; base is stored as buffers.
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    buffer_names = [name for name, _ in model.named_buffers()]
    assert any("codes" in name for name in buffer_names)

    x = torch.randn(4, 8)
    target = torch.randint(0, 2, (4,))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05)
    loss_values = []
    for _ in range(8):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), target)
        loss.backward()
        assert model.q_proj.lora_A.grad is not None
        optimizer.step()
        loss_values.append(float(loss.item()))
    assert loss_values[-1] < loss_values[0]
