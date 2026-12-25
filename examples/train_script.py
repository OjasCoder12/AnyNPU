#!/usr/bin/env python3
"""Example PyTorch training script that lets AnyNPU pick the accelerator.

Run it through AnyNPU so the best training device is selected and exported:

    anynpu train examples/train_script.py --max-steps 200

Or force a device:

    anynpu train --device cpu examples/train_script.py --max-steps 50

The script only uses standard PyTorch plus one AnyNPU call: ``torch_device()``.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

import anynpu.training as at


def build_model(hidden: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(2, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AnyNPU training bridge example")
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    device = at.torch_device()  # honours ANYNPU_TRAINING_DEVICE exported by `anynpu train`
    torch.manual_seed(args.seed)
    print(f"torch {torch.__version__} | training on {device} ({device.type})", flush=True)

    # Non-linear 2-D XOR problem: a small MLP should get well above chance.
    n = 1024
    x = torch.rand(n, 2) * 4.0 - 2.0
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).long()

    model = build_model(args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    x = x.to(device)
    y = y.to(device)
    started = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        idx = torch.randint(0, n, (args.batch_size,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        optimizer.step()
        if step == 1 or step % 30 == 0 or step == args.max_steps:
            print(f"step {step:>4}/{args.max_steps}  loss {float(loss.detach().cpu()):.4f}")

    model.eval()
    with torch.no_grad():
        accuracy = float((model(x).argmax(dim=1) == y).float().mean().cpu())
    elapsed = time.perf_counter() - started
    print(
        f"done: accuracy {accuracy * 100:.1f}% | {args.max_steps * args.batch_size} samples "
        f"in {elapsed:.2f}s on {device}"
    )


if __name__ == "__main__":
    main()
