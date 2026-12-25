#!/usr/bin/env python3
"""Run an ONNX model with AnyNPU's automatic NPU selection and fallback.

Usage:
    python examples/run_model.py path/to/model.onnx [input.npy]
    python examples/run_model.py --demo

With --demo the bundled tiny MLP is used with random inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from anynpu import NPUDriver
from anynpu.feeds import build_feeds
from anynpu.utils import tiny_model_path


def main(argv: list[str]) -> int:
    driver = NPUDriver()
    npu_text = ", ".join(f"{d.name} [{d.confidence}]" for d in driver.hardware.npus) or "none detected"
    print(f"NPUs detected: {npu_text}")

    if not argv or argv[0] == "--demo":
        model = str(tiny_model_path())
        raw_args: list[str] = []
    else:
        model = argv[0]
        raw_args = argv[1:]

    bundle = driver.create_session(model, mode="latency")
    print(
        f"Running on {bundle.provider_id} ({bundle.provider_name}, tier={bundle.tier}, "
        f"EPs={', '.join(bundle.ep_used)})"
    )
    for attempt in bundle.attempts:
        if not attempt.success:
            print(f"  fallback note: {attempt.provider_id} failed: {attempt.error[:160]}")

    input_args: list[str] = []
    if len(raw_args) == 1 and len(bundle.inputs) == 1 and "=" not in raw_args[0]:
        # Convenience: a bare file path is bound to the model's only input.
        input_args.append(f"{bundle.inputs[0].name}=@{Path(raw_args[0]).resolve()}")
    else:
        input_args.extend(raw_args)

    feeds, generated = build_feeds(bundle, input_args)
    if generated:
        print(f"Synthetic random inputs generated for: {', '.join(generated)}")
    outputs = bundle.run(feeds)
    for meta, value in zip(bundle.outputs, outputs):
        print(f"{meta.name}: shape={value.shape} dtype={value.dtype} preview={value.reshape(-1)[:6]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
