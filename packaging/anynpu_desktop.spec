# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the AnyNPU desktop console.

Builds a self-contained desktop app for the current platform:

* macOS: ``AnyNPU Console.app`` (windowed, then packaged into a DMG by
  ``scripts/build_desktop.py``),
* Windows: single-file ``AnyNPU-Console.exe`` (windowed),
* Linux: single-file ``anynpu-console`` executable (console + optional window).

The bundle includes the AnyNPU package, its web assets, the committed
benchmark JSON files and the native Rust ``anynpu-llm`` library when it has
been built under ``rust/target/release``. Torch/transformers are excluded to
keep the download small; install the Python package with ``anynpu[hf]`` for
the PyTorch accelerator backend.
"""

import re
import sys
from pathlib import Path

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
SRC_DIR = REPO_ROOT / "src"

INIT_TEXT = (SRC_DIR / "anynpu" / "__init__.py").read_text(encoding="utf-8")
VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', INIT_TEXT).group(1)

LIB_NAMES = {
    "darwin": "libanynpu_python.dylib",
    "linux": "libanynpu_python.so",
    "win32": "anynpu_python.dll",
}

datas = [
    (str(SRC_DIR / "anynpu" / "web_assets"), "anynpu/web_assets"),
    (str(REPO_ROOT / "benchmarks" / "smollm-135m-t4-colab.json"), "anynpu/web_benchmarks"),
    (str(REPO_ROOT / "benchmarks" / "smollm-135m-m1-cpu.json"), "anynpu/web_benchmarks"),
]

native_name = LIB_NAMES.get(sys.platform)
if native_name:
    native_path = REPO_ROOT / "rust" / "target" / "release" / native_name
    if native_path.is_file():
        datas.append((str(native_path), "anynpu"))

excludes = [
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "onnxruntime",
    "onnx",
    "sklearn",
    "scipy",
    "matplotlib",
    "pandas",
    "pytest",
    "IPython",
]

a = Analysis(
    [str(SPEC_DIR / "launcher.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=["anynpu.desktop", "anynpu.web"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=None)

if sys.platform == "darwin":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="AnyNPU Console",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="AnyNPU Console",
    )
    app = BUNDLE(
        coll,
        name="AnyNPU Console.app",
        icon=None,
        bundle_identifier="dev.anynpu.console",
        info_plist={
            "CFBundleDisplayName": "AnyNPU Console",
            "CFBundleName": "AnyNPU Console",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
elif sys.platform == "win32":
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="AnyNPU-Console",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="anynpu-console",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
