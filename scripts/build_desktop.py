#!/usr/bin/env python3
"""Build the AnyNPU desktop console artifact for the current platform.

Requires PyInstaller in the active Python environment::

    python -m pip install pyinstaller
    python scripts/build_desktop.py

Outputs under ``dist/``:

* macOS: ``AnyNPU-Console-<version>-macOS-<arch>.dmg`` containing
  ``AnyNPU Console.app`` and an Applications shortcut,
* Windows: ``AnyNPU-Console-<version>-windows-<arch>.exe``,
* Linux: ``AnyNPU-Console-<version>-linux-<arch>.tar.gz`` containing the
  standalone ``anynpu-console`` executable and a ``.desktop`` launcher.

PyInstaller does not cross-compile: run this script on each target OS (the
GitHub Actions workflow ``desktop.yml`` does macOS, Windows and Linux).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "packaging" / "anynpu_desktop.spec"
DIST_DIR = REPO_ROOT / "dist"
BUILD_DIR = REPO_ROOT / "build" / "desktop"


def read_version() -> str:
    text = (REPO_ROOT / "src" / "anynpu" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("Could not find __version__ in src/anynpu/__init__.py")
    return match.group(1)


def arch_label() -> str:
    machine = platform.machine().lower()
    mapping = {
        "arm64": "arm64",
        "aarch64": "arm64",
        "x86_64": "x86_64",
        "amd64": "x86_64",
    }
    return mapping.get(machine, machine or "unknown")


def ensure_pyinstaller() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--version"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            "PyInstaller is not installed in this Python environment.\n"
            "Install it with: python -m pip install pyinstaller"
        )
    print(f"using PyInstaller {result.stdout.strip()}", flush=True)


def native_library() -> Path | None:
    names = {
        "darwin": "libanynpu_python.dylib",
        "linux": "libanynpu_python.so",
        "win32": "anynpu_python.dll",
    }
    name = names.get(sys.platform)
    if not name:
        return None
    path = REPO_ROOT / "rust" / "target" / "release" / name
    return path if path.is_file() else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_pyinstaller() -> None:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        str(SPEC_PATH),
    ]
    env = os.environ.copy()
    env.setdefault("PYINSTALLER_CONFIG_DIR", str(BUILD_DIR / "pyinstaller-cache"))
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)


def build_macos(version: str) -> list[Path]:
    app_path = DIST_DIR / "AnyNPU Console.app"
    if not app_path.is_dir():
        raise SystemExit(f"Expected app bundle not found: {app_path}")
    stage = BUILD_DIR / "dmg-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copytree(app_path, stage / app_path.name, symlinks=True)
    try:
        os.symlink("/Applications", stage / "Applications")
    except OSError:
        pass
    dmg_name = f"AnyNPU-Console-{version}-macOS-{arch_label()}.dmg"
    dmg_path = DIST_DIR / dmg_name
    if dmg_path.exists():
        dmg_path.unlink()
    cmd = [
        "/usr/bin/hdiutil",
        "create",
        "-volname",
        "AnyNPU Console",
        "-srcfolder",
        str(stage),
        "-ov",
        "-format",
        "UDZO",
        str(dmg_path),
    ]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run(["/usr/bin/hdiutil", "verify", str(dmg_path)], check=True)
    return [dmg_path]


def build_windows(version: str) -> list[Path]:
    exe_path = DIST_DIR / "AnyNPU-Console.exe"
    if not exe_path.is_file():
        raise SystemExit(f"Expected executable not found: {exe_path}")
    target = DIST_DIR / f"AnyNPU-Console-{version}-windows-{arch_label()}.exe"
    if target.exists():
        target.unlink()
    shutil.copy2(exe_path, target)
    try:
        exe_path.unlink()
    except OSError:
        pass
    return [target]


def build_linux(version: str) -> list[Path]:
    binary = DIST_DIR / "anynpu-console"
    if not binary.is_file():
        raise SystemExit(f"Expected executable not found: {binary}")
    folder_name = f"AnyNPU-Console-{version}-linux-{arch_label()}"
    stage = BUILD_DIR / folder_name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    target_binary = stage / "anynpu-console"
    shutil.copy2(binary, target_binary)
    target_binary.chmod(0o755)
    desktop_entry = stage / "anynpu-console.desktop"
    desktop_entry.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=AnyNPU Console\n"
        "Comment=Local console for AnyNPU benchmarks, generation and backend status\n"
        "Exec=anynpu-console\n"
        "Terminal=false\n"
        "Categories=Development;Science;\n",
        encoding="utf-8",
    )
    (stage / "README.txt").write_text(
        "AnyNPU Console\n"
        "==============\n\n"
        "Run ./anynpu-console from this folder. It starts a loopback web server on\n"
        "http://127.0.0.1:8766 (or a free port if 8766 is busy) and opens your\n"
        "browser. Use --help for options such as --port, --model and --no-browser.\n",
        encoding="utf-8",
    )
    archive = DIST_DIR / f"{folder_name}.tar.gz"
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(stage, arcname=folder_name)
    return [archive]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the AnyNPU desktop console for this OS.")
    parser.add_argument("--skip-build", action="store_true", help="Package existing dist outputs without running PyInstaller.")
    args = parser.parse_args(argv)

    if sys.platform not in ("darwin", "win32", "linux"):
        raise SystemExit(f"Unsupported platform: {sys.platform}")

    version = read_version()
    ensure_pyinstaller()
    lib = native_library()
    if lib is None:
        print(
            "warning: Rust native library not found under rust/target/release; "
            "the bundle will not include the Rust LLM engine.",
            flush=True,
        )
    else:
        print(f"bundling native library: {lib.relative_to(REPO_ROOT)}", flush=True)

    if not args.skip_build:
        run_pyinstaller()

    if sys.platform == "darwin":
        artifacts = build_macos(version)
    elif sys.platform == "win32":
        artifacts = build_windows(version)
    else:
        artifacts = build_linux(version)

    sums = []
    for artifact in artifacts:
        digest = sha256(artifact)
        sums.append(f"{digest}  {artifact.name}")
        print(f"artifact: {artifact} ({artifact.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    platform_tag = {"darwin": "macOS", "win32": "windows", "linux": "linux"}[sys.platform]
    sums_path = DIST_DIR / f"SHA256SUMS-{platform_tag}-{arch_label()}.txt"
    sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"checksums: {sums_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
