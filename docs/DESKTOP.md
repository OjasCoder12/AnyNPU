# AnyNPU desktop app

The desktop app wraps the local web console in a small native launcher: it
starts the loopback server on `127.0.0.1` (port `8766`, or a free port when
that one is busy), opens the console in the default browser, and shows a
control window with **Open in browser**, **Copy URL** and **Quit**. It uses
only the Python standard library (`tkinter` for the window, `webbrowser` for
the browser) and the existing AnyNPU modules.

## Run from a Python checkout

```bash
pip install -e .
anynpu-desktop
anynpu-desktop --model /path/to/SmolLM-135M --port 8767
anynpu-desktop --no-window --no-browser   # headless: print URL and serve
```

Options: `--host`, `--port`, `--model`, `--benchmarks-dir`, `--models-dir`
(repeatable; also `ANYNPU_MODELS_DIRS`), `--no-browser`, `--no-window`,
`--quiet`, `--version`. If `tkinter` is unavailable the launcher
automatically falls back to serving and printing the URL (Ctrl+C stops it).

## Prebuilt artifacts

Built artifacts are produced by `scripts/build_desktop.py` on each target OS
(PyInstaller does not cross-compile):

| Platform | Architectures | Artifact | Contents |
|---|---|---|---|
| macOS | arm64 (Apple Silicon) | `dist/AnyNPU-Console-<version>-macOS-arm64.dmg` | `AnyNPU Console.app` and an Applications shortcut |
| macOS | x86_64 (Intel) | `dist/AnyNPU-Console-<version>-macOS-x86_64.dmg` | `AnyNPU Console.app` and an Applications shortcut |
| Windows | x86_64 | `dist/AnyNPU-Console-<version>-windows-x86_64.exe` | single-file windowed executable |
| Windows | arm64 | `dist/AnyNPU-Console-<version>-windows-arm64.exe` | single-file windowed executable |
| Linux | x86_64 | `dist/AnyNPU-Console-<version>-linux-x86_64.tar.gz` | standalone `anynpu-console` executable, `.desktop` entry and README |
| Linux | arm64 | `dist/AnyNPU-Console-<version>-linux-arm64.tar.gz` | standalone `anynpu-console` executable, `.desktop` entry and README |

The architecture suffix is detected automatically from the build machine
(`arm64`/`aarch64` → `arm64`, `x86_64`/`amd64` → `x86_64`). Each artifact gets
a `SHA256SUMS-<platform>-<arch>.txt` file next to it; release builds combine
all desktop hashes into `SHA256SUMS-desktop.txt`.

### Build locally on this machine

PyInstaller must be installed in the active Python environment:

```bash
python -m pip install pyinstaller numpy
python scripts/build_desktop.py
```

If the native Rust LLM library exists at
`rust/target/release/libanynpu_python.{dylib,so}` (or `anynpu_python.dll` on
Windows), it is bundled so the Rust generation backend works offline. Build it
first with:

```bash
cd rust && cargo build --release -p anynpu-python
```

The macOS script packages the app with `/usr/bin/hdiutil` and verifies the DMG
checksum; the DMG is ad-hoc signed and not notarized, so on another Mac the
first launch may need right-click → Open or removing the quarantine flag:

```bash
xattr -dr com.apple.quarantine "/Applications/AnyNPU Console.app"
```

### CI builds for all six platform targets

`.github/workflows/desktop.yml` runs on pushes to `main` and on manual
`workflow_dispatch`. The matrix uses GitHub-hosted runners for every target:

| Runner label | Target | Uploaded artifact |
|---|---|---|
| `macos-latest` | macOS arm64 (Apple Silicon) | `anynpu-desktop-macos-arm64` |
| `macos-15-intel` | macOS x86_64 (Intel) | `anynpu-desktop-macos-x86_64` |
| `windows-latest` | Windows x86_64 | `anynpu-desktop-windows-x86_64` |
| `windows-11-arm` | Windows arm64 | `anynpu-desktop-windows-arm64` |
| `ubuntu-latest` | Linux x86_64 | `anynpu-desktop-linux-x86_64` |
| `ubuntu-24.04-arm` | Linux arm64 | `anynpu-desktop-linux-arm64` |

Each job:

1. installs PyInstaller and numpy (PyInstaller ships native arm64 bootloaders
   for Windows and Linux; numpy provides arm64 wheels),
2. builds the native Rust library with `cargo build --release -p anynpu-python`,
3. runs `python scripts/build_desktop.py`,
4. uploads the `.dmg`, `.exe` or `.tar.gz` plus its checksum file as a
   workflow artifact.

The workflow uploads artifacts only; it does not create tags or releases.
Windows arm64 and Linux arm64 packages require Windows 11 on ARM and a
glibc-based arm64 Linux distribution respectively. Only the macOS arm64 build
is launched and verified locally on the development machine; the other five
are compiled in CI and checksum-verified as artifacts.

## What is bundled

- the `anynpu` Python package, numpy, the stdlib web server and `web_assets`,
- the committed benchmark JSON files under `anynpu/web_benchmarks/` (found by
  `anynpu.web.find_benchmarks_dir()` inside the bundle),
- the native Rust LLM library when it was built, and
- `tkinter`/Tcl-Tk where available.

Torch and transformers are excluded to keep the download small (about 18 MB for
the macOS DMG). In the bundled app the **Torch backend** card reports
unavailable and generation uses the bundled Rust LLM engine (local Hugging Face
model directories with `config.json` and a single `model.safetensors`). For the
CUDA/Torch accelerator backend, run from a Python environment with
`pip install "anynpu[hf]"` and start `anynpu web` / `anynpu-desktop`.

## Notes and limits

- The server is loopback-only by default and has no authentication.
- `--benchmarks-dir`, `--model` and `--models-dir` work in the packaged app as
  well. The console auto-detects local models from `./models`, `~/models`,
  `~/Models`, `~/.anynpu/models` and the Hugging Face cache on every platform.
- Live benchmark and generation runs are real local measurements; they are
  not written to the committed benchmark JSON files.
