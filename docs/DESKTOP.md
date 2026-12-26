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

Options: `--host`, `--port`, `--model`, `--benchmarks-dir`, `--no-browser`,
`--no-window`, `--quiet`, `--version`. If `tkinter` is unavailable the launcher
automatically falls back to serving and printing the URL (Ctrl+C stops it).

## Prebuilt artifacts

Built artifacts are produced by `scripts/build_desktop.py` on each target OS
(PyInstaller does not cross-compile):

| Platform | Artifact | Contents |
|---|---|---|
| macOS | `dist/AnyNPU-Console-<version>-macOS-<arch>.dmg` | `AnyNPU Console.app` and an Applications shortcut |
| Windows | `dist/AnyNPU-Console-<version>-windows-<arch>.exe` | single-file windowed executable |
| Linux | `dist/AnyNPU-Console-<version>-linux-<arch>.tar.gz` | standalone `anynpu-console` executable, `.desktop` entry and README |

Each artifact gets a `SHA256SUMS-<platform>-<arch>.txt` file next to it.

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

### CI builds for all three platforms

`.github/workflows/desktop.yml` runs on pushes to `main` and on manual
`workflow_dispatch`. The matrix builds on `macos-latest`, `windows-latest`
and `ubuntu-latest`:

1. installs PyInstaller and numpy,
2. builds the native Rust library with `cargo build --release -p anynpu-python`,
3. runs `python scripts/build_desktop.py`,
4. uploads the `.dmg`, `.exe` or `.tar.gz` plus checksums as workflow
   artifacts (`anynpu-desktop-macos`, `anynpu-desktop-windows`,
   `anynpu-desktop-linux`).

The workflow uploads artifacts only; it does not create tags or releases.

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
- `--benchmarks-dir` and `--model` work in the packaged app as well.
- Live benchmark and generation runs are real local measurements; they are
  not written to the committed benchmark JSON files.
