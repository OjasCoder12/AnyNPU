# AnyNPU web console

`anynpu web` starts a local, loopback-only web app for the project. It uses
the Python standard library and the existing AnyNPU modules, with no new
dependencies, and serves one page with three tabs:

- **Benchmarks**: reads `benchmarks/smollm-135m-t4-colab.json` and
  `benchmarks/smollm-135m-m1-cpu.json` and renders the measured single-stream
  comparison, batched aggregate chart/table and CPU comparison. If the files
  are missing it shows an empty state explaining where to point it.
- **Generate**: sends a prompt to a local model directory through the AnyNPU
  Torch or Rust LLM engine and shows the generated text, token count and
  decode timing. Backend `auto` prefers Torch CUDA when available, otherwise
  Torch when installed and Rust on ARM/hosts with the native runtime.
- **System**: live environment and backend status from the running AnyNPU
  process (version, Python/platform, Torch backend, Rust LLM features,
  default model and benchmarks directory).

## Quick start

```bash
# from the repository root (auto-detects benchmarks/)
anynpu web

# choose a port and prefill the generate tab with a model directory
anynpu web --port 8766 --model /path/to/SmolLM-135M

# point at benchmark files stored elsewhere
anynpu web --benchmarks-dir /path/to/benchmarks
```

Open the printed URL (default `http://127.0.0.1:8766`). The console binds to
loopback by default. It has no authentication; pass `--host` only when you
intend to expose it on your network.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address. Loopback only by default. |
| `--port` | `8766` | Bind port. `0` picks a free port and prints it. |
| `--model` | none | Default local model directory pre-filled in the generate tab. |
| `--benchmarks-dir` | auto-detect | Directory holding benchmark JSON files. |
| `--quiet` | off | Suppress per-request log lines. |

## HTTP API used by the app

| Endpoint | Purpose |
|---|---|
| `GET /` and `/app.css`, `/tokens.css`, `/base.css`, `/app.js` | Console page and assets. |
| `GET /api/overview` | System and backend snapshot (same data as the system tab). |
| `GET /api/benchmarks` | Committed benchmark JSON files, or an empty-state note. |
| `POST /api/generate` | JSON body `{model, prompt, max_tokens, backend, repeat_penalty}`; generates with the local model directory. |

`POST /api/generate` validates the local model path, caps `max_tokens` at 256
and `prompt` at 4000 characters, serialises generation through one lock, and
caches up to three warm engines. Errors are returned as JSON with status 400
or 500 and shown inline in the generate tab.

The generated output is real engine output; the console does not use mocks or
invented metrics. Benchmark charts only render numbers present in the JSON
files.
