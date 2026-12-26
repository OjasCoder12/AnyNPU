# AnyNPU web console

`anynpu web` starts a local, loopback-only web app for the project. It uses
the Python standard library and the existing AnyNPU modules, with no new
dependencies, and serves one page with four tabs and auto-detects local model directories:

- **Auto-detected models**: the console scans `./models`, `~/models`,
  `~/Models`, `~/.anynpu/models`, the Hugging Face hub cache and any
  `--models-dir` / `ANYNPU_MODELS_DIRS` locations for folders with a
  `config.json` plus safetensors/PyTorch weights, including Hugging Face cache
  `snapshots`. Detected models appear in the model pickers for chat, generate
  and live benchmark, and an empty model field is pre-filled with the configured
  default model or the first detected model. The scan is shallow and bounded
  (500 candidates / 50 models) and never uploads anything.
- **Chat**: multi-turn conversation with a local model directory through the
  AnyNPU Torch or Rust LLM engine. Each conversation keeps its own system
  prompt, backend, max tokens, temperature and repeat penalty; the sidebar
  manages conversations (new, rename, delete), outputs render safely with
  inline and fenced code blocks, the last reply can be regenerated, and a chat
  can be exported as Markdown. Conversations and settings stay in browser
  `localStorage`. The server trims the oldest turns when a model's context
  window would be exceeded, uses the tokenizer's chat template when available
  (falling back to a role-labelled prompt), and reports trimmed turns and the
  detected context limit in the response.
- **Benchmarks**: reads `benchmarks/smollm-135m-t4-colab.json` and
  `benchmarks/smollm-135m-m1-cpu.json` and renders the measured single-stream
  comparison, a batched chart with a metric selector (throughput, GPU
  utilization, decode latency or GPU memory), a searchable/sortable/paginated
  results table with CSV and JSON export, the CPU comparison and a **live
  benchmark** runner that measures a local model on the current machine. If
  the files are missing it shows an empty state explaining where to point it.
- **Generate**: sends a prompt to a local model directory through the AnyNPU
  Torch or Rust LLM engine and shows the generated text, token count, decode
  timing and tokens/s. The model path is a keyboard-accessible combobox with
  recent model suggestions from this browser, the prompt composer grows as you
  type, and the send button stays disabled while the prompt is empty. Advanced
  controls set the backend, max tokens and repeat penalty; completed runs are
  listed in a local session history with copy/download actions. Backend `auto`
  prefers Torch CUDA when available, otherwise Torch when installed and Rust on
  ARM/hosts with the native runtime.
- **System**: live environment and backend status from the running AnyNPU
  process (version, Python/platform, source mode, Torch backend, Rust LLM
  features, default model, benchmarks directory and cached engines), the HTTP
  API reference, and copy/download diagnostics actions.

Session history and recent model directories are stored only in the browser's
`localStorage`; nothing is uploaded anywhere.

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
| `--models-dir PATH` | auto-detect | Extra directory to scan for local models; repeatable. Also read from `ANYNPU_MODELS_DIRS` (`:`/`;` separated). Defaults: `./models`, `~/models`, `~/Models`, `~/.anynpu/models`, Hugging Face cache. |
| `--quiet` | off | Suppress per-request log lines. |

## HTTP API used by the app

| Endpoint | Purpose |
|---|---|
| `GET /` and `/app.css`, `/tokens.css`, `/base.css`, `/app.js` | Console page and assets. |
| `GET /api/overview` | System and backend snapshot (same data as the system tab). |
| `GET /api/benchmarks` | Committed benchmark JSON files, or an empty-state note. |
| `GET /api/models` | Auto-detected local model directories (`models`), scanned roots (`roots`/`searched`) and a missing-models `note`. |
| `POST /api/chat` | JSON body `{model, messages, system, max_tokens, backend, repeat_penalty, temperature, top_p}`; generates the next assistant reply for a multi-turn chat. |
| `POST /api/generate` | JSON body `{model, prompt, max_tokens, backend, repeat_penalty}`; generates with the local model directory. |
| `POST /api/bench` | JSON body `{model, prompt, batch_sizes, max_tokens, runs, warmup, backend, repeat_penalty}`; runs a live benchmark on this machine with the Torch or Rust engine. |

`POST /api/generate` validates the local model path, caps `max_tokens` at 256
and `prompt` at 4000 characters, serialises generation through one lock, and
caches up to three warm engines. `POST /api/chat` accepts up to 60 `user`/`assistant`
messages (last message must be from the user), a system prompt up to 4000
characters, `max_tokens` 1–256, `temperature` 0–2 and `top_p` 0.1–1; it uses
the model tokenizer's chat template when present, trims older turns to fit
`max_position_embeddings`, and returns the assistant reply plus timing and
context-trim metadata. `POST /api/bench` accepts up to four batch sizes between
1 and 2048, `max_tokens` 1–128, `runs` 1–5 and `warmup` 0–3; the Rust engine is
single-stream so its live rows are reported as batch 1 with a note. Errors are
returned as JSON with status 400 or 500 and shown inline in the active tab.

The generated output and live benchmark numbers are real engine output; the
console does not use mocks or invented metrics. Benchmark charts only render
numbers present in the JSON files, and live runs are labelled as separate from
the committed benchmark files.

## Desktop app

`anynpu-desktop` (and the packaged `.dmg`, `.exe` and Linux tarball) starts the
same loopback server, opens it in the browser and shows a small control window
with the URL, an **Open in browser** button, **Copy URL** and **Quit**. See
[docs/DESKTOP.md](DESKTOP.md) for building and packaging details.
