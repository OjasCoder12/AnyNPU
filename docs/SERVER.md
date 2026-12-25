# AnyNPU persistent server

`anynpu serve` turns AnyNPU into a long-lived local NPU service. It keeps
compiled ONNX Runtime sessions warm in memory, serialises accelerator work, and
exposes a small JSON/HTTP API that any language or process can call. This
removes two practical limits of per-process inference:

- **Repeated startup/compilation cost.** On Vitis AI and QNN, session creation
  can take seconds to minutes. Warm sessions are reused across requests;
  session creation drops to zero on cache hits.
- **Language barrier.** Python, JavaScript, C#, Rust, Go or a shell script can
  send an HTTP request instead of embedding ONNX Runtime and vendor EP
  packages in every process.

The server is stdlib-only apart from NumPy and ONNX Runtime (already required
for inference).

## Quick start

```bash
# Serve one model (API name = file stem) on 127.0.0.1:8765
anynpu serve model.onnx

# Serve several models with explicit API names, preload sessions, keep caches
anynpu serve tiny=model_a.onnx detector=model_b.onnx \
  --port 8765 --provider auto --cache --preload

# Require a bearer token on /v1/* (prefer the environment variable over --token)
ANYNPU_SERVER_TOKEN="$(openssl rand -hex 24)" anynpu serve model.onnx --preload
```

Startup prints the bound URL, model names, endpoints and whether authentication
is active. Options:

| Option | Default | Meaning |
|---|---|---|
| `[NAME=]MODEL ...` | required | ONNX model(s) or ONNX bundle directories (from `anynpu import`) to serve. Only these models are reachable. Bare paths use the file/bundle stem as the API name. |
| `--host` | `127.0.0.1` | Bind address. Loopback only by default. |
| `--port` | `8765` | Bind port. `0` picks a free port and prints it. |
| `--token` | `$ANYNPU_SERVER_TOKEN` | Require `Authorization: Bearer TOKEN` on `/v1/*`. `/health` stays public. |
| `--provider`, `-p` | auto | Default provider for requests (e.g. `qnn`, `intel`, `coreml`, `cpu`). |
| `--mode` | `latency` | Default performance mode (`latency`, `throughput`, `efficiency`). |
| `--strict-npu` | off | Default strict NPU mode. |
| `--cache`, `--cache-dir` | off | Enable provider compilation caches, including QNN context models, for server sessions. |
| `--provider-option K=V` | none | Default provider option (repeatable). |
| `--max-sessions` | `8` | Maximum warm sessions kept in memory (LRU eviction). |
| `--max-body-mb` | `64` | Maximum JSON request body size. |
| `--preload` | off | Create warm sessions for every model before serving. |
| `--quiet` | off | Suppress per-request log lines. |

## Security model

- Loopback binding by default; nothing is reachable from the network unless
  you pass `--host 0.0.0.0` or a specific interface.
- Optional bearer-token auth. Use `ANYNPU_SERVER_TOKEN` so the token does not
  appear in the process list. Comparison uses `hmac.compare_digest`.
- Strict model allowlist: only files listed at startup can be loaded; requests
  address them by API name. There is no arbitrary path loading endpoint.
- Request bodies are limited (`--max-body-mb`); malformed/oversized bodies get
  clean JSON errors.
- No TLS is built in. For remote access, bind to localhost and put a TLS
  reverse proxy (or SSH tunnel) in front; never expose an unauthenticated
  non-loopback server.

## Endpoints

All responses are JSON except NPZ inference responses. Errors look like:

```json
{"error": "human readable message", "type": "ErrorClass"}
```

| Status | When |
|---|---|
| 400 | Malformed JSON, bad parameters, unknown input, unknown provider, invalid mode. |
| 401 | Missing/invalid bearer token (`WWW-Authenticate: Bearer realm="anynpu"`). |
| 404 | Unknown model name or endpoint. |
| 413 | Request body exceeds `--max-body-mb`. |
| 500 | Session creation or inference failed. |
| 503 | Provider unavailable / no NPU provider under `--strict-npu`. |

### `GET /health` (public)

```json
{"status": "ok", "anynpu_version": "0.5.0", "uptime_s": 12.4,
 "models": 1, "sessions_loaded": 1, "requests_total": 42}
```

### `GET /v1/status`

Returns the `anynpu doctor --json` capability report plus a `server` section:

```json
{
  "hardware": {"npus": [...]},
  "runtime": {"ort_version": "1.23.2", "openvino_plugin_devices": [...]},
  "providers": [...],
  "recommended_provider": {...},
  "server": {
    "default_provider": null,
    "default_mode": "latency",
    "strict_npu": false,
    "cache_enabled": true,
    "auth_required": true,
    "max_sessions": 8,
    "tuning_cache": "/home/me/.anynpu/tuning.json",
    "stats": {
      "requests_total": 42, "errors_total": 0, "runs_total": 30,
      "cache_hits": 29, "cache_misses": 1, "evictions": 0,
      "invalidations": 0, "fallbacks": 0, "sessions_loaded": 1,
      "uptime_s": 12.4
    },
    "models": [{"name": "model", "file": "model.onnx", "size_bytes": 1234, "loaded_sessions": 1}]
  }
}
```

### `GET /v1/models`

Lists configured models, file size/existence and how many warm sessions each
model currently has.

### `POST /v1/run`

Body (all fields except `inputs` are optional):

```json
{
  "model": "model",
  "inputs": {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]},
  "provider": "auto",
  "mode": "latency",
  "strict_npu": false,
  "allow_fallback": true,
  "provider_options": {"htp_performance_mode": "burst"},
  "seed": 0,
  "batch_size": 4,
  "response_format": "json"
}
```

- `model` may be omitted when exactly one model is configured.
- `inputs` may be omitted or partial; missing/omitted inputs are filled with
  valid synthetic random tensors (`seed`, `batch_size` for dynamic first
  dimensions) and reported in `random_inputs`.
- `provider` defaults to the server default or the tuning-cache winner for
  this model/mode (same as `anynpu run`).
- `response_format`: `"json"` (default) or `"npz"`. If omitted, an
  `Accept: application/x-npz` request header selects NPZ.

JSON response:

```json
{
  "model": "model",
  "warm": true,
  "queue_ms": 0.12,
  "session_load_ms": 82.4,
  "inference_ms": 1.31,
  "mode": "latency",
  "provider": {"id": "qnn", "name": "Qualcomm Hexagon NPU (QNN)", "tier": "npu",
               "ep_name": "QNNExecutionProvider", "ep_used": ["QNNExecutionProvider", "CPUExecutionProvider"],
               "mode": "classic"},
  "attempts": [{"provider_id": "qnn", "success": true, "elapsed_ms": 61.2, "error": ""}],
  "cache_retry": false,
  "random_inputs": [],
  "inputs": [{"name": "input", "shape": [1, 8], "type": "tensor(float)"}],
  "outputs": {
    "logits": {"shape": [1, 4], "dtype": "float32", "data": [[...]]}
  }
}
```

- `warm` is `true` when an existing session was reused (`session_load_ms` is
  then the original creation time of that session).
- `attempts` records provider fallback attempts from session creation.
- `queue_ms` is time spent waiting for the single accelerator lock.

NPZ response (`application/x-npz`): the body is a NumPy `.npz` archive with
one array per model output. Metadata is in headers:
`X-AnyNPU-Provider`, `X-AnyNPU-Tier`, `X-AnyNPU-Mode`, `X-AnyNPU-Warm`,
`X-AnyNPU-Inference-Ms`.

### `POST /v1/warm`

Same session-selection fields as `run` (`model`, `provider`, `mode`,
`strict_npu`, `allow_fallback`, `provider_options`). Creates or reuses the
session and returns its provider, load time, `inputs` and `outputs` metadata.
Useful before load tests or to force vendor compilation ahead of traffic.

### `POST /v1/unload`

`{"model": "name"}` unloads that model's warm sessions; `{}` unloads all.
Returns `{"unloaded": n, "remaining": m}`.

### `POST /v1/bench`

Body: `model`, optional `provider` (omit to benchmark every usable provider),
`mode`, `strict_npu`, `provider_options`, `runs` (default 20), `warmup`
(default 5), `atol`, `rtol`, `seed`, `batch_size`. Runs the same parity-checked
benchmark as `anynpu bench` and returns `{"model", "queue_ms", "mode", "runs",
"warmup", "results": [...]}`.

### `POST /v1/tune`

Body: same as `bench` plus `write_cache` (default `true`). Runs `anynpu tune`,
writes the tuning cache, drops warm sessions for that model (so the next run
uses the new winner) and returns the outcome (selected provider, speedup,
results, cache path).

## Session cache behaviour

- Cache key: model name + effective provider (or auto/tuning winner) + mode +
  `strict_npu` + `allow_fallback` + merged provider options.
- LRU eviction when the number of warm sessions exceeds `--max-sessions`.
- Model file changes (size or `mtime_ns`) invalidate that model's warm
  sessions on the next request; `tune` also invalidates them explicitly.
- All inference, warm, unload, bench and tune work is serialised through one
  lock. HTTP connections and health/status calls stay concurrent. On a single
  NPU this avoids driver contention and unpredictable latency; `queue_ms`
  shows waiting time.

## Calling the server

### curl

```bash
TOKEN=...   # only if configured
curl -s http://127.0.0.1:8765/health

curl -s http://127.0.0.1:8765/v1/run \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","provider":"qnn","inputs":{"input":[[1,2,3,4,5,6,7,8]]}}'

# Binary NPZ outputs
curl -s http://127.0.0.1:8765/v1/run \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/x-npz' \
  -d '{"model":"model"}' -o result.npz
```

### Python (`anynpu.server.NPUClient`)

```python
from anynpu.server import NPUClient

client = NPUClient("http://127.0.0.1:8765", token="...")  # token defaults to $ANYNPU_SERVER_TOKEN
print(client.health())
print(client.models())

result = client.run("model", {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}, provider="qnn")
print(result["provider"]["id"], result["warm"], result["outputs"]["logits"]["shape"])

# Large tensors without JSON overhead:
arrays, headers = client.run_npz("model")
print(arrays["logits"].shape, headers["x-anynpu-provider"])

client.warm("model", provider="qnn")       # precompile ahead of traffic
client.bench("model", runs=20)             # parity-checked benchmark
client.tune("model")                       # pick + cache fastest correct provider
client.unload("model")
```

`NPUClient` accepts NumPy arrays/scalars in `inputs`; they are converted to
JSON automatically. Set `timeout=` for long-running calls (default 120 s).

### JavaScript / Node

```js
const res = await fetch("http://127.0.0.1:8765/v1/run", {
  method: "POST",
  headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.ANYNPU_SERVER_TOKEN}` },
  body: JSON.stringify({ model: "model", provider: "qnn", inputs: { input: [[1,2,3,4,5,6,7,8]] } }),
});
const data = await res.json();
console.log(data.provider.id, data.outputs.logits.data);
```

### C# (HttpClient)

```csharp
using var http = new HttpClient { BaseAddress = new Uri("http://127.0.0.1:8765") };
http.DefaultRequestHeaders.Authorization =
    new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", Environment.GetEnvironmentVariable("ANYNPU_SERVER_TOKEN"));
var body = new StringContent(
    "{\"model\":\"model\",\"inputs\":{\"input\":[[1,2,3,4,5,6,7,8]]}}",
    System.Text.Encoding.UTF8, "application/json");
var response = await http.PostAsync("/v1/run", body);
Console.WriteLine(await response.Content.ReadAsStringAsync());
```

## Operational notes

- Run under a process supervisor (systemd, launchd, Windows Service / Task
  Scheduler, container) with `ANYNPU_SERVER_TOKEN` in the environment.
- A single server process serialises inference. To use multiple NPUs in one
  machine, start one server per device/process with different ports.
- Model output JSON uses nested lists and allows non-finite floats
  (`NaN`/`Infinity`). For large tensors or strict JSON parsers, prefer NPZ.
- The server does not download or convert models. Prepare models first with
  `anynpu prepare` (see [PREPARE.md](PREPARE.md)).
