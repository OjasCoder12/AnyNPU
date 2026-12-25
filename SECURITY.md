# Security policy

## Supported versions

Security fixes are provided for the latest released minor line (currently
`0.4.x`). Older versions may receive fixes at the maintainers' discretion.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's **Security → Report a
vulnerability** (GitHub Security Advisories) for the public repository, rather
than opening a public issue with exploit details. Include:

- affected version and OS/Python,
- the component (core driver, server, importer/bundles, prepare, training,
  universal models),
- reproduction steps or a proof of concept,
- impact assessment.

Maintainers will acknowledge the report and coordinate a fix and disclosure.

## Scope and security model

AnyNPU is a local user-mode tool. Things worth knowing when deploying it:

- **`anynpu serve`** binds to `127.0.0.1` by default and has no built-in TLS.
  Token auth (`ANYNPU_SERVER_TOKEN` / `--token`) protects `/v1/*`; `/health`
  is public. If you bind to a non-loopback address, use a token and put a TLS
  reverse proxy in front. The server exposes only the models listed at
  startup and limits request body size (`--max-body-mb`).
- **Model files are code-like input.** ONNX models, TorchScript archives,
  joblib/scikit-learn pickles and Hugging Face exports can be malicious or
  crash the runtime. Only import/load models from sources you trust.
  `anynpu import` downloads only the URL or Hugging Face repo you pass and
  confines bundle-internal paths to the bundle directory.
- **Hugging Face Hub downloads** use `huggingface_hub`; set `HF_TOKEN` in the
  environment for gated repositories. AnyNPU does not store tokens in bundles
  or manifests.
- **Plugins** (`anynpu.providers` entry points, training plugins) execute code
  installed in your Python environment, as with any Python package.
- **Vendor runtimes and drivers** (QNN, OpenVINO, Vitis AI, Core ML, CUDA,
  etc.) are outside AnyNPU's security boundary. Install them from their
  vendors and keep them updated.
- AnyNPU never requests administrator/root privileges and never changes OS
  settings, drivers or permissions.

## Dependency advice

Install optional extras only when needed (`prepare`, `hf`, `sklearn`,
`train`); these pull third-party packages from PyPI. Use lockfiles or virtual
environments for production deployments and monitor advisories for ONNX
Runtime, PyTorch, Transformers, NumPy and vendor runtimes.
