# Contributing to AnyNPU

Thanks for considering a contribution. Bug reports, provider/model-format
support, docs fixes and performance improvements are all welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,ort]"
python -m pytest -q
python scripts/smoke_test.py
```

Optional extras for the areas you touch:

```bash
pip install -e ".[prepare]"          # onnx: prepare tests, TorchScript→ONNX import tests
pip install -e ".[sklearn]"          # scikit-learn / joblib universal tests
pip install -e ".[hf]"               # transformers + huggingface-hub + torch: HF pipeline/TorchScript tests
```

Most optional tests skip automatically when their dependency is missing; the
full suite with `onnx`, `torch`, `transformers` and `scikit-learn` available
runs every test.

## Guidelines

- Keep changes scoped and consistent with the existing style (standard library
  first, optional heavy dependencies imported lazily, clear error messages
  with install hints).
- Add or update tests for behavior changes. Provider/session/runtime logic has
  simulated-runtime tests in `tests/`; hardware-specific paths should be tested
  with fakes when physical hardware is unavailable, and noted as such in the PR.
- Update `README.md` and relevant `docs/` pages when user-facing behavior
  changes. Add an entry under "Unreleased" (or the next version) in
  `CHANGELOG.md`.
- Never commit secrets, HF tokens, private model files or credentials. Release
  artifacts belong in GitHub Releases, not in normal commits (except the
  prebuilt `releases/` folder in the public release bundle).
- New execution providers: follow [docs/PLUGINS.md](docs/PLUGINS.md) and add
  ranking, options and fallback tests.
- Server changes: preserve loopback defaults, token auth on `/v1/*`, the model
  allowlist and request-body limits; add request tests to `tests/test_server.py`.

## Pull requests

- Describe what changed and why, plus how it was tested (OS, Python version,
  installed extras, real vs simulated hardware).
- Ensure `python -m pytest -q` and `python scripts/smoke_test.py` pass locally.
- Do not bump the version or create tags in feature PRs; maintainers handle
  releases as described in [RELEASE.md](RELEASE.md).

## Reporting bugs

Use the issue template and include `anynpu doctor --json --no-training`
output (redact anything private), the exact command/call, expected vs actual
behavior, and model details.

## Code of conduct

Participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
