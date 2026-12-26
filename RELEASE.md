# Releasing AnyNPU

This guide is for maintainers. Contributors do not need to bump versions or
create tags.

## Versioning

- Semantic versioning: `MAJOR.MINOR.PATCH`.
- Two places carry the version and must match:
  - `pyproject.toml` → `[project] version`
  - `src/anynpu/__init__.py` → `__version__`
- Update `CHANGELOG.md` (move "Unreleased" items under the new version) and
  `docs/`/`README.md` where version-specific examples appear.
- The release workflow refuses to publish if the tag, `pyproject.toml` and
  `anynpu.__version__` disagree.

## Pre-release checklist

```bash
python -m pip install -e ".[dev,ort]"
python -m pytest -q
python scripts/smoke_test.py

# Optional but recommended with onnx/torch/transformers/scikit-learn installed:
python -m pytest -q
```

Also verify the built wheel in a clean environment:

```bash
python -m build
python -m venv /tmp/anynpu-verify && source /tmp/anynpu-verify/bin/activate
pip install "dist/anynpu-<version>-py3-none-any.whl[ort]"
anynpu --version
python scripts/smoke_test.py
```

The public release run additionally checks:

- `docs/UNIVERSAL.md`, `docs/SERVER.md`, `docs/PREPARE.md`, `docs/PROVIDERS.md`
  are consistent with the CLI help.
- No secrets, tokens or private model files are present.
- `releases/v<version>/` contains the wheel, sdist, `SHA256SUMS` and
  `release-notes.md` for manual uploads.

## Publishing with GitHub Actions (recommended)

1. Commit the version bump and changelog on `main`.
2. Tag and push:

   ```bash
   git tag -a v1.0.0 -m "AnyNPU 1.0.0"
   git push origin main
   git push origin v1.0.0
   ```

3. `.github/workflows/release.yml` runs on the tag:
   - verifies version/tag consistency,
   - runs the test suite and smoke test,
   - builds sdist + wheel,
   - writes `SHA256SUMS`,
   - creates (or updates) the GitHub Release and attaches all files with
     automatically generated release notes.
4. `.github/workflows/desktop.yml` builds the desktop apps for that commit on
   `macos-latest`, `windows-latest` and `ubuntu-latest`. Download those
   artifacts and attach the `.dmg`, `.exe`, `.tar.gz` and their
   `SHA256SUMS-*.txt` files to the release:

   ```bash
   gh release upload v1.0.0 \
     AnyNPU-Console-1.0.0-macOS-arm64.dmg \
     AnyNPU-Console-1.0.0-macOS-x86_64.dmg \
     AnyNPU-Console-1.0.0-windows-x86_64.exe \
     AnyNPU-Console-1.0.0-windows-arm64.exe \
     AnyNPU-Console-1.0.0-linux-x86_64.tar.gz \
     AnyNPU-Console-1.0.0-linux-arm64.tar.gz \
     SHA256SUMS-desktop.txt \
     --clobber
   ```

   Then update the release notes with `gh release edit v1.0.0 --notes-file
   RELEASE_NOTES.md` if a curated announcement is wanted.

The workflow needs `contents: write`, which is declared in the workflow file
and uses the repository's `GITHUB_TOKEN`.

You can also run the workflow manually from **Actions → Release → Run
workflow** and enter an existing tag (for example `v1.0.0`).

## Publishing manually (without Actions)

1. Build:

   ```bash
   python -m pip install --upgrade build
   python -m build
   (cd dist && sha256sum * > SHA256SUMS)
   ```

2. On GitHub: **Releases → Draft a new release**, choose the tag
   (for example `v1.0.0`), title `AnyNPU 1.0.0`, paste/adapt
   `releases/v1.0.0/release-notes.md`, and attach:
   - `anynpu-<version>-py3-none-any.whl`
   - `anynpu-<version>.tar.gz`
   - `SHA256SUMS`
3. Publish the release. The prebuilt `releases/v1.0.0/` directory in the
   public release bundle already contains these files.

## Installing from a GitHub Release

```bash
pip install "anynpu-1.0.0-py3-none-any.whl[coreml]"   # or [qnn], [openvino], [ort], [cuda] ...
# or
pip install "anynpu-1.0.0.tar.gz[ort]"
```

Verify checksums before installing from untrusted networks:

```bash
sha256sum -c SHA256SUMS
```

## Rebuilding the public release folder

The public folder (containing `.github/`, source, tests, docs and prebuilt
`releases/v<version>/` artifacts) is assembled from the main working tree.
After final tests pass:

```bash
python scripts/build_public_folder.py ../AnyNPU-public   # example target
```

See the script's `--help` for options. It refuses to overwrite a non-empty
target unless `--force` is given.
