#!/usr/bin/env python3
"""Assemble the public GitHub-ready AnyNPU folder with release artifacts.

Copies the repository files that belong in the public repository, builds a
wheel and source distribution, writes checksums and release notes into
``releases/v<version>/``, and leaves a folder that can be pushed to GitHub as
is. GitHub Actions workflows in ``.github/workflows`` take over CI and
tag-driven releases afterwards.

Usage:
    python scripts/build_public_folder.py TARGET [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOP_LEVEL_FILES = [
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "RELEASE.md",
    "RELEASE_NOTES.md",
    "MANIFEST.in",
    "pyproject.toml",
    ".gitignore",
]
TOP_LEVEL_DIRS = ["src", "tests", "docs", "examples", "scripts", ".github"]
IGNORE_NAMES = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    ".pytest_cache",
    ".ruff_cache",
    "*.egg-info",
    "build",
    "dist",
)


def _version(source: Path) -> str:
    pyproject = (source / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)
    init_text = (source / "src" / "anynpu" / "__init__.py").read_text(encoding="utf-8")
    package_version = re.search(r'__version__ = "([^"]+)"', init_text).group(1)
    if version != package_version:
        raise SystemExit(
            f"Version mismatch: pyproject.toml has {version}, src/anynpu/__init__.py has {package_version}"
        )
    return version


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_artifacts(source: Path, dist_dir: Path) -> list[Path]:
    """Build wheel + sdist without requiring the external 'build' package."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    wheel = subprocess.run(
        [
            sys.executable, "-m", "pip", "wheel", str(source),
            "--no-deps", "--no-build-isolation", "-w", str(dist_dir),
        ],
        capture_output=True, text=True,
    )
    if wheel.returncode != 0:
        raise SystemExit("Wheel build failed:\n" + (wheel.stderr or wheel.stdout)[-1500:])
    sdist_code = (
        "import sys, setuptools.build_meta as b; "
        "print(b.build_sdist(sys.argv[1]))"
    )
    sdist = subprocess.run(
        [sys.executable, "-c", sdist_code, str(dist_dir)],
        cwd=str(source), capture_output=True, text=True,
    )
    if sdist.returncode != 0:
        raise SystemExit("sdist build failed:\n" + (sdist.stderr or sdist.stdout)[-1500:])
    artifacts = sorted(p for p in dist_dir.iterdir() if p.suffix in (".whl", ".gz"))
    if not any(p.suffix == ".whl" for p in artifacts) or not any(p.suffix == ".gz" for p in artifacts):
        raise SystemExit("Expected both a wheel and a source archive, found: " + ", ".join(p.name for p in artifacts))
    return artifacts


def build_public_folder(target: Path, source: Path, force: bool = False) -> Path:
    target = target.expanduser().resolve()
    source = source.resolve()
    if target == source:
        raise SystemExit("Target must be a different folder from the source repository.")
    if target.exists():
        if not target.is_dir():
            raise SystemExit(f"Target exists and is not a directory: {target}")
        if any(target.iterdir()) and not force:
            raise SystemExit(f"Target {target} is not empty; pass --force to replace it.")
    version = _version(source)
    with tempfile.TemporaryDirectory(prefix="anynpu-public-") as tmp:
        staging = Path(tmp) / "public"
        staging.mkdir()
        # Copy allowlisted files.
        for name in TOP_LEVEL_FILES:
            src_file = source / name
            if not src_file.is_file():
                raise SystemExit(f"Required file missing: {src_file}")
            shutil.copy2(src_file, staging / name)
        for name in TOP_LEVEL_DIRS:
            src_dir = source / name
            if not src_dir.is_dir():
                raise SystemExit(f"Required directory missing: {src_dir}")

            def _ignore(directory, names, _src=src_dir, _target=target):
                ignored = set(IGNORE_NAMES(directory, names))
                for entry in names:
                    candidate = (Path(directory) / entry).resolve()
                    if candidate == _target:
                        ignored.add(entry)
                return ignored

            shutil.copytree(src_dir, staging / name, ignore=_ignore)
        # Build artifacts.
        artifacts = _build_artifacts(source, Path(tmp) / "dist")
        release_dir = staging / "releases" / f"v{version}"
        release_dir.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            shutil.copy2(artifact, release_dir / artifact.name)
        lines = []
        for artifact in sorted(release_dir.iterdir()):
            lines.append(f"{_sha256(artifact)}  {artifact.name}")
        (release_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        shutil.copy2(source / "RELEASE_NOTES.md", release_dir / "release-notes.md")
        (staging / "releases" / "README.md").write_text(
            "# Prebuilt release artifacts\n\n"
            f"`v{version}/` contains the wheel, source archive, `SHA256SUMS` and release notes for the "
            f"v{version} release. Upload those files to a GitHub Release, or let "
            "`.github/workflows/release.yml` build and publish them from a `v*` tag.\n\n"
            "Install the wheel with the extra for your accelerator:\n\n"
            "```bash\n"
            f'pip install "anynpu-{version}-py3-none-any.whl[ort]"   # or [coreml], [qnn], [openvino], ...\n'
            "```\n\n"
            "Verify checksums first when downloading from the internet:\n\n"
            "```bash\n"
            "sha256sum -c SHA256SUMS\n"
            "```\n",
            encoding="utf-8",
        )
        # Finalize target.
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(staging), str(target))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Folder to create (e.g. ../AnyNPU-public)")
    parser.add_argument("--force", action="store_true", help="Replace a non-empty target folder")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    target = build_public_folder(Path(args.target), source, force=args.force)
    version = _version(source)
    print(f"Public AnyNPU folder ready: {target}")
    print(f"Release artifacts: {target / 'releases' / ('v' + version)}")
    print("Next: initialize/push the folder to GitHub, then publish the release files")
    print("or push a tag (v" + version + ") so the Release workflow builds and publishes them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
