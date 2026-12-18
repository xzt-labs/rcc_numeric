#!/usr/bin/env python3
"""Verify local Qwen3 model files against the RCC pinned manifest.

Uses only the Python standard library. It never downloads model files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "manifests"
    / "qwen3-0.6b.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(manifest: dict[str, Any], model_dir: Path) -> tuple[int, int]:
    passed = 0
    failed = 0
    root = model_dir.resolve()

    for entry in manifest.get("files", []):
        if not entry.get("required", True):
            continue

        relative_path = Path(entry["path"])
        path = (root / relative_path).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            print(f"FAIL     {entry['path']}: path escapes model directory")
            failed += 1
            continue

        if not path.is_file():
            print(f"MISSING  {entry['path']}")
            failed += 1
            continue

        expected_size = entry.get("size_bytes")
        if expected_size is not None and path.stat().st_size != expected_size:
            print(
                f"FAIL     {entry['path']}: size "
                f"{path.stat().st_size}, expected {expected_size}"
            )
            failed += 1
            continue

        checks: list[tuple[str, str, str]] = []
        if "sha256" in entry:
            checks.append(("sha256", entry["sha256"].lower(), sha256_file(path)))
        if "git_blob_sha1" in entry:
            checks.append(
                ("git_blob_sha1", entry["git_blob_sha1"].lower(), git_blob_sha1(path))
            )

        if not checks:
            print(f"FAIL     {entry['path']}: manifest has no digest")
            failed += 1
            continue

        mismatches = [
            f"{kind}={actual} (expected {expected})"
            for kind, expected, actual in checks
            if actual.lower() != expected
        ]
        if mismatches:
            print(f"FAIL     {entry['path']}: " + "; ".join(mismatches))
            failed += 1
            continue

        size_note = f" ({path.stat().st_size} bytes)"
        print(f"OK       {entry['path']}{size_note}")
        passed += 1

    return passed, failed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Qwen3-0.6B files against the RCC pinned manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"manifest JSON (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="directory containing the downloaded model files",
    )
    args = parser.parse_args()

    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read manifest: {exc}", file=sys.stderr)
        return 2

    if manifest.get("manifest_version") != "rcc-model-manifest-v1":
        print("ERROR: unsupported manifest version", file=sys.stderr)
        return 2

    passed, failed = verify(manifest, args.model_dir)
    print(f"\nResult: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
