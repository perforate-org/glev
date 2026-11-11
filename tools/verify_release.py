#!/usr/bin/env python3
"""Verify a glev release against its checked-in asset manifest.

The manifest (`release/<tag>.toml`) pins the tag, runtime revision and the SHA-256/size of every
release asset. The tag workflow runs this script with the repository token, downloads each asset
with the `gh` CLI and fails on a missing/extra asset or any checksum/size mismatch.

    GH_TOKEN=... python3 tools/verify_release.py release/glev-0.1.0.toml --tag glev-0.1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

DEFAULT_REPO = os.environ.get("GITHUB_REPOSITORY", "perforate-org/glev")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gh() -> str:
    binary = shutil.which("gh")
    if not binary:
        raise SystemExit("the gh CLI is required (set GH_TOKEN for the private repository)")
    return binary


def release_assets(repo: str, tag: str) -> dict[str, int]:
    output = subprocess.run(
        [gh(), "release", "view", tag, "--repo", repo, "--json", "assets"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {asset["name"]: asset["size"] for asset in json.loads(output)["assets"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tag", help="release tag; defaults to the manifest tag")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    args = parser.parse_args()

    manifest = tomllib.loads(args.manifest.read_text())
    release = manifest["release"]
    tag = args.tag or release["tag"]
    if tag != release["tag"]:
        raise SystemExit(f"tag {tag} does not match the manifest tag {release['tag']}")

    expected = manifest["assets"]
    expected_names = {asset["file"] for asset in expected.values()}
    actual = release_assets(args.repo, tag)
    missing = expected_names - actual.keys()
    extra = actual.keys() - expected_names
    if missing or extra:
        raise SystemExit(f"release asset mismatch: missing={sorted(missing)} extra={sorted(extra)}")

    with tempfile.TemporaryDirectory(prefix="glev-release-") as temp:
        out = Path(temp)
        for name, asset in expected.items():
            subprocess.run(
                [
                    gh(), "release", "download", tag, "--repo", args.repo,
                    "--pattern", asset["file"], "--dir", str(out), "--clobber",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            path = out / asset["file"]
            digest = sha256(path)
            if digest != asset["sha256"]:
                raise SystemExit(f"{asset['file']}: sha256 {digest} != pinned {asset['sha256']}")
            if path.stat().st_size != asset["bytes"]:
                raise SystemExit(
                    f"{asset['file']}: size {path.stat().st_size} != pinned {asset['bytes']}"
                )
            print(f"verified {asset['file']} ({digest})", file=sys.stderr)

    print(f"release {tag} verified: {len(expected_names)} assets, runtime {release['runtime_revision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
