#!/usr/bin/env python3
"""Download the model a profile names, at its pinned revision, and check every byte against Hugging Face.

    python3 scripts/fetch_model.py models/qwen3-coder-next-fp8.env /srv/hpc/models

Writes <root>/<LABEL>/ with the model's files and SHA256SUMS. Weight files are checked against the SHA-256 that
Hugging Face lists for them, every other file against its git blob id. An interrupted download continues where it
stopped. SHA256SUMS is written only when every file matches, and slurm/eval.sbatch refuses a model without it.
Standard library only; HF_TOKEN is sent when set (the models in models/ need none).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
CHUNK = 8 * 1024 * 1024


class Mismatch(Exception):
    """A downloaded file is not the one Hugging Face lists."""


def profile(path: Path) -> dict[str, str]:
    """HF_ID, HF_REVISION and LABEL of a profile, read the way slurm/eval.sbatch reads it: by the shell."""
    shown = subprocess.run(
        ["bash", "-c", 'set -a; . "$1"; printf "%s\\0%s\\0%s" "$HF_ID" "$HF_REVISION" "$LABEL"', "_", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.split("\0")
    values: dict[str, str] = dict(zip(("HF_ID", "HF_REVISION", "LABEL"), shown, strict=True))
    if not all(values.values()) or len(values["HF_REVISION"]) != 40:
        raise SystemExit(f"{path} must set HF_ID, LABEL and HF_REVISION as a full commit id")
    return values


def _request(url: str, start: int = 0) -> urllib.request.Request:
    request = urllib.request.Request(url, headers={"User-Agent": "creovum-hpc-fetch"})
    if token := os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    if start:
        request.add_header("Range", f"bytes={start}-")
    return request


def listing(model: str, revision: str) -> list[dict[str, Any]]:
    url = f"{ENDPOINT}/api/models/{model}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(_request(url), timeout=60) as response:
        files = json.load(response)["siblings"]
    for item in files:
        if item.get("size") is None:
            raise SystemExit(f"{model}@{revision}: no size for {item['rfilename']}")
    return files


def digests(path: Path) -> tuple[str, str]:
    """SHA-256 of the file and its git blob id (SHA-1 over a "blob <size>" header and the content)."""
    sha256, blob = hashlib.sha256(), hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            sha256.update(chunk)
            blob.update(chunk)
    return sha256.hexdigest(), blob.hexdigest()


def matches(path: Path, item: dict[str, Any]) -> str:
    """The file's SHA-256 if it is the listed file; raises Mismatch otherwise."""
    if path.stat().st_size != item["size"]:
        raise Mismatch(f"{item['rfilename']}: {path.stat().st_size} bytes, listed {item['size']}")
    sha256, blob = digests(path)
    if item.get("lfs"):
        if sha256 != item["lfs"]["sha256"]:
            raise Mismatch(f"{item['rfilename']}: SHA-256 {sha256}, listed {item['lfs']['sha256']}")
    elif blob != item["blobId"]:
        raise Mismatch(f"{item['rfilename']}: blob {blob}, listed {item['blobId']}")
    return sha256


def download(model: str, revision: str, item: dict[str, Any], target: Path) -> None:
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    start = part.stat().st_size if part.exists() else 0
    if start > item["size"]:
        part.unlink()
        start = 0
    if start < item["size"]:
        url = f"{ENDPOINT}/{model}/resolve/{revision}/{item['rfilename']}"
        with urllib.request.urlopen(_request(url, start), timeout=120) as response:
            if start and response.status != 206:
                start = 0  # the server sent the whole file again
            with part.open("ab" if start else "wb") as stream:
                shutil.copyfileobj(response, stream, CHUNK)
    part.replace(target)


def fetch(profile_path: Path, root: Path) -> Path:
    values = profile(profile_path)
    model, revision = values["HF_ID"], values["HF_REVISION"]
    target = root / values["LABEL"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "SHA256SUMS").unlink(missing_ok=True)
    files = listing(model, revision)
    missing = sum(item["size"] for item in files if not (target / item["rfilename"]).exists())
    free = shutil.disk_usage(target).free
    if missing > free:
        raise SystemExit(f"{missing / 1e9:.1f} GB to download, {free / 1e9:.1f} GB free in {target}")
    sums: list[tuple[str, str]] = []
    for number, item in enumerate(sorted(files, key=lambda entry: entry["rfilename"]), 1):
        path = target / item["rfilename"]
        if path.exists():
            try:
                sums.append((matches(path, item), item["rfilename"]))
                continue
            except Mismatch:
                path.unlink()
        print(f"[{number}/{len(files)}] {item['rfilename']} ({item['size'] / 1e9:.2f} GB)", flush=True)
        download(model, revision, item, path)
        try:
            sums.append((matches(path, item), item["rfilename"]))
        except Mismatch:
            path.unlink()
            raise
    (target / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for digest, name in sums), encoding="utf-8")
    (target / "MODEL").write_text(f"{model}@{revision}\n", encoding="utf-8")
    print(f"{model}@{revision}: {len(sums)} files checked, {sum(i['size'] for i in files) / 1e9:.1f} GB in {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download a pinned model and check it against Hugging Face.")
    parser.add_argument("profile", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        fetch(args.profile, args.root)
    except Mismatch as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
