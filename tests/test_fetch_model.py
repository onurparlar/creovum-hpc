"""fetch_model.py against a local stand-in for Hugging Face: pinned revision, resume, and refusal of wrong bytes."""

import hashlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import fetch_model
import pytest

REVISION = "a" * 40
WEIGHTS = bytes(range(256)) * 4096
CONFIG = b'{"model_type": "test"}\n'


def blob_id(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()


class Hub:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {"model.safetensors": WEIGHTS, "config.json": CONFIG}
        self.listed: dict[str, bytes] = dict(self.files)
        self.requests: list[tuple[str, str | None]] = []
        self.cut_after: int | None = None

    def siblings(self) -> list[dict[str, Any]]:
        listed: list[dict[str, Any]] = []
        for name, content in self.listed.items():
            item: dict[str, Any] = {"rfilename": name, "size": len(content), "blobId": blob_id(content)}
            if name.endswith(".safetensors"):
                item["lfs"] = {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content)}
            listed.append(item)
        return listed


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[Hub]:
    state = Hub()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            state.requests.append((self.path, self.headers.get("Range")))
            if self.path == f"/api/models/org/model/revision/{REVISION}?blobs=true":
                self.reply(200, json.dumps({"siblings": state.siblings()}).encode())
                return
            prefix = f"/org/model/resolve/{REVISION}/"
            if not self.path.startswith(prefix):
                self.reply(404, b"")
                return
            name = self.path.removeprefix(prefix)
            content = state.files[name]
            asked = self.headers.get("Range")
            start = int(asked.removeprefix("bytes=").rstrip("-")) if asked else 0
            body = content[start:]
            if state.cut_after is not None and name.endswith(".safetensors"):
                body, state.cut_after = body[:state.cut_after], None
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True
                return
            self.reply(206 if start else 200, body)

        def reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(fetch_model, "ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    yield state
    server.shutdown()


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    path = tmp_path / "test.env"
    path.write_text(f'HF_ID=org/model\nHF_REVISION={REVISION}\nLABEL=test-model\nSERVE_ARGS="--a 1\n --b 2"\n')
    return path


def sums(target: Path) -> dict[str, str]:
    return {name: digest for digest, name in (line.split("  ") for line in (target / "SHA256SUMS").read_text().splitlines())}


def test_a_model_is_fetched_at_its_revision_and_listed_with_its_digests(hub: Hub, profile: Path, tmp_path: Path) -> None:
    target = fetch_model.fetch(profile, tmp_path / "models")
    assert target == tmp_path / "models" / "test-model"
    assert (target / "model.safetensors").read_bytes() == WEIGHTS and (target / "config.json").read_bytes() == CONFIG
    assert sums(target) == {"config.json": hashlib.sha256(CONFIG).hexdigest(),
                            "model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()}
    assert (target / "MODEL").read_text() == f"org/model@{REVISION}\n"
    assert not list(target.glob("*.part"))


def test_an_interrupted_download_continues_where_it_stopped(hub: Hub, profile: Path, tmp_path: Path) -> None:
    hub.cut_after = 100_000
    with pytest.raises(fetch_model.Mismatch):
        fetch_model.fetch(profile, tmp_path)
    hub.requests.clear()
    (tmp_path / "test-model" / "model.safetensors.part").write_bytes(WEIGHTS[:100_000])
    target = fetch_model.fetch(profile, tmp_path)
    assert (target / "model.safetensors").read_bytes() == WEIGHTS
    assert (f"/org/model/resolve/{REVISION}/model.safetensors", "bytes=100000-") in hub.requests


def test_a_second_run_downloads_nothing_that_is_already_right(hub: Hub, profile: Path, tmp_path: Path) -> None:
    fetch_model.fetch(profile, tmp_path)
    hub.requests.clear()
    fetch_model.fetch(profile, tmp_path)
    assert all("/resolve/" not in path for path, _ in hub.requests)


def test_bytes_that_do_not_match_the_listing_are_refused_and_no_sums_are_written(
    hub: Hub, profile: Path, tmp_path: Path,
) -> None:
    hub.files["model.safetensors"] = WEIGHTS[:-1] + b"\x00"
    assert fetch_model.main([str(profile), str(tmp_path)]) == 1
    assert not (tmp_path / "test-model" / "SHA256SUMS").exists()
    assert not (tmp_path / "test-model" / "model.safetensors").exists()
    hub.files["model.safetensors"] = WEIGHTS
    hub.files["config.json"] = CONFIG.replace(b"test", b"tset")
    (tmp_path / "test-model" / "config.json").unlink()
    assert fetch_model.main([str(profile), str(tmp_path)]) == 1
    assert not (tmp_path / "test-model" / "SHA256SUMS").exists()


def test_a_profile_without_a_full_revision_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "loose.env"
    path.write_text("HF_ID=org/model\nHF_REVISION=main\nLABEL=x\n")
    with pytest.raises(SystemExit):
        fetch_model.profile(path)


def test_the_shipped_profiles_name_a_pinned_model_and_its_vllm_flags() -> None:
    root = Path(__file__).resolve().parents[1] / "models"
    profiles = sorted(root.glob("*.env"))
    assert len(profiles) >= 2
    for path in profiles:
        values = fetch_model.profile(path)
        assert values["LABEL"] == path.stem
        text = path.read_text()
        assert "--tool-call-parser" in text and "--max-model-len" in text, path.name
