"""The driver with the real Mini-SWE-Agent against a scripted OpenAI-style server, through run_eval.

Runs where Mini-SWE-Agent is installed, as in the Singularity image; skipped elsewhere.
"""

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest
import run_eval
import swe_agent

pytestmark = pytest.mark.skipif(find_spec("minisweagent") is None, reason="Mini-SWE-Agent is installed in the image")


def call(command: str) -> dict[str, Any]:
    return {"role": "assistant", "content": "Next step.", "tool_calls": [
        {"id": f"call-{abs(hash(command))}", "type": "function",
         "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[dict[str, Any]]]:
    answers = [call("mkdir -p src && printf 42 > src/answer.txt"), call(f"echo {swe_agent.DONE}")]
    sent: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent.append(body)
            message = answers.pop(0) if answers else call(f"echo {swe_agent.DONE}")
            answer = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local")
    monkeypatch.setenv("MODEL_NAME", "served")
    monkeypatch.setenv("MSWEA_GLOBAL_CONFIG_DIR", str(tmp_path / "mini"))
    yield sent
    server.shutdown()


def test_the_agent_changes_the_task_and_its_tokens_are_counted(served: list[dict[str, Any]], tmp_path: Path) -> None:
    (tmp_path / "w01").mkdir()
    (tmp_path / "prompt.txt").write_text("Write 42 to src/answer.txt.", encoding="utf-8")
    check = "import pathlib, sys; sys.exit(0 if pathlib.Path('src/answer.txt').read_text() == '42' else 1)"
    task = {"id": "01", "workdir": "w01", "agent": [sys.executable, swe_agent.__file__, str(tmp_path / "prompt.txt")],
            "test": [sys.executable, "-c", check], "turns": 2, "write_paths": ["src"], "timeout_s": 120}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    out = tmp_path / "results.jsonl"

    run_eval.main(["--manifest", str(tmp_path / "tasks.json"), "--out", str(out), "--label", "served"])

    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["passed"] is True and row["turns_used"] == 1 and row["agent_exit"] == 0
    assert row["input_tokens"] == 200 and row["output_tokens"] == 20
    assert served[0]["model"] == "served" and "Write 42" in json.dumps(served[0]["messages"])
