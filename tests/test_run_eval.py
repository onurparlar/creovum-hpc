import json
import sys
from pathlib import Path

import pytest
import run_eval

PY = sys.executable


def _manifest(tmp_path: Path, tasks: list[dict[str, object]]) -> Path:
    for task in tasks:
        (tmp_path / str(task["workdir"])).mkdir(parents=True, exist_ok=True)
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    return path


def _task(task_id: str, agent: str, test: str, timeout_s: int = 30) -> dict[str, object]:
    return {
        "id": task_id,
        "workdir": f"w{task_id}",
        "agent": [PY, "-c", agent],
        "test": [PY, "-c", test],
        "timeout_s": timeout_s,
    }


def test_records_pass_and_fail(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        [
            _task("01", "pass", "pass"),
            _task("02", "pass", "raise SystemExit(1)"),
        ],
    )
    out = tmp_path / "results.jsonl"

    summary = run_eval.main(["--manifest", str(manifest), "--out", str(out), "--label", "m"])

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["01", "02"]
    assert [r["passed"] for r in rows] == [True, False]
    assert all(r["label"] == "m" for r in rows)
    assert summary == {"total": 2, "passed": 1}


def test_agent_timeout_fails_without_running_tests(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        [_task("01", "import time; time.sleep(5)", "pass", timeout_s=1)],
    )
    out = tmp_path / "results.jsonl"

    run_eval.main(["--manifest", str(manifest), "--out", str(out), "--label", "m"])

    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["timed_out"] is True
    assert row["test_exit"] is None
    assert row["passed"] is False


def test_refuses_to_overwrite_results(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [_task("01", "pass", "pass")])
    out = tmp_path / "results.jsonl"
    out.write_text("old\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        run_eval.main(["--manifest", str(manifest), "--out", str(out), "--label", "m"])

    assert out.read_text(encoding="utf-8") == "old\n"
