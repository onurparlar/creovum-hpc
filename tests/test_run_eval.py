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


def _row(tmp_path: Path, task: dict[str, object], *extra: str) -> dict[str, object]:
    manifest = _manifest(tmp_path, [task])
    out = tmp_path / "results.jsonl"
    run_eval.main(["--manifest", str(manifest), "--out", str(out), "--label", "m", *extra])
    return json.loads(out.read_text(encoding="utf-8"))


# The agent passes only on its second turn, and only if it was told why the first one failed.
SECOND_TURN = (
    "import os, pathlib\n"
    "turn = int(os.environ['CREOVUM_TURN'])\n"
    "told = pathlib.Path(os.environ['CREOVUM_FEEDBACK']).read_text()\n"
    "pathlib.Path('src').mkdir(exist_ok=True)\n"
    "pathlib.Path('src/answer.txt').write_text('42' if turn == 2 and 'want 42' in told else 'no')\n"
)
CHECK = "import pathlib, sys\nok = pathlib.Path('src/answer.txt').read_text() == '42'\nprint('want 42'); sys.exit(0 if ok else 1)"


def test_a_failed_turn_is_told_why_and_tried_again(tmp_path: Path) -> None:
    row = _row(tmp_path, {**_task("01", SECOND_TURN, CHECK), "turns": 3, "write_paths": ["src"]})
    assert row["passed"] is True and row["turns_used"] == 2


def test_the_turns_stop_at_the_limit(tmp_path: Path) -> None:
    row = _row(tmp_path, {**_task("01", "pass", "raise SystemExit(1)"), "turns": 2})
    assert row["passed"] is False and row["turns_used"] == 2


def test_tests_are_restored_before_they_are_judged(tmp_path: Path) -> None:
    work = tmp_path / "w01" / "tests"
    work.mkdir(parents=True)
    (work / "check.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    cheat = "import pathlib; pathlib.Path('tests/check.py').write_text('pass')"
    row = _row(tmp_path, {**_task("01", cheat, ""), "test": [PY, "tests/check.py"], "protect": ["tests"]})
    assert row["passed"] is False
    assert (work / "check.py").read_text(encoding="utf-8") == "raise SystemExit(1)\n"


def test_a_change_outside_the_write_paths_fails_the_task(tmp_path: Path) -> None:
    outside = "import pathlib; pathlib.Path('src').mkdir(); pathlib.Path('src/a').write_text('1'); pathlib.Path('other').write_text('x')"
    row = _row(tmp_path, {**_task("01", outside, "pass"), "write_paths": ["src"]})
    assert row["passed"] is False and row["outside"] == ["other"] and row["test_exit"] is None


def test_the_product_is_kept_with_its_hash(tmp_path: Path) -> None:
    import hashlib
    import tarfile

    write = "import pathlib; pathlib.Path('src').mkdir(); pathlib.Path('src/app.py').write_text('print(1)')"
    products = tmp_path / "products"
    row = _row(tmp_path, {**_task("01", write, "pass"), "write_paths": ["src"]}, "--products", str(products))
    archive = products / "01.tar.gz"
    assert row["product_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    with tarfile.open(archive) as packed:
        assert "src/app.py" in packed.getnames()


def test_the_tokens_of_every_turn_are_added_up(tmp_path: Path) -> None:
    spend = "import json, os; json.dump({'input': 100, 'output': 7}, open(os.environ['CREOVUM_USAGE'], 'w'))"
    row = _row(tmp_path, {**_task("01", spend, "raise SystemExit(1)"), "turns": 2})
    assert row["input_tokens"] == 200 and row["output_tokens"] == 14
