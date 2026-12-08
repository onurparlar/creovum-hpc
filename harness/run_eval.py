"""Run each benchmark task's agent command, then its acceptance test.

Writes one JSON line per task. Failed and timed-out tasks stay in the results.
Standard library only, so it runs unchanged inside the Singularity image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path, timeout_s: int) -> tuple[int | None, float]:
    started = time.monotonic()
    try:
        code: int | None = subprocess.run(cmd, cwd=cwd, timeout=timeout_s, check=False).returncode
    except subprocess.TimeoutExpired:
        code = None
    return code, round(time.monotonic() - started, 3)


def _diff_sha256(workdir: Path) -> str | None:
    if not (workdir / ".git").exists():
        return None
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=workdir, capture_output=True, check=False)
    return hashlib.sha256(diff.stdout).hexdigest() if diff.returncode == 0 else None


def run_task(task: dict[str, Any], base: Path, label: str) -> dict[str, Any]:
    workdir = (base / task["workdir"]).resolve()
    timeout_s = int(task.get("timeout_s", 600))
    agent_exit, agent_s = _run(task["agent"], workdir, timeout_s)
    timed_out = agent_exit is None
    test_exit, test_s = (None, 0.0) if timed_out else _run(task["test"], workdir, timeout_s)
    return {
        "id": task["id"],
        "label": label,
        "agent_exit": agent_exit,
        "agent_seconds": agent_s,
        "timed_out": timed_out,
        "test_exit": test_exit,
        "test_seconds": test_s,
        "passed": test_exit == 0,
        "diff_sha256": _diff_sha256(workdir),
    }


def main(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True, help="model or agent name recorded with each row")
    args = parser.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    tasks = json.loads(args.manifest.read_text(encoding="utf-8"))["tasks"]
    base = args.manifest.resolve().parent

    passed = 0
    with args.out.open("x", encoding="utf-8") as out:
        for task in tasks:
            row = run_task(task, base, args.label)
            passed += row["passed"]
            out.write(json.dumps(row) + "\n")
            out.flush()
    summary = {"total": len(tasks), "passed": passed}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
