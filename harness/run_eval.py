"""Run each benchmark task's agent command, then its acceptance test.

Writes one JSON line per task. Failed and timed-out tasks stay in the results.
Standard library only, so it runs unchanged inside the Singularity image.

A task may allow several turns. After a failed test the agent runs again and finds the end of the test output in the
file named by CREOVUM_FEEDBACK; CREOVUM_TURN counts the turns from 1. Paths listed under "protect", such as the
acceptance tests, are put back to their originals before every test run, so an agent cannot pass by editing them.
With "write_paths", a change anywhere else fails the task. An agent may write {"input": n, "output": n} token counts
to the file named by CREOVUM_USAGE; they are added up over the turns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

# The end of the test output that the next turn is shown.
FEEDBACK_CHARS = 4000


def _run(cmd: list[str], cwd: Path, timeout_s: int, env: dict[str, str] | None = None,
         capture: bool = False) -> tuple[int | None, float, str]:
    started = time.monotonic()
    output = ""
    try:
        done = subprocess.run(cmd, cwd=cwd, timeout=timeout_s, check=False, env=env, text=True,
                              stdout=subprocess.PIPE if capture else None,
                              stderr=subprocess.STDOUT if capture else None)
        code: int | None = done.returncode
        output = done.stdout or ""
    except subprocess.TimeoutExpired:
        code = None
    return code, round(time.monotonic() - started, 3), output


def _files(workdir: Path) -> dict[str, str]:
    """Every file below the working folder, outside Git's own, with its hash."""
    found: dict[str, str] = {}
    for path in sorted(workdir.rglob("*")):
        relative = path.relative_to(workdir)
        if path.is_file() and relative.parts[0] != ".git":
            found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def _under(path: str, roots: list[str]) -> bool:
    return any(path == root.rstrip("/") or path.startswith(root.rstrip("/") + "/") for root in roots)


def _protected(workdir: Path, roots: list[str]) -> dict[str, bytes]:
    return {name: (workdir / name).read_bytes() for name in _files(workdir) if _under(name, roots)}


def _restore(workdir: Path, roots: list[str], originals: dict[str, bytes]) -> None:
    for name in _files(workdir):
        if _under(name, roots) and name not in originals:
            (workdir / name).unlink()
    for name, content in originals.items():
        target = workdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _diff_sha256(workdir: Path) -> str | None:
    if not (workdir / ".git").exists():
        return None
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=workdir, capture_output=True, check=False)
    return hashlib.sha256(diff.stdout).hexdigest() if diff.returncode == 0 else None


def _pack(workdir: Path, target: Path) -> str:
    """The working folder as the product, without Git's data, and the hash of the archive."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "x:gz") as packed:
        for name in _files(workdir):
            packed.add(workdir / name, arcname=name)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def run_task(task: dict[str, Any], base: Path, label: str, products: Path | None = None) -> dict[str, Any]:
    workdir = (base / task["workdir"]).resolve()
    timeout_s = int(task.get("timeout_s", 600))
    turns = int(task.get("turns", 1))
    protect: list[str] = list(task.get("protect", []))
    write_paths: list[str] | None = task.get("write_paths")
    originals = _protected(workdir, protect)
    before = _files(workdir)
    scratch = Path(tempfile.mkdtemp(prefix="creovum-task-"))
    feedback, usage = scratch / "feedback.txt", scratch / "usage.json"
    feedback.write_text("", encoding="utf-8")
    row: dict[str, Any] = {
        "id": task["id"], "label": label, "agent_exit": None, "agent_seconds": 0.0, "timed_out": False,
        "test_exit": None, "test_seconds": 0.0, "passed": False, "turns_used": 0, "outside": [],
        "input_tokens": None, "output_tokens": None,
    }
    try:
        for turn in range(1, turns + 1):
            row["turns_used"] = turn
            env = {**os.environ, "CREOVUM_TURN": str(turn), "CREOVUM_FEEDBACK": str(feedback),
                   "CREOVUM_USAGE": str(usage)}
            agent_exit, agent_s, _ = _run(task["agent"], workdir, timeout_s, env)
            row["agent_exit"], row["agent_seconds"] = agent_exit, round(row["agent_seconds"] + agent_s, 3)
            if usage.exists():
                spent = json.loads(usage.read_text(encoding="utf-8") or "{}")
                for key in ("input", "output"):
                    if isinstance(spent.get(key), int):
                        row[f"{key}_tokens"] = (row[f"{key}_tokens"] or 0) + spent[key]
                usage.unlink()
            if agent_exit is None:
                row["timed_out"], row["test_exit"] = True, None
                break
            if write_paths is not None:
                now = _files(workdir)
                changed = {name for name in before.keys() | now.keys() if before.get(name) != now.get(name)}
                row["outside"] = sorted(name for name in changed
                                        if not _under(name, write_paths) and not _under(name, protect))
                if row["outside"]:
                    row["test_exit"] = None
                    break
            _restore(workdir, protect, originals)
            test_exit, test_s, output = _run(task["test"], workdir, timeout_s, capture=True)
            row["test_exit"], row["test_seconds"] = test_exit, round(row["test_seconds"] + test_s, 3)
            if test_exit == 0:
                break
            feedback.write_text(output[-FEEDBACK_CHARS:] if test_exit is not None else "The tests did not finish in time.",
                                encoding="utf-8")
    finally:
        _restore(workdir, protect, originals)
        shutil.rmtree(scratch, ignore_errors=True)
    row["passed"] = row["test_exit"] == 0 and not row["outside"]
    row["diff_sha256"] = _diff_sha256(workdir)
    if products is not None:
        row["product_sha256"] = _pack(workdir, products / f"{task['id']}.tar.gz")
    return row


def main(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True, help="model or agent name recorded with each row")
    parser.add_argument("--products", type=Path, help="folder that keeps each task's working folder as <id>.tar.gz")
    args = parser.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    tasks = json.loads(args.manifest.read_text(encoding="utf-8"))["tasks"]
    base = args.manifest.resolve().parent

    passed = 0
    with args.out.open("x", encoding="utf-8") as out:
        for task in tasks:
            row = run_task(task, base, args.label, args.products)
            passed += row["passed"]
            out.write(json.dumps(row) + "\n")
            out.flush()
    summary = {"total": len(tasks), "passed": passed}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
