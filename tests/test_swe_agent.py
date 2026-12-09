import subprocess
import sys
from pathlib import Path

import swe_agent


def test_the_first_turn_gets_the_task_alone() -> None:
    assert swe_agent.task_text("Fix the parser.", "") == "Fix the parser."


def test_a_later_turn_also_gets_why_the_last_one_failed() -> None:
    text = swe_agent.task_text("Fix the parser.", "FAILED test_zero\n")
    assert text.startswith("Fix the parser.") and "not accepted" in text and text.rstrip().endswith("FAILED test_zero")


def test_the_task_is_done_when_the_first_or_last_line_says_so() -> None:
    assert swe_agent.finished(f"{swe_agent.DONE}\n", 0)
    assert swe_agent.finished(f"ran 3 tests\n{swe_agent.DONE}\n", 0)
    assert not swe_agent.finished(f"{swe_agent.DONE}\n", 1)
    assert not swe_agent.finished("ran 3 tests\n", 0)


def test_tokens_are_added_up_over_every_answer() -> None:
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 100, "completion_tokens": 10}}}},
        {"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 150, "completion_tokens": 5}}}},
    ]
    assert swe_agent.usage(messages) == {"input": 250, "output": 15}
    assert swe_agent.usage([{"role": "user", "content": "task"}]) == {}


def test_a_command_runs_in_the_working_folder_and_is_stopped_in_time(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    shell = swe_agent.Shell(tmp_path, seconds=1)
    assert shell.execute({"command": "cat a.txt"})["output"] == "hello"
    stopped = shell.execute({"command": "sleep 5"})
    assert stopped["returncode"] == -1 and "stopped" in stopped["exception_info"]


def test_without_a_served_model_the_driver_fails_before_calling_anything(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("task", encoding="utf-8")
    done = subprocess.run([sys.executable, str(Path(swe_agent.__file__)), str(prompt)], cwd=tmp_path,
                          env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "OPENAI_BASE_URL" in done.stderr
