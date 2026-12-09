"""Coding agent for one benchmark turn: Mini-SWE-Agent against the model that vLLM serves on the node.

    python3 swe_agent.py PROMPT_FILE      run in the task's working folder

Reads OPENAI_BASE_URL, OPENAI_API_KEY and MODEL_NAME (set by slurm/eval.sbatch) and CREOVUM_TURN, CREOVUM_FEEDBACK and
CREOVUM_USAGE (set by run_eval.py). Commands run in the working folder with no network. Exit 0 when the model says the
task is done, 1 when it stops for any other reason, 2 when it is not set up.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

DONE = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
STEPS = 40
COMMAND_SECONDS = 120
TURN_SECONDS = 600
SYSTEM = f"""You are a careful software engineer working in a project folder through the bash tool.
Every reply calls the bash tool with one command, which runs in the project folder without network access; then you
see its output. Each command starts in a new shell, so cd and variables do not carry over. Change files with standard
tools such as sed, python3 or cat > file <<'EOF'. Run the project's tests. You have {STEPS} commands at most, so
finish well before that. When the task is done, call the bash tool with the command: echo {DONE}"""


def task_text(prompt: str, feedback: str) -> str:
    if not feedback.strip():
        return prompt
    return f"{prompt}\n\nYour previous change was not accepted. Keep what is right and fix this:\n{feedback.rstrip()}"


def finished(output: str, code: int | None) -> bool:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return code == 0 and bool(lines) and DONE in (lines[0], lines[-1])


def _field(value: object, key: str) -> object:
    return cast("dict[str, object]", value).get(key) if isinstance(value, dict) else None


def usage(messages: list[dict[str, Any]]) -> dict[str, int]:
    given = written = 0
    found = False
    for message in messages:
        counts = _field(_field(message.get("extra"), "response"), "usage")
        prompt, completion = _field(counts, "prompt_tokens"), _field(counts, "completion_tokens")
        if prompt is not None or completion is not None:
            found = True
            given += int(str(prompt or 0))
            written += int(str(completion or 0))
    return {"input": given, "output": written} if found else {}


class Shell:
    """Mini-SWE-Agent's environment interface: one shell command at a time in the working folder."""

    def __init__(self, workdir: Path, seconds: float = COMMAND_SECONDS) -> None:
        self.workdir, self.seconds = workdir, seconds

    def execute(self, action: dict[str, Any], cwd: str = "", *, timeout: float | None = None) -> dict[str, Any]:
        limit = timeout or self.seconds
        try:
            done = subprocess.run(["sh", "-c", str(action.get("command", ""))], cwd=self.workdir, timeout=limit,
                                  capture_output=True, text=True, check=False)
            output, code = done.stdout + done.stderr, done.returncode
        except subprocess.TimeoutExpired as stopped:
            output = (stopped.stdout or b"").decode(errors="replace") if isinstance(stopped.stdout, bytes) else ""
            return {"output": output, "returncode": -1,
                    "exception_info": f"The command was stopped after {limit:.0f} seconds."}
        if finished(output, code):
            from minisweagent.exceptions import Submitted  # pyright: ignore

            raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted", "submission": ""}})
        return {"output": output, "returncode": code, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def serialize(self) -> dict[str, Any]:
        return {}


def main(argv: list[str]) -> int:
    missing = [name for name in ("OPENAI_BASE_URL", "MODEL_NAME") if not os.environ.get(name)]
    if len(argv) != 2 or missing:
        print(f"usage: swe_agent.py PROMPT_FILE; missing: {', '.join(missing) or 'PROMPT_FILE'}", file=sys.stderr)
        return 2
    feedback_file = os.environ.get("CREOVUM_FEEDBACK")
    feedback = Path(feedback_file).read_text(encoding="utf-8") if feedback_file else ""
    task = task_text(Path(argv[1]).read_text(encoding="utf-8"), feedback)
    # Mini-SWE-Agent writes its settings below the home folder; LiteLLM would fetch its price list from the internet.
    os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", "/tmp/creovum-mini")
    os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from minisweagent.agents.default import DefaultAgent  # pyright: ignore
    from minisweagent.models.litellm_model import LitellmModel  # pyright: ignore

    model = LitellmModel(  # pyright: ignore
        model_name=f"openai/{os.environ['MODEL_NAME']}", cost_tracking="ignore_errors",
        model_kwargs={"api_base": os.environ["OPENAI_BASE_URL"], "api_key": os.environ.get("OPENAI_API_KEY", "local"),
                      "drop_params": True},
    )
    agent = DefaultAgent(  # pyright: ignore
        model, Shell(Path.cwd()), system_template=SYSTEM, instance_template="{{ task }}", step_limit=STEPS,
        wall_time_limit_seconds=TURN_SECONDS, cost_limit=0,
    )
    status = "error"
    try:
        status = str(agent.run(task).get("exit_status"))  # pyright: ignore
    finally:
        spent = usage(list(agent.messages))  # pyright: ignore
        usage_file = os.environ.get("CREOVUM_USAGE")
        if usage_file and spent:
            Path(usage_file).write_text(json.dumps(spent), encoding="utf-8")
    print(json.dumps({"exit_status": status, **spent}))
    return 0 if status == "Submitted" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
