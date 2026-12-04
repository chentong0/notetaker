"""AppWorld: the agent writes Python against app APIs in a REPL; scored by AppWorld's unit tests.

AppWorld needs its own virtualenv, so this talks HTTP to AppWorld's environment servers. Start one
server per parallel episode in the AppWorld venv:

    APPWORLD_ROOT=/path appworld serve environment --port 8000   # 8001, 8002, ...

and pass their URLs. Splits: train, dev, test_normal, test_challenge.
"""

from __future__ import annotations

import json
import os
import queue
import re
import uuid
from pathlib import Path

import requests

from notetaker.envs.base import Episode

PROMPT = """\
Your notebook is below. It holds everything you have learned from previous tasks. Read it
carefully and follow it throughout this task.

<notebook>
{notebook}
</notebook>

I am your supervisor, and you are an AI assistant whose job is to complete my day-to-day tasks
fully autonomously. You interact with apps (e.g. spotify, venmo) through their APIs on my behalf,
in a multi-step conversation with a Python REPL: you write code, I execute it and show you the
output, and you write the next step, until the goal is achieved.

Three APIs tell you more:

```python
print(apis.api_docs.show_app_descriptions())                                 # available apps
print(apis.api_docs.show_api_descriptions(app_name='spotify'))               # APIs of one app
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))      # one API's spec
```

Now solve the actual task.

My name is: {first_name} {last_name}. My personal email is {email} and phone number is {phone_number}.
Task: {instruction}

Respond every turn with exactly one fenced ```python block and nothing else."""

_CODE = re.compile(r"```python\n(.*?)```", re.DOTALL)  # an unclosed block is not executed
MAX_OUTPUT_CHARS = 20_000


class AppWorld:
    name = "appworld"
    task_thinking, task_max_tokens = False, 4096  # frozen task model settings

    def __init__(self, servers: str | list[str] | None = None, appworld_root: str | None = None,
                 max_turns: int = 20):
        servers = servers or os.environ.get("APPWORLD_SERVERS", "http://localhost:8000")
        if isinstance(servers, str):
            servers = servers.split(",")
        self.free: queue.Queue[str] = queue.Queue()
        for url in servers:  # one episode per server at a time
            self.free.put(url.rstrip("/"))
        self.root = Path(appworld_root or os.environ.get("APPWORLD_ROOT", "."))
        self.max_turns = max_turns

    def task_ids(self, split: str) -> list[str]:
        return (self.root / "data" / "datasets" / f"{split}.txt").read_text().split()

    def solve(self, task_id: str, notebook: str, chat) -> Episode:
        url = self.free.get()
        try:
            return self._episode(url, task_id, notebook, chat)
        finally:
            self.free.put(url)

    def _episode(self, url: str, task_id: str, notebook: str, chat) -> Episode:
        def post(path: str, timeout: float = 600, **body):
            r = requests.post(url + path, json={"task_id": task_id, **body}, timeout=timeout)
            r.raise_for_status()
            return r.json()["output"]

        experiment = f"notetaker/{uuid.uuid4().hex[:12]}"
        info = post("/initialize", timeout=120, experiment_name=experiment)
        user = {k: info.get("supervisor", {}).get(k, "") for k in ("first_name", "last_name", "email", "phone_number")}
        instruction = info.get("instruction", "")
        messages = [{"role": "user", "content": PROMPT.format(notebook=notebook, instruction=instruction, **user)}]
        trace = [{"role": "user", "content": instruction}]
        ending = f"The agent used all {self.max_turns} allowed steps without completing the task."
        try:
            for step in range(1, self.max_turns + 1):
                reply = chat(messages)["content"]
                found = _CODE.search(reply)
                if not found or not found.group(1).strip():
                    ending = f"The agent stopped after {step} steps: its response had no complete Python block."
                    break
                code = found.group(1).strip()
                output = str(post("/execute", code=code))
                if len(output) > MAX_OUTPUT_CHARS:
                    output = output[:MAX_OUTPUT_CHARS] + "\n...[output truncated]"
                messages += [{"role": "assistant", "content": f"```python\n{code}\n```"},
                             {"role": "user", "content": f"Output:\n```\n{output}\n```"}]
                trace += [{"role": "assistant", "content": code}, {"role": "tool", "content": output}]
                if post("/task_completed"):
                    ending = f"The agent completed the task after {step} steps."
                    break
            report = post("/evaluate", experiment_name=experiment, suppress_errors=True, report=True)
        finally:
            post("/close", timeout=30)
        passed, total, success = _parse_report(report)
        feedback = f"{report if isinstance(report, str) else json.dumps(report)}\n\nEpisode ended: {ending}"
        return Episode(task_id, trace, feedback, success, passed / total if total else 0.0)


def _parse_report(report) -> tuple[int, int, bool]:
    """AppWorld returns either a dict or a rendered text report, depending on version."""
    if isinstance(report, dict):
        passed, total = int(report.get("passed", 0) or 0), int(report.get("total", 0) or 0)
        return passed, total, bool(report.get("success", total > 0 and passed == total))
    text = str(report)
    p = re.search(r"Num Passed Tests\s*:\s*(\d+)", text)
    t = re.search(r"Num Total\s+Tests\s*:\s*(\d+)", text)
    passed, total = (int(p.group(1)), int(t.group(1))) if p and t else (0, 0)
    return passed, total, total > 0 and passed == total
