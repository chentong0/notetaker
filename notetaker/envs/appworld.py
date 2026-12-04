"""AppWorld: the agent writes Python against app APIs in a REPL; scored by AppWorld's unit tests.

AppWorld needs its own virtualenv, so this talks HTTP to AppWorld's environment servers. Start one
server per parallel episode in the AppWorld venv:

    APPWORLD_ROOT=/path appworld serve environment --port 8000   # 8001, 8002, ...

and pass their URLs. Splits: train (90 tasks), dev, test_normal (168), test_challenge (417).
"""

from __future__ import annotations

import json
import os
import queue
import re
import uuid
from pathlib import Path

import requests

from notetaker.envs.base import Env, Episode

NOTEBOOK_TURN = """\
Your notepad is below. It holds everything you have learned from previous tasks. Read it
carefully and follow it throughout this task.
<notepad>
{notebook}
</notepad>"""

PROTOCOL_TURN = """\
I am your supervisor, and you are an AI Assistant whose job is to complete my day-to-day tasks fully autonomously.
To do this, you will need to interact with app(s) (e.g., spotify, venmo etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code, the environment will execute it and show you the result, based on which, you will write python code for the next step and so on, until you've achieved the goal. This environment will let you interact with app(s) using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.
```python
print(apis.api_docs.show_app_descriptions())
```

# To get the list of APIs under any app listed above, e.g. spotify
```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```

# To get the specification of a particular api, e.g. spotify app's login api
```python
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
```

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that I will execute, to solve the task."""

TASK_TURN = """\
Using these APIs, now generate code to solve the actual task:

My name is: {first_name} {last_name}. My personal email is {email} and phone number is {phone_number}.
Task: {instruction}"""


def prompt_messages(notebook: str, instruction: str, user: dict) -> list[dict]:
    """The task model's opening turns (paper, Appendix C.3.1)."""
    return [{"role": "user", "content": NOTEBOOK_TURN.format(notebook=notebook)},
            {"role": "user", "content": PROTOCOL_TURN},
            {"role": "user", "content": TASK_TURN.format(instruction=instruction, **user)}]


_CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)  # an unclosed block is not executed
MAX_OUTPUT_CHARS = 20_000


class AppWorld(Env):
    name = "appworld"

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
        messages = prompt_messages(notebook, instruction, user)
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
                try:
                    output = str(post("/execute", code=code))
                except requests.HTTPError as e:  # e.g. the server cannot JSON-encode an odd output value
                    if e.response is None or e.response.status_code != 500:
                        raise
                    output = "Execution failed: the environment could not return the output of this code."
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
