"""Text-only ALFWorld: one admissible command per turn, binary success.

Train on task types 1-3, test on the unseen types 4-6 (held-out task types, as in the paper).
Needs `pip install alfworld` and `alfworld-download`; set ALFWORLD_DATA.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

from notetaker.envs.base import Episode

TASK_TYPES = {
    1: "pick_and_place_simple", 2: "look_at_obj_in_light", 3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep", 5: "pick_cool_then_place_in_recep", 6: "pick_two_obj_and_place",
}
# Split by task type; each draws from every source folder (train, valid_seen, valid_unseen).
SPLITS = {"train": (1, 2, 3), "test": (4, 5, 6)}

PROMPT = """\
You control an agent in the text-only ALFWorld household environment. On every turn, return exactly
one command copied from the current observation's `valid_actions` list and nothing else. One
response executes one action. You have at most {max_turns} action turns. Do not add analysis,
prefixes, JSON, quotes or a code fence.

Typical commands go to a receptacle, open or close it, take an object, put an object in or on a
receptacle, look, examine an object under a light, or use an appliance to clean, heat or cool an
object. Object numbers matter. The task succeeds only when the requested final state is reached.

The protocol above is fixed. Use the notebook below only for learned strategy.

Notebook:
{notebook}

Task: {instruction}

Initial observation:
{observation}

Return the first command only."""

_TEXTWORLD_LOCK = threading.RLock()  # TextWorld's parser is not thread-safe
_TASK_RE = re.compile(r"Your task is to:\s*(.+?)(?:\n|$)", re.IGNORECASE)


def _match_action(reply: str, valid: list[str]) -> str | None:
    lookup = {a.casefold(): a for a in valid}
    text = reply.strip().strip("`").strip()
    for line in [text, *reversed(text.splitlines())]:
        line = re.sub(r"^(?:action|command)\s*:\s*", "", line.strip(), flags=re.I).strip("`\"'")
        if line.casefold() in lookup:
            return lookup[line.casefold()]
    return None


class ALFWorld:
    name = "alfworld"
    task_thinking, task_max_tokens = True, 1024  # the paper pins ALFWorld to these

    def __init__(self, data_root: str | None = None, max_turns: int = 50):
        self.root = Path(data_root or os.environ["ALFWORLD_DATA"]) / "json_2.1.1"
        self.max_turns = max_turns

    def task_ids(self, split: str) -> list[str]:
        prefixes = tuple(TASK_TYPES[t] for t in SPLITS[split])
        games = sorted(self.root.glob("*/*/*/game.tw-pddl"))
        return [str(g.parent.relative_to(self.root)) for g in games if g.parent.parent.name.startswith(prefixes)]

    def solve(self, task_id: str, notebook: str, chat) -> Episode:
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        with _TEXTWORLD_LOCK:
            env = textworld.start(str(self.root / task_id / "game.tw-pddl"), request_infos=infos,
                                  wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])
            state = env.reset()
        try:
            match = _TASK_RE.search(str(state.feedback))
            instruction = match.group(1).strip() if match else str(state.feedback).strip().splitlines()[-1]

            def observe(turns_left: int) -> str:
                return json.dumps({"feedback": str(state.feedback).strip(),
                                   "valid_actions": sorted(map(str, state.admissible_commands)),
                                   "turns_remaining": turns_left}, ensure_ascii=False)

            messages = [{"role": "user", "content": PROMPT.format(
                max_turns=self.max_turns, notebook=notebook, instruction=instruction,
                observation=observe(self.max_turns))}]
            trace = [{"role": "user", "content": instruction}]
            won, ending = False, f"The agent used all {self.max_turns} turns without succeeding."
            for turn in range(1, self.max_turns + 1):
                reply = chat(messages)["content"]
                messages.append({"role": "assistant", "content": reply})
                action = _match_action(reply, list(map(str, state.admissible_commands)))
                if action is None:
                    obs = "Invalid response: return exactly one command from valid_actions.\n"
                else:
                    with _TEXTWORLD_LOCK:
                        state, _, done = env.step(action)
                    won = bool(getattr(state, "won", False))
                    obs = ""
                obs += observe(self.max_turns - turn)
                messages.append({"role": "user", "content": obs + "\nReturn the next command only."})
                trace += [{"role": "assistant", "content": action or reply},
                          {"role": "tool", "content": obs}]
                if won or (action is not None and done):
                    ending = f"The environment ended after {turn} turns."
                    break
        finally:
            env.close()
        feedback = (f"ALFWorld outcome: {'PASS' if won else 'FAIL'}. {ending} "
                    f"Final environment feedback: {str(state.feedback).strip()}")
        return Episode(task_id, trace, feedback, won, float(won))
