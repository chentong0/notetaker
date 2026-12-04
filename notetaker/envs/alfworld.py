"""Text-only ALFWorld: one admissible command per turn, binary success.

Train on task types 1-3, test on the unseen types 4-6 (held-out task types, as in the paper).
Needs `pip install alfworld` and `alfworld-download`; set ALFWORLD_DATA.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
from collections import defaultdict
from pathlib import Path

from notetaker.envs.base import Env, Episode

TASK_TYPES = {
    1: "pick_and_place_simple", 2: "look_at_obj_in_light", 3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep", 5: "pick_cool_then_place_in_recep", 6: "pick_two_obj_and_place",
}
# Split by task type; each draws from every source folder (deduplicated by ALFRED task_id).
SPLITS = {"train": (1, 2, 3), "test": (4, 5, 6)}

SYSTEM = """\
You control an agent in the text-only ALFWorld household environment. On every turn, return
exactly one command copied from the current observation's `valid_actions` list and nothing else.
One response executes one environment action. You have at most {max_turns} action turns.
Do not include analysis, an `assistant:` or `action:` prefix, JSON, quotes, or a code fence.

Typical commands navigate to a receptacle, open or close it, take an object, put an object in or
on a receptacle, inspect inventory, look, examine an object under a light, or use an appliance to
clean, heat, or cool an object. Object numbers matter. Always copy the complete command exactly
from `valid_actions`; never invent a command or combine two commands in one response.

The task succeeds only when the requested final world state has been reached. Continue until the
environment reports success. Failed or redundant actions consume turns.

The protocol above is fixed. Use the notepad below only for learned strategy.

Notepad:
{notebook}"""

USER = """\
Task: {instruction}

Initial observation:
```json
{observation}
```

Return the first command only."""

# The fixed protocol summary that ends every feedback (paper, Appendix C.1).
PROTOCOL = ("Protocol: one admissible command per turn, copied exactly from valid_actions; at most "
            "{max_turns} action turns; the task succeeds only when the requested final world state is "
            "reached. Invalid responses consume a turn without changing state.")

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


ROOMS = {"kitchen": range(1, 31), "living_room": range(201, 231), "bedroom": range(301, 331),
         "bathroom": range(401, 431)}  # ALFRED FloorPlan numbering
BLOCK = 8        # tasks per same-scene block when scenes are too small to fill a stream
MIN_SCENES = 10  # single-scene streams need at least this many large-enough scenes (a 10-stream panel)


def room(scene_id: int) -> str:
    return next(name for name, ids in ROOMS.items() if scene_id in ids)


def scene(task_id: str) -> int:
    """FloorPlan number of a task: the last field of its directory name (e.g. ...-Desk-310)."""
    return int(task_id.split("/")[1].rsplit("-", 1)[-1])


def _type_id(task_id: str) -> int:
    name = task_id.split("/")[1].split("-", 1)[0]
    return next(t for t, n in TASK_TYPES.items() if n == name)


def _round_robin(tasks: list[str], n: int, rng: random.Random) -> list[str]:
    """``n`` distinct tasks, spread evenly over the task types present, in random order."""
    by_type = defaultdict(list)
    for t in sorted(tasks):
        by_type[_type_id(t)].append(t)
    pools = [rng.sample(v, len(v)) for _, v in sorted(by_type.items())]
    rng.shuffle(pools)
    out = []
    while len(out) < n and any(pools):
        for pool in pools:
            if pool and len(out) < n:
                out.append(pool.pop())
    rng.shuffle(out)
    return out


class ALFWorld(Env):
    name = "alfworld"
    # The ALFWorld task model thinks, with 1,024 tokens per turn (the configuration behind the
    # paper's ALFWorld numbers); the reasoning parser keeps the thinking out of the command.
    task_thinking, task_max_tokens = True, 1024

    def __init__(self, data_root: str | None = None, max_turns: int = 50):
        self.root = Path(data_root or os.environ["ALFWORLD_DATA"]) / "json_2.1.1"
        self.max_turns = max_turns
        self._catalog: list[str] | None = None

    def catalog(self) -> list[str]:
        """Every usable game, one per ALFRED task: solvable, no movable/sliced variants, and
        deduplicated by trajectory ``task_id`` across train, valid_train, valid_seen, valid_unseen."""
        cache = self.root / "notetaker_catalog.json"  # building it parses ~8k game files once
        if self._catalog is None and cache.is_file():
            self._catalog = json.loads(cache.read_text())
        if self._catalog is None:
            seen, games = set(), []
            for source in ("train", "valid_train", "valid_seen", "valid_unseen"):
                for traj in sorted((self.root / source).glob("*/*/traj_data.json")):
                    game = traj.with_name("game.tw-pddl")
                    if not game.is_file() or "movable" in str(traj) or "Sliced" in str(traj):
                        continue
                    if not json.loads(game.read_text()).get("solvable", False):
                        continue
                    task_id = json.loads(traj.read_text())["task_id"]
                    if task_id not in seen:
                        seen.add(task_id)
                        games.append(str(traj.parent.relative_to(self.root)))
            self._catalog = games
            try:
                cache.write_text(json.dumps(games))
            except OSError:
                pass
        return self._catalog

    def task_ids(self, split: str) -> list[str]:
        allowed = SPLITS[split]
        return [t for t in self.catalog() if _type_id(t) in allowed]

    def _scenes(self, split: str) -> dict[int, list[str]]:
        by_scene = defaultdict(list)
        for t in self.task_ids(split):
            by_scene[scene(t)].append(t)
        return by_scene

    def sample_stream(self, split: str, n: int, rng: random.Random, index: int = 0) -> list[str]:
        """A stream of distinct tasks, built from same-FloorPlan units.

        If at least ``MIN_SCENES`` scenes have ``n`` eligible tasks, the stream is one such scene
        (stream ``index`` takes them in a fixed shuffled order, so streams use different scenes), with
        its tasks spread over the task types: 40-task Test streams and 9-task RL segments. Otherwise
        (40-task Train streams: only one Train scene is that large) it chains ``BLOCK``-task
        same-scene blocks from different scenes, one per room type in turn.
        """
        by_scene = self._scenes(split)
        big = sorted(s for s, tasks in by_scene.items() if len(tasks) >= n)
        if len(big) >= MIN_SCENES:
            random.Random(f"alfworld:{split}:scenes:{n}").shuffle(big)
            return _round_robin(by_scene[big[index % len(big)]], n, rng)

        by_room = defaultdict(list)
        for s, tasks in sorted(by_scene.items()):
            if len(tasks) >= BLOCK:
                by_room[room(s)].append(s)
        rooms = sorted(by_room)
        order = random.Random(f"alfworld:{split}:rooms").sample(rooms, len(rooms))
        for r in rooms:
            random.Random(f"alfworld:{split}:{r}").shuffle(by_room[r])
        # Stream i takes the i-th scene of every room in turn; further blocks come from the end of a
        # room's list (rooms rotating with i), so the first streams use disjoint scenes.
        blocks, used = [], set()
        for k in range(-(-n // BLOCK)):
            r = order[(k + index) % len(order)] if k >= len(order) else order[k]
            candidates = by_room[r]
            pos = index + k // len(order) if k < len(order) else len(candidates) - 1 - (index + k) // len(order)
            s = candidates[pos % len(candidates)]
            if s in used:
                s = next((c for c in candidates if c not in used), None)
                if s is None:
                    raise ValueError(f"not enough ALFWorld scenes for a {n}-task {split} stream")
            used.add(s)
            blocks.append(_round_robin(by_scene[s], BLOCK, rng))
        rng.shuffle(blocks)
        return [t for block in blocks for t in block][:n]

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

            first = observe(self.max_turns)
            messages = [{"role": "system", "content": SYSTEM.format(max_turns=self.max_turns, notebook=notebook)},
                        {"role": "user", "content": USER.format(instruction=instruction, observation=first)}]
            trace = [{"role": "user", "content": f"Task: {instruction}\n{first}"}]
            won, score, executed = False, 0.0, 0
            ending = f"The agent reached the {self.max_turns}-turn evaluation limit."
            for turn in range(1, self.max_turns + 1):
                reply = chat(messages)["content"]
                messages.append({"role": "assistant", "content": reply})
                action = _match_action(reply, list(map(str, state.admissible_commands)))
                if action is None:
                    obs = "Invalid response: return exactly one command from valid_actions.\n"
                else:
                    with _TEXTWORLD_LOCK:
                        state, score, done = env.step(action)
                    executed += 1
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
        outcome = "SUCCESS" if won else "FAIL"
        feedback = (f"ALFWorld binary outcome: {outcome}. Executed {executed} admissible actions and received "
                    f"cumulative native reward {score:g}.\n"
                    f"Final environment feedback: {str(state.feedback).strip()}\n"
                    f"Episode outcome: {outcome}. {ending}\n" + PROTOCOL.format(max_turns=self.max_turns))
        return Episode(task_id, trace, feedback, won, float(won))
