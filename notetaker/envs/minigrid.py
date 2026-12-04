"""MiniGrid / BabyAI through the BabyAI text interface (AgentGym style), binary success.

The agent sees a text description of its egocentric view and picks macro actions such as
"go to red ball 1", which expand into primitive moves along a shortest visible path. Train on
BabyAI families, test on held-out MiniGrid families. A task id is "<env id>#<seed>".
Needs `pip install minigrid`.
"""

from __future__ import annotations

import random
import re
from collections import deque

from notetaker.envs.base import Env, Episode

FAMILIES = {
    "train": {
        "goto-multiroom": ["BabyAI-GoTo-v0", "BabyAI-GoToOpen-v0", "BabyAI-GoToObjMaze-v0", "BabyAI-GoToObjMazeOpen-v0",
                           "BabyAI-GoToObjMazeS4R2-v0", "BabyAI-GoToObjMazeS4-v0", "BabyAI-GoToObjMazeS5-v0",
                           "BabyAI-GoToObjMazeS6-v0", "BabyAI-GoToObjMazeS7-v0"],
        "goto-single-room": ["BabyAI-GoToRedBallGrey-v0", "BabyAI-GoToRedBall-v0", "BabyAI-GoToRedBallNoDists-v0",
                             "BabyAI-GoToRedBlueBall-v0", "BabyAI-GoToObj-v0", "BabyAI-GoToObjS4-v0", "BabyAI-GoToObjS6-v1",
                             "BabyAI-GoToLocal-v0", "BabyAI-GoToLocalS5N2-v0", "BabyAI-GoToLocalS6N2-v0",
                             "BabyAI-GoToLocalS6N3-v0", "BabyAI-GoToLocalS6N4-v0", "BabyAI-GoToLocalS7N4-v0",
                             "BabyAI-GoToLocalS7N5-v0", "BabyAI-GoToLocalS8N2-v0", "BabyAI-GoToLocalS8N3-v0",
                             "BabyAI-GoToLocalS8N4-v0", "BabyAI-GoToLocalS8N5-v0", "BabyAI-GoToLocalS8N6-v0",
                             "BabyAI-GoToLocalS8N7-v0"],
        "open-unlocked-door": ["BabyAI-Open-v0", "BabyAI-OpenDoor-v0", "BabyAI-OpenDoorColor-v0", "BabyAI-OpenDoorLoc-v0"],
        "pickup-multiroom": ["BabyAI-Pickup-v0", "BabyAI-UnblockPickup-v0", "BabyAI-PickupAbove-v0",
                             "BabyAI-FindObjS5-v0", "BabyAI-FindObjS6-v0", "BabyAI-FindObjS7-v0"],
        "pickup-single-room": ["BabyAI-PickupLoc-v0", "BabyAI-PickupDist-v0", "BabyAI-OneRoomS8-v0",
                               "BabyAI-OneRoomS12-v0", "BabyAI-OneRoomS16-v0", "BabyAI-OneRoomS20-v0"],
        "sequential-putnext": ["BabyAI-MoveTwoAcrossS5N2-v0", "BabyAI-MoveTwoAcrossS8N9-v0"],
    },
    "test": {
        "compositional-manipulation": ["MiniGrid-UnlockPickup-v0", "MiniGrid-BlockedUnlockPickup-v0",
                                       "MiniGrid-ObstructedMaze-1Dlh-v0", "MiniGrid-PutNear-6x6-N2-v0"],
        "doors-keys": ["MiniGrid-DoorKey-6x6-v0", "MiniGrid-LockedRoom-v0", "MiniGrid-Unlock-v0",
                       "MiniGrid-KeyCorridorS3R2-v0", "MiniGrid-GoToDoor-6x6-v0"],
        "hazards-dynamics": ["MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-DistShift1-v0", "MiniGrid-LavaGapS6-v0",
                             "MiniGrid-Dynamic-Obstacles-Random-6x6-v0"],
        "memory-order": ["MiniGrid-MemoryS9-v0", "MiniGrid-RedBlueDoors-6x6-v0"],
        "navigation-topology": ["MiniGrid-Empty-Random-6x6-v0", "MiniGrid-FourRooms-v0", "MiniGrid-MultiRoom-N4-S5-v1"],
    },
}

NOTEBOOK_TURN = """\
Your notepad is below. It holds everything you have learned from previous tasks. Read it
carefully and follow it throughout this task.
<notepad>
{notebook}
</notepad>"""

_ACTIONS = [
    "turn right", "turn left", "move forward", "go to <obj> <id>", "pick up <obj> <id>",
    "go through <door> <id>: <door> must be an open door.",
    "toggle and go through <door> <id>: <door> can be a closed door or a locked door. If you want to open a "
    "locked door, you need to carry a key that is of the same color as the locked door.",
    "toggle: there is a closed or locked door right in front of you and you can toggle it.",
]
# Spacing as the paper's runs sent it: each bullet ends in " \n\n" except the last.
INSTRUCTION_TURN = (
    "You are an exploration master that wants to finish every goal you are given. Every round I will give you an "
    "observation, and you have to respond an action and your thought based on the observation to finish the given "
    "task. You are placed in a room and you need to accomplish the given goal with actions.\n\n"
    "You can use the following actions: \n\n" + " \n\n".join(f"- {a}" for a in _ACTIONS) + "\n"
    "Your response should use the following format:\nThought:\n<Your Thought>\n\nAction:\n<Your Action>\n\n"
    "Game goal for the entire episode:\n{goal}")

OBSERVATION_TURN = """\
Current observation for turn 1:
{observation}"""

# The fixed scoring-protocol description that ends every feedback (paper, Appendix C.1).
PROTOCOL = ("Scoring protocol: an episode succeeds when the game goal is reached within {max_turns} model "
            "turns. Each macro action expands into several primitive steps, and the environment reward "
            "decreases with the number of primitive steps used. Invalid actions waste a model turn.")

_DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # the egocentric view always faces "up"
_BLOCKING = {"wall", "box", "lava", "ball", "key"}
_DESCRIBED = {"wall", "door", "key", "ball", "box", "goal", "lava"}


def _objects(obs):
    from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT, STATE_TO_IDX

    door_state = {v: k for k, v in STATE_TO_IDX.items()}
    image = obs["image"]
    width, height = image.shape[0], image.shape[1]
    me = (width // 2, height - 1)
    objs = []
    for y in range(height):
        for x in range(width):
            o, c, s = (int(v) for v in image[x, y])
            kind = IDX_TO_OBJECT[o]
            if kind not in _DESCRIBED or (x, y) == me:
                continue
            state = door_state.get(s, "") if kind == "door" else ""
            color = IDX_TO_COLOR[c]
            objs.append({"x": x, "y": y, "kind": kind, "color": color, "state": state,
                         "name": " ".join(p for p in (color, state, kind) if p),
                         "front": me[1] - y, "right": x - me[0]})
    objs.sort(key=lambda o: abs(o["front"]) + abs(o["right"]))
    return width, height, me, objs


def _path(me, target, width, height, objs, arrive):
    """Shortest forward/left/right path to face (or stand on) the target, inside the visible grid."""
    blocked = {(o["x"], o["y"]) for o in objs if o["kind"] in _BLOCKING}
    start = (me[0], me[1], 0)
    parents, queue = {start: None}, deque([start])
    while queue:
        cur = queue.popleft()
        x, y, d = cur
        dx, dy = _DIRS[d]
        if ((x, y) if arrive else (x + dx, y + dy)) == target:
            actions = []
            while parents[cur] is not None:
                cur, a = parents[cur]
                actions.append(a)
            return tuple(reversed(actions))
        for a, nxt in (("forward", (x + dx, y + dy, d)), ("left", (x, y, (d - 1) % 4)), ("right", (x, y, (d + 1) % 4))):
            if 0 <= nxt[0] < width and 0 <= nxt[1] < height and (nxt[0], nxt[1]) not in blocked and nxt not in parents:
                parents[nxt] = (cur, a)
                queue.append(nxt)
    return None


def _view(env, obs, env_id):
    """Text description, {action name: primitive actions} for the current view, and the error
    message for each nameable action that is unavailable right now."""
    width, height, me, objs = _objects(obs)
    carrying = env.unwrapped.carrying
    native = {n for n, v in env.unwrapped.actions.__members__.items() if int(v) < env.action_space.n}
    counts, numbered = {}, []
    # Wording and spacing follow the GridGames text interface the paper evaluated with.
    barriers = sorted((o for o in objs if o["kind"] in {"wall", "box"} and o["right"] == 0), key=lambda o: o["front"])
    if objs:  # anything in view, walls included
        text = "In front of you in this room, you can see several objects: "
    else:
        text = "You cannot see any objects within sight."
    for o in objs:
        if o["kind"] == "wall":
            continue
        counts[o["name"]] = counts.get(o["name"], 0) + 1
        numbered.append((o, counts[o["name"]]))
        side = "" if o["right"] == 0 else f" and {abs(o['right'])} steps to your {'right' if o['right'] > 0 else 'left'}"
        where = f"right in front of you {o['front']} steps away" if not side else f"{o['front']} steps in front of you{side}"
        text += f"There is a {o['name']} {counts[o['name']]} {where}.  "
    text += "The room has walls around you. "
    if barriers:
        text += f"You are facing a {barriers[0]['kind']} {barriers[0]['front']} steps away. "
    text += f"You are carrying a {carrying.color} {carrying.type}." if carrying else "You are not carrying anything."

    def path(o, arrive=False):
        return _path(me, (o["x"], o["y"]), width, height, objs, arrive)

    # Listing order (as in GridGames): turns, move forward, drop, every object's interactions, then
    # every object's "go to", then "check available actions".
    acts, go_to, errors = {}, {}, {}
    no_path = "You cannot {}, as there is no path leading to it."
    if "left" in native:
        acts["turn left"] = ("left",)
    if "right" in native:
        acts["turn right"] = ("right",)
    if "forward" in native and (not barriers or barriers[0]["front"] > 1):
        acts["move forward"] = ("forward",)
    ahead = [o for o in objs if (o["front"], o["right"]) == (1, 0) and o["kind"] not in {"door", "goal"}]
    if carrying and "drop" in native and not ahead:
        acts["drop"] = ("drop",)  # with a door or goal ahead it is listed but does nothing
    elif "drop" in native:
        errors["drop"] = ("You cannot drop the object, as there is already an object in front of you." if carrying
                          else "You cannot drop the object, as you are not carrying anything.")
    pick, doors, goal = {}, {}, {}  # grouped by kind, each in object order
    for o, n in numbered:
        p = path(o)
        label = f"{o['name']} {n}"
        if not carrying and "pickup" in native and o["kind"] not in {"door", "goal"}:
            if p is not None:
                pick[f"pick up {label}"] = p + ("pickup",)
            else:
                errors[f"pick up {label}"] = no_path.format(f"pick up {label}")
        if o["kind"] == "box" and "toggle" in native and p == ():
            cell = env.unwrapped.grid.get(*env.unwrapped.front_pos)
            if getattr(cell, "contains", None) is not None:  # opening a box reveals what it hides
                doors["toggle"] = ("toggle",)
        if o["kind"] == "door" and "toggle" in native:
            through, toggle_through = f"go through {label}", f"toggle and go through {label}"
            if o["state"] == "open":
                if path(o, arrive=True) is not None:
                    doors[through] = path(o, arrive=True)
                else:
                    errors[through] = no_path.format(through)
            elif o["state"] == "closed":
                errors[through] = f"You cannot {through}, as it is closed. You should toggle it first."
            has_key = carrying and carrying.type == "key" and carrying.color == o["color"]
            if o["state"] == "locked" and not has_key:
                errors[toggle_through] = f"You cannot {toggle_through}, as you are not carrying a key."
            elif o["state"] in {"closed", "locked"}:
                if p is not None:
                    doors[toggle_through] = p + ("toggle", "forward")
                    if not p:
                        doors["toggle"] = ("toggle",)
                else:
                    errors[toggle_through] = no_path.format(toggle_through)
        if o["kind"] == "goal":
            if path(o, arrive=True) is not None:
                goal["go to goal"] = path(o, arrive=True)
            else:
                errors["go to goal"] = no_path.format("go to the goal")
        elif p is not None:
            go_to[f"go to {label}"] = p
        else:
            errors[f"go to {label}"] = no_path.format(f"go to {label}")
    for group in (pick, doors, goal, go_to):
        acts.update(group)
    if env_id.startswith("MiniGrid-Dynamic-Obstacles"):  # moving obstacles break open-loop macros
        acts = {k: v for k, v in acts.items() if k in {"turn left", "turn right", "move forward"}}
    if env_id.startswith("MiniGrid-GoToDoor") and "done" in native:
        acts["done"] = ("done",)
    acts["check available actions"] = ()
    return text, acts, {k: v for k, v in errors.items() if k not in acts}


def _act(env, obs, action, acts, errors):
    """Carry out one parsed action. Returns (note or None, obs, reward, primitive steps, over, invalid)."""
    if action == "check available actions":
        return "You can take the following actions: " + ", ".join(acts), obs, 0.0, 0, False, False
    if action == "":
        return "No change in state.", obs, 0.0, 0, False, False
    if action == "move forward" and action not in acts:
        return "There is a barrier in front of you, you can't move forward.", obs, 0.0, 0, False, True
    if action not in acts:
        return errors.get(action, "The action is not recognized. Please check valid actions."), obs, 0.0, 0, False, True
    if not acts[action]:
        return "No change in state.", obs, 0.0, 0, False, False
    u = env.unwrapped
    total, steps, over = 0.0, 0, False
    for primitive in acts[action]:  # stop when a step changes nothing visible
        before = obs["image"].copy()
        obs, reward, terminated, truncated, _ = env.step(u.actions[primitive])
        steps += 1
        total += float(reward)
        over = terminated or truncated
        if over or (obs["image"] == before).all():
            break
    return None, obs, total, steps, over, False


def _listing(acts: dict) -> str:
    return "Available actions: [" + ", ".join(f'"{a}"' for a in acts) + "]"


MULTIPLE = "\0multiple"  # a reply with more than one "Action:" line
MULTIPLE_ERROR = "Error: Only one 'Action' is allowed per response. Please adjust your response."


def _parse_action(reply: str) -> str | None:
    found = re.findall(r"Action:\s*(.*?)(?=\n|$)", reply or "")
    if len(found) > 1:
        return MULTIPLE
    if not found:
        return None
    return " ".join(re.sub(r"[^A-Za-z0-9, ]+", "", found[0]).split()).lower()  # "" for an empty Action


class MiniGrid(Env):
    name = "minigrid"

    def __init__(self, max_turns: int = 20, seeds_per_env: int = 50):
        self.max_turns, self.seeds_per_env = max_turns, seeds_per_env

    def task_ids(self, split: str) -> list[str]:
        """A fixed pool of seeded instances (only used where a flat task list is needed)."""
        rng = random.Random(f"minigrid:{split}")
        return [f"{env_id}#{rng.randrange(2**31)}"
                for ids in FAMILIES[split].values() for env_id in ids for _ in range(self.seeds_per_env)]

    def sample_stream(self, split: str, n: int, rng: random.Random, index: int = 0) -> list[str]:
        """One family per stream (families taken in turn by stream index); each task is a freshly
        seeded instance of one of that family's variants."""
        families = sorted(FAMILIES[split])
        variants = FAMILIES[split][families[index % len(families)]]
        return [f"{rng.choice(variants)}#{rng.randrange(2**31)}" for _ in range(n)]

    def solve(self, task_id: str, notebook: str, chat) -> Episode:
        import gymnasium as gym
        import minigrid  # noqa: F401  (registers the environments)

        env_id, seed = task_id.rsplit("#", 1)
        env = gym.make(env_id)
        obs, _ = env.reset(seed=int(seed))
        goal = obs["mission"].replace("then", "and").replace("after you", "and")
        text, acts, errors = _view(env, obs, env_id)
        observation = f"{text}\n{_listing(acts)}"
        messages = [{"role": "user", "content": NOTEBOOK_TURN.format(notebook=notebook)},
                    {"role": "user", "content": INSTRUCTION_TURN.format(goal=goal)},
                    {"role": "user", "content": OBSERVATION_TURN.format(observation=observation)}]
        trace = [{"role": "user", "content": f"Game goal: {goal}\n{observation}"}]
        success, over, turn = False, False, 0
        total_reward, primitive_steps, invalid = 0.0, 0, 0
        ending = f"The agent reached the {self.max_turns}-turn evaluation limit."
        for turn in range(1, self.max_turns + 1):
            reply = chat(messages)
            messages.append({"role": "assistant", "content": reply["content"]})
            if reply["finish_reason"] == "length":
                ending = "The task agent hit its generation limit before acting."
                break
            action = _parse_action(reply["content"])
            if action == MULTIPLE:
                note, bad = None, True
            else:
                note, obs, reward, steps, over, bad = _act(env, obs, action, acts, errors)
                primitive_steps += steps
                total_reward += reward
                success = success or reward > 0
            invalid += bad
            text, acts, errors = _view(env, obs, env_id)
            done_note = "\n The task is completed." if success else ""
            observation = (MULTIPLE_ERROR if action == MULTIPLE
                           else f"{note or text}{done_note}\n{_listing(acts)}")
            messages.append({"role": "user", "content": observation})
            trace += [{"role": "assistant", "content": action if action and action != MULTIPLE else "[invalid response]"},
                      {"role": "tool", "content": observation}]
            if over:
                ending = f"The environment ended after {turn} model turns."
                break
        env.close()
        status = "terminated" if over else "truncated"
        outcome = "SUCCESS" if success else "FAIL"
        feedback = (f"GridGames episode {status}; reward={total_reward:.6f}; "
                    f"primitive_steps={primitive_steps}; invalid_actions={invalid}\n"
                    f"Episode outcome: {outcome}. {ending}\n"
                    + PROTOCOL.format(max_turns=self.max_turns))
        return Episode(task_id, trace, feedback, success, float(success))
