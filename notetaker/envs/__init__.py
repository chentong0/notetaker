"""Environment registry. Each environment exposes ``task_ids(split)`` and
``solve(task_id, notebook, chat) -> Episode``, running its own task-agent loop."""

from __future__ import annotations


def make_env(name: str, **kwargs):
    if name == "alfworld":
        from notetaker.envs.alfworld import ALFWorld
        return ALFWorld(**kwargs)
    if name == "minigrid":
        from notetaker.envs.minigrid import MiniGrid
        return MiniGrid(**kwargs)
    if name == "appworld":
        from notetaker.envs.appworld import AppWorld
        return AppWorld(**kwargs)
    raise ValueError(f"unknown environment {name!r}; choose alfworld, minigrid or appworld")


ENVS = ("alfworld", "minigrid", "appworld")
