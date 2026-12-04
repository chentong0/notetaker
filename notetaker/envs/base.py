"""What every environment provides, and what it returns for one task episode."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Episode:
    task_id: str
    messages: list[dict] = field(default_factory=list)  # task, actions and observations, for the notebook model
    feedback: str = ""                                   # environment's verdict, for the notebook model
    success: bool = False                                # RL reward (strict, binary)
    pass_rate: float = 0.0                               # partial credit where the env has it (AppWorld)


class Env:
    """Base class. Subclasses implement ``solve`` and either ``task_ids`` or ``sample_stream``.

    The frozen task model runs greedy with hidden reasoning disabled and at most 4,096 tokens per
    response on every benchmark (paper, Appendix B).
    """

    name = "base"
    task_thinking = False
    task_max_tokens = 4096
    budget = (16_384, "bytes")  # notebook limit

    def task_ids(self, split: str) -> list[str]:
        raise NotImplementedError

    def sample_stream(self, split: str, n: int, rng: random.Random, index: int = 0) -> list[str]:
        """An ordered stream of ``n`` tasks. ``index`` numbers the stream (used to balance groups)."""
        pool = sorted(self.task_ids(split))
        if n <= len(pool):
            return rng.sample(pool, n)
        return [rng.choice(pool) for _ in range(n)]

    def solve(self, task_id: str, notebook: str, chat) -> Episode:
        raise NotImplementedError
