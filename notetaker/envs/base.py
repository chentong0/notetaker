"""What every environment returns for one task episode."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Episode:
    task_id: str
    messages: list[dict] = field(default_factory=list)  # task, actions and observations, for the notebook model
    feedback: str = ""                                   # environment's verdict, for the notebook model
    success: bool = False                                # RL reward (strict, binary)
    pass_rate: float = 0.0                               # partial credit where the env has it (AppWorld)
