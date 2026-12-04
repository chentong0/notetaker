"""Causal accumulated credit for notebook updates.

A group is J trajectories that start from the same notebook and see the same K+1 tasks, so they
differ only in the notebook updates. ``rewards[j][u]`` is the score of the task solved right after
update u of trajectory j.

1. Normalise each reward against the other trajectories at the same position (leave-one-out):
       r~[j][u] = r[j][u] - mean_{i != j} r[i][u]
2. Credit update u with everything that comes after it, since the notebook it wrote is read by
   every later task:
       A[j][u] = sum_{v >= u} gamma^(v-u) * r~[j][v]
3. Rescale the whole group by one standard deviation (no per-position re-centring).
"""

from __future__ import annotations

import math


def causal_advantages(rewards: list[list[float]], gamma: float = 1.0, zscore: bool = True,
                      eps: float = 1e-6) -> list[list[float]]:
    j, k = len(rewards), len(rewards[0])
    if j < 2:
        raise ValueError("a group needs at least two trajectories")
    column = [sum(row[u] for row in rewards) for u in range(k)]
    residual = [[row[u] - (column[u] - row[u]) / (j - 1) for u in range(k)] for row in rewards]

    adv = [[0.0] * k for _ in range(j)]
    for t in range(j):
        running = 0.0
        for u in reversed(range(k)):
            running = residual[t][u] + gamma * running
            adv[t][u] = running

    if zscore:
        sigma = math.sqrt(sum(a * a for row in adv for a in row) / (k * (j - 1)))
        if sigma <= 1e-9:  # every trajectory scored the same: no signal
            return [[0.0] * k for _ in range(j)]
        adv = [[a / (sigma + eps) for a in row] for row in adv]
    return adv
