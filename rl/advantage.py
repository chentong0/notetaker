"""Credit for notebook updates (paper, Eqs. 2-3 and Section 6.1).

A group is G rollouts that start from the same empty notebook and see the same K+1 tasks, so they
differ only in the notebook updates. ``rewards[g][k]`` is the score of the task solved right after
update k of rollout g.

Causal accumulated credit (NoteTaker, Eq. 2):
    r~[g][k] = r[g][k] - mean_{h != g} r[h][k]          position-matched leave-one-out residual
    R[g][k]  = sum_{l >= k} r~[g][l]                     causal suffix return (no discounting)
Normalisation (Eq. 3): A = R / (sigma_R + eps), with sigma_R the pooled standard deviation of R over
all rollouts and positions of the group, divisor K(G-1). The residuals sum to zero at every position,
so R has zero mean and no re-centring is applied.

Ablations (Table 5):
    "next"        A ~ r~[g][k]                          next-task credit
    "trajectory"  A ~ mean_l r[g][l] - mean_{h,l} r[h][l], the same for every update of a rollout
"""

from __future__ import annotations

import math

CREDITS = ("causal", "next", "trajectory")


def causal_advantages(rewards: list[list[float]], gamma: float = 1.0, zscore: bool = True,
                      eps: float = 1e-6, credit: str = "causal") -> list[list[float]]:
    g, k = len(rewards), len(rewards[0])
    if g < 2:
        raise ValueError("a group needs at least two rollouts")
    if credit not in CREDITS:
        raise ValueError(f"credit must be one of {CREDITS}, got {credit!r}")

    if credit == "trajectory":
        means = [sum(row) / k for row in rewards]
        overall = sum(means) / g
        adv = [[m - overall] * k for m in means]
    else:
        column = [sum(row[u] for row in rewards) for u in range(k)]
        residual = [[row[u] - (column[u] - row[u]) / (g - 1) for u in range(k)] for row in rewards]
        if credit == "next":
            adv = residual
        else:
            adv = [[0.0] * k for _ in range(g)]
            for t in range(g):
                running = 0.0
                for u in reversed(range(k)):
                    running = residual[t][u] + gamma * running
                    adv[t][u] = running

    if zscore:
        sigma = math.sqrt(sum(a * a for row in adv for a in row) / (k * (g - 1)))
        if sigma <= 1e-9:  # every rollout scored the same: no signal
            return [[0.0] * k for _ in range(g)]
        adv = [[a / (sigma + eps) for a in row] for row in adv]
    return adv
