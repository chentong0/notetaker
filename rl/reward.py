"""Slime reward hook: causal accumulated credit in place of Slime's GRPO normalisation.

    --advantage-estimator grpo --custom-reward-post-process-path rl.reward.post_process

Slime's built-in GRPO baseline reshapes the batch by `--n-samples-per-prompt`, which would mix the K
updates of a trajectory into one group. This hook groups samples by `group_index`, then by
trajectory (`index`) and `metadata["update_index"]`, and returns the advantages of rl/advantage.py.
GRPO then broadcasts each sample's value to its tokens (no KL term is configured).
"""

from __future__ import annotations

from collections import defaultdict

from rl.advantage import causal_advantages


def post_process(args, samples: list) -> tuple[list[float], list[float]]:
    """Return (raw rewards, advantages) aligned with `samples`."""
    raw = [float(s.reward or 0.0) for s in samples]
    advantages = [0.0] * len(samples)
    k = int(getattr(args, "notetaker_k", 8))
    gamma = float(getattr(args, "notetaker_gamma", 1.0))
    credit = str(getattr(args, "notetaker_credit", "causal"))

    groups: dict[int, dict[int, dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    removed = set()
    for i, s in enumerate(samples):
        groups[s.group_index][s.index][s.metadata["update_index"]] = i
        if getattr(s, "remove_sample", False):
            removed.add((s.group_index, s.index))

    for g, trajectories in groups.items():
        # A trajectory with a removed update is left out whole; its samples keep advantage 0.
        live = [[updates[u] for u in range(k)] for t, updates in sorted(trajectories.items())
                if (g, t) not in removed and sorted(updates) == list(range(k))]
        if len(live) < 2:  # no baseline left
            continue
        adv = causal_advantages([[raw[i] for i in traj] for traj in live], gamma=gamma, credit=credit)
        for traj, row in zip(live, adv):
            for i, a in zip(traj, row):
                advantages[i] = a
    return raw, advantages
