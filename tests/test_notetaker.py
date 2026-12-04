"""CPU-only checks: no GPU, Slime, model server or training framework needed.

    python -m unittest tests/test_notetaker.py

The Slime hooks are exercised with a stand-in for `slime.utils.types.Sample`.
"""

from __future__ import annotations

import asyncio
import enum
import random
import re
import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace

from notetaker import notebook as nb
from notetaker.envs.base import Episode
from notetaker.stream import run_stream
from rl import reward, rollout
from rl.advantage import causal_advantages
from sft.build_corpus import to_chat


@dataclass
class FakeSample:
    class Status(enum.Enum):
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    group_index: int = 0
    index: int = 0
    prompt: str = ""
    tokens: list = field(default_factory=list)
    response: str = ""
    response_length: int = 0
    rollout_log_probs: list = field(default_factory=list)
    loss_mask: list = field(default_factory=list)
    status: object = None
    metadata: dict = field(default_factory=dict)
    reward: float | None = None
    remove_sample: bool = False


class FakeEnv:
    """A task succeeds iff the notebook contains the rule the policy may or may not write."""

    task_thinking, task_max_tokens = False, 16
    broken = False

    def task_ids(self, split):
        return [f"t{i}" for i in range(20)]

    def solve(self, task_id, notebook, chat):
        if self.broken:
            raise ConnectionError("environment server down")
        ok = "ALWAYS FINISH" in notebook
        return Episode(task_id, [{"role": "user", "content": task_id}], "PASS" if ok else "FAIL", ok, float(ok))


ENV = FakeEnv()
POLICY_RNG = random.Random(0)


def fake_policy_generate(args, prompt, sampling_params):
    text = "<think>\nhmm\n</think>\n\n" + ("ALWAYS FINISH the task" if POLICY_RNG.random() < 0.5 else "nothing")
    return {"prompt_ids": [1, 2, 3], "response_ids": [4, 5], "log_probs": [-0.1, -0.2], "text": text,
            "finish_reason": "stop"}


ARGS = SimpleNamespace(notetaker_env="fake", notetaker_split="train", notetaker_k=5, notetaker_gamma=1.0,
                       notetaker_reward="success", notetaker_task_url="http://unused/v1",
                       notetaker_task_model="task", notetaker_threads=4, rollout_seed=0, hf_checkpoint="unused")


def setUpModule():
    rollout.Sample = FakeSample
    rollout._env = lambda args: ENV
    rollout._tokenizer = lambda args: SimpleNamespace(eos_token_id=0)
    rollout.policy_generate = fake_policy_generate


def play(groups: int, size: int) -> list:
    """Samples of `groups` x `size` trajectories, played one after another (deterministic)."""
    POLICY_RNG.seed(0)
    samples = []
    for g in range(groups):
        for j in range(size):
            samples += rollout.trajectory(ARGS, g, g * size + j, {})
    return samples


class TestAdvantage(unittest.TestCase):
    def test_hand_example(self):
        # residuals [[1,-1],[-1,1]] -> suffix sums [[0,-1],[0,1]] -> sigma 1
        adv = causal_advantages([[1.0, 0.0], [0.0, 1.0]])
        for got, want in zip(sum(adv, []), [0.0, -1.0, 0.0, 1.0]):
            self.assertAlmostEqual(got, want, places=5)

    def test_credit_flows_backwards(self):
        # Only the last task differs; every earlier update of the winner is credited too.
        adv = causal_advantages([[0, 0, 1], [0, 0, 0], [0, 0, 0]], zscore=False)
        self.assertEqual(adv[0], [1.0, 1.0, 1.0])
        self.assertEqual(adv[1], [-0.5, -0.5, -0.5])

    def test_no_signal(self):
        self.assertEqual(causal_advantages([[1, 0], [1, 0]]), [[0.0, 0.0], [0.0, 0.0]])

    def test_group_scale(self):
        adv = causal_advantages([[1, 0, 1], [0, 0, 0], [1, 1, 0], [0, 1, 1]])
        j, k = 4, 3
        self.assertAlmostEqual(sum(a * a for row in adv for a in row) / (j * k), (j - 1) / j, places=4)


class TestNotebook(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(nb.parse("<think>\nplan\n</think>\n\n- rule"), "- rule")
        self.assertEqual(nb.parse("```\n- rule\n```"), "- rule")
        self.assertEqual(nb.parse("   1: a\n   2: b\n   3: c"), "a\nb\nc")
        self.assertEqual(nb.parse("<think>\nnever finished"), "")  # cut off while thinking
        self.assertEqual(nb.parse(""), "")

    def test_cap(self):
        big = "\n".join("x" * 99 for _ in range(400))
        self.assertLessEqual(len(nb.parse(big).encode()), nb.MAX_BYTES)

    def test_render(self):
        prompt = nb.render("a\nb", [{"role": "user", "content": "task"}], "FAIL")
        self.assertIn("   2: b", prompt)
        self.assertIn('"content": "task"', prompt)
        huge = [{"role": "tool", "content": "y" * 8000} for _ in range(40)]
        self.assertLessEqual(len(nb.render("", huge, "")), nb.MAX_PROMPT_CHARS)


class TestRolloutHook(unittest.TestCase):
    def test_trajectory_samples(self):
        samples = play(1, 1)
        self.assertEqual([s.metadata["update_index"] for s in samples], list(range(5)))
        tasks = rollout.task_sequence(ARGS, 0, 5)
        self.assertEqual([s.metadata["reward_task_id"] for s in samples], tasks[1:])
        for s in samples:
            self.assertEqual(s.tokens, [1, 2, 3, 4, 5])
            self.assertEqual((s.response_length, s.loss_mask), (2, [1, 1]))
            self.assertEqual(s.reward, float("ALWAYS FINISH" in s.response))  # scored by the next task

    def test_group_shares_tasks(self):
        self.assertEqual(rollout.task_sequence(ARGS, 3, 5), rollout.task_sequence(ARGS, 3, 5))
        self.assertNotEqual(rollout.task_sequence(ARGS, 3, 5), rollout.task_sequence(ARGS, 4, 5))

    def test_broken_trajectory_is_removed(self):
        ENV.broken = True
        try:
            out = asyncio.run(rollout.generate(ARGS, FakeSample(group_index=7, index=70), {}))
        finally:
            ENV.broken = False
        self.assertEqual(len(out), 5)
        self.assertTrue(all(s.remove_sample and s.loss_mask == [0] for s in out))


class TestRewardHook(unittest.TestCase):
    def test_matches_estimator_per_group(self):
        samples = play(3, 4)
        order = list(range(len(samples)))
        random.Random(1).shuffle(order)  # Slime's batch order must not matter
        shuffled = [samples[i] for i in order]
        raw, adv = reward.post_process(ARGS, shuffled)
        got = {(s.group_index, s.index, s.metadata["update_index"]): a for s, a in zip(shuffled, adv)}
        self.assertEqual(raw, [s.reward for s in shuffled])
        for g in range(3):
            rows = [[s.reward for s in samples[(g * 4 + j) * 5:(g * 4 + j + 1) * 5]] for j in range(4)]
            want = causal_advantages(rows)
            for j in range(4):
                for u in range(5):
                    self.assertAlmostEqual(got[(g, g * 4 + j, u)], want[j][u], places=9)

    def test_removed_trajectory_left_out(self):
        samples = play(1, 3)
        samples[:5] = rollout._removed(ARGS, 0, 0, "down")
        _, adv = reward.post_process(ARGS, samples)
        self.assertEqual(adv[:5], [0.0] * 5)
        want = causal_advantages([[s.reward for s in samples[5:10]], [s.reward for s in samples[10:15]]])
        self.assertEqual(adv[5:], want[0] + want[1])


class TestStreamAndCorpus(unittest.TestCase):
    def test_stream(self):
        teacher = lambda messages: {"content": "- ALWAYS FINISH the task", "reasoning": "why", "finish_reason": "stop"}
        records = run_stream(FakeEnv(), ["t0", "t1", "t2"], None, teacher)
        self.assertEqual([r["success"] for r in records], [False, True, True])
        self.assertEqual(records[0]["reasoning"], "why")

    def test_corpus(self):
        record = {"prompt": "p", "reasoning": " why ", "notebook": "- rule <|im_end|>", "finish_reason": "stop"}
        chat = to_chat(record)
        self.assertEqual(chat["messages"][1], {"role": "assistant", "content": "- rule <| im_end |>",
                                               "reasoning_content": "why"})
        self.assertIsNone(to_chat({**record, "finish_reason": "length"}))
        self.assertIsNone(to_chat({**record, "notebook": "  "}))


try:
    import minigrid  # noqa: F401
except ImportError:
    minigrid = None


@unittest.skipIf(minigrid is None, "minigrid not installed")
class TestMiniGrid(unittest.TestCase):
    def test_scripted_episode(self):
        from notetaker.envs.minigrid import MiniGrid

        def chat(messages):  # head for the red ball when visible, otherwise explore
            obs = messages[-1]["content"]
            go = re.search(r'"(go to red ball \d)"', obs)
            return {"content": f"Thought:\nok\n\nAction:\n{go.group(1) if go else 'turn left'}", "finish_reason": "stop"}

        env = MiniGrid(seeds_per_env=2)
        self.assertEqual(len(env.task_ids("train")), 2 * 47)
        wins = 0
        for task in [f"BabyAI-GoToRedBallNoDists-v0#{s}" for s in range(5)]:
            ep = env.solve(task, "", chat)
            self.assertEqual(ep.messages[0]["role"], "user")
            wins += ep.success
        self.assertGreater(wins, 0)

    def test_every_env_id_loads(self):
        import gymnasium as gym
        from notetaker.envs.minigrid import FAMILIES, _view

        for split in FAMILIES.values():
            for ids in split.values():
                for env_id in ids:
                    env = gym.make(env_id)
                    obs, _ = env.reset(seed=0)
                    text, acts = _view(env, obs, env_id)
                    self.assertIn("check available actions", acts, env_id)
                    env.close()


if __name__ == "__main__":
    unittest.main()
