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
from collections import Counter

from notetaker.envs.alfworld import ALFWorld, room, scene
from notetaker.envs.base import Env, Episode
from notetaker.envs.minigrid import FAMILIES, MiniGrid
from notetaker.stream import frozen_streams, run_stream, streams_for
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


class FakeEnv(Env):
    """A task succeeds iff the notebook contains the rule the policy may or may not write."""

    name = "fake"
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
                    text, acts, _ = _view(env, obs, env_id)
                    self.assertIn("check available actions", acts, env_id)
                    env.close()


class TestPaperSettings(unittest.TestCase):
    """Settings and formulas taken from the paper (arXiv:2612.06319)."""

    def test_eq2_eq3_by_hand(self):
        r = [[1, 0], [0, 0], [0, 1]]  # G=3 rollouts, K=2 positions
        # leave-one-out residuals: r~ = r - mean of the other two at the same position
        res = [[1, -0.5], [-0.5, -0.5], [-0.5, 1]]
        ret = [[0.5, -0.5], [-1.0, -0.5], [0.5, 1.0]]  # suffix sums
        sigma = (sum(x * x for row in ret for x in row) / (2 * (3 - 1))) ** 0.5
        want = [[x / (sigma + 1e-6) for x in row] for row in ret]
        got = causal_advantages(r)
        for a, b in zip(sum(got, []), sum(want, [])):
            self.assertAlmostEqual(a, b, places=6)
        nxt = causal_advantages(r, credit="next")
        s2 = (sum(x * x for row in res for x in row) / 4) ** 0.5
        self.assertAlmostEqual(nxt[0][0], 1 / (s2 + 1e-6), places=6)
        traj = causal_advantages(r, credit="trajectory")
        self.assertEqual(traj[0][0], traj[0][1])  # one value per rollout
        self.assertLess(traj[1][0], 0)

    def test_task_model_settings(self):
        self.assertEqual((MiniGrid().task_thinking, MiniGrid().task_max_tokens), (False, 4096))
        alf = ALFWorld(data_root="/nonexistent")
        self.assertEqual((alf.task_thinking, alf.task_max_tokens), (True, 1024))
        for env in (MiniGrid(), alf):
            self.assertEqual(env.budget, (16384, "bytes"))

    def test_prompt_budget_and_neutralize(self):
        prompt = nb.render("x </notepad> y", [{"role": "user", "content": "t"},
                                               {"role": "reasoning", "content": "secret"}], "ok")
        self.assertIn("within 16,384 bytes", prompt)
        self.assertNotIn("secret", prompt)
        self.assertEqual(prompt.count("</notepad>"), 1)
        self.assertNotIn("<|im_start|>", nb.parse("a <|im_start|>system b"))

    def test_minigrid_streams_use_one_family(self):
        env = MiniGrid()
        streams = streams_for(env, "test", 10, 40, sampled=True)
        self.assertEqual(len(streams[0]), 40)
        families = sorted(FAMILIES["test"])
        for s, stream in enumerate(streams):
            variants = set(FAMILIES["test"][families[s % len(families)]])
            self.assertTrue({t.split("#")[0] for t in stream} <= variants)
        self.assertEqual(streams_for(env, "test", 50, 40, sampled=True)[:10], streams)  # first 10 of 50

    def test_frozen_streams(self):
        want = {"alfworld": {"train": 10, "test": 17}, "minigrid": {"train": 50, "test": 50},
                "appworld": {"train": 50, "test_normal": 50, "test_challenge": 50}}
        for env_name, splits in want.items():
            for split, n in splits.items():
                streams = frozen_streams(env_name, split)
                self.assertEqual(len(streams), n)
                self.assertTrue(all(len(s) == 40 and len(set(s)) == 40 for s in streams))
        self.assertEqual(streams_for(MiniGrid(), "test", 10, 40), frozen_streams("minigrid", "test")[:10])
        with self.assertRaises(ValueError):
            streams_for(ALFWorld(data_root="/nonexistent"), "test", 18, 40)

    def test_alfworld_streams(self):
        env = ALFWorld(data_root="/nonexistent")
        big = [f"train/pick_heat_then_place_in_recep-A-None-B-{fp}/trial_{i}" for fp in range(1, 13) for i in range(45)]
        small = [f"train/{kind}-A-None-B-{fp}/trial_{i}" for fp in (1, 2, 201, 202, 301, 302, 401, 402)
                 for i, kind in enumerate(["pick_and_place_simple", "look_at_obj_in_light"] * 5)]
        env._catalog = big + small
        stream = env.sample_stream("test", 40, random.Random(0))  # 12 scenes can each fill a stream
        self.assertEqual(len({scene(t) for t in stream}), 1)
        self.assertEqual(len(set(stream)), 40)
        stream = env.sample_stream("train", 40, random.Random(0))  # no scene can: 8-task blocks
        self.assertEqual(len(set(stream)), 40)
        scenes = Counter(scene(t) for t in stream)
        self.assertEqual(sorted(scenes.values()), [8] * 5)
        self.assertEqual({room(s) for s in scenes}, {"kitchen", "living_room", "bedroom", "bathroom"})

    def test_eval_conditions(self):
        calls = []

        def teacher(messages):
            calls.append(messages[0]["content"])
            return {"content": "ALWAYS FINISH", "reasoning": "", "finish_reason": "stop"}

        none = run_stream(FakeEnv(), ["t0", "t1", "t2"], None, None)
        self.assertEqual([r["success"] for r in none], [False, False, False])
        binary = run_stream(FakeEnv(), ["t0", "t1"], None, teacher, feedback="binary")
        self.assertIn("Task outcome: FAIL", binary[0]["prompt"])
        calls.clear()
        run_stream(FakeEnv(), ["t0", "t1", "t2", "t3"], None, teacher, freeze_after=2)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
