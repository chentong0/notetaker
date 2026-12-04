"""Slime rollout hook: one call is one trajectory of K notebook updates.

    --custom-generate-function-path rl.rollout.generate

Slime hands out blank samples that share a `group_index` across the J trajectories of a group
(`--n-samples-per-prompt J`). Each call plays one trajectory and returns K samples:

    solve task 0 with an empty notebook
    for u in 0..K-1:
        the policy rewrites the notebook from (notebook, task u's episode)   -> sample u
        solve task u+1 with the new notebook                                 -> reward of sample u

The K+1 tasks are drawn from `group_index`, so a group's trajectories see the same tasks and, with
the task model greedy, differ only through the policy's samples. The policy is sampled through
Slime's SGLang router, which returns the token ids and log-probs the trainer needs.

Settings come from `--custom-config-path` (keys prefixed `notetaker_`, see rl/train.sh).
"""

from __future__ import annotations

import asyncio
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

from notetaker import notebook as nb
from notetaker.envs import make_env
from notetaker.llm import Chat

try:  # present inside Slime; the CPU tests inject a stand-in
    from slime.utils.types import Sample
except ImportError:  # pragma: no cover
    Sample = None

_LOCK = threading.RLock()  # re-entrant: cached builders call other cached builders
_CACHE: dict = {}


def _cfg(args, name: str, default=None):
    return getattr(args, f"notetaker_{name}", default)


def _cached(key, build):
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = build()
        return _CACHE[key]


def _env(args):
    return _cached(("env", _cfg(args, "env")), lambda: make_env(_cfg(args, "env")))


def _tokenizer(args):
    from transformers import AutoTokenizer

    return _cached(("tokenizer", args.hf_checkpoint), lambda: AutoTokenizer.from_pretrained(args.hf_checkpoint))


def _executor(args) -> ThreadPoolExecutor:
    # Episodes block on HTTP and environment steps; every trajectory of a rollout runs at once.
    return _cached("executor", lambda: ThreadPoolExecutor(int(_cfg(args, "threads", 512))))


def task_sequence(args, group_index: int, k: int) -> list[str]:
    """The K+1 tasks shared by one group, stable across processes and reruns.

    Built like an evaluation stream: one MiniGrid family or one ALFWorld FloorPlan scene per group.
    """
    split = _cfg(args, "split", "train")
    seed = getattr(args, "rollout_seed", 0)
    rng = random.Random(f"notetaker-task:{seed}:{group_index}")
    return _env(args).sample_stream(split, k + 1, rng, index=group_index)


def policy_generate(args, prompt: str, sampling_params: dict) -> dict:
    """Sample one notebook rewrite from the policy through Slime's router."""
    tokenizer = _tokenizer(args)
    with _LOCK:  # fast tokenizers are not safe to share across threads
        template = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(template, add_special_tokens=False)["input_ids"]
    limit = int(_cfg(args, "max_prompt_tokens", 32_000))
    if len(prompt_ids) > limit:
        raise ValueError(f"prompt has {len(prompt_ids)} tokens, over the {limit}-token limit")

    params = dict(sampling_params)
    # Sample from the plain softmax the trainer scores, whatever the checkpoint's defaults say.
    params.update(min_p=0.0, repetition_penalty=1.0)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    r = requests.post(url, json={"input_ids": prompt_ids, "sampling_params": params, "return_logprob": True},
                      timeout=float(_cfg(args, "router_timeout", 3600)))
    r.raise_for_status()
    body = r.json()
    meta = (body[0] if isinstance(body, list) else body)["meta_info"]
    entries = meta["output_token_logprobs"]  # [(logprob, token_id, text), ...]
    ids = [int(e[1]) for e in entries]
    if not ids:
        raise ValueError("the policy returned no tokens")
    finish = meta.get("finish_reason") or {}
    with _LOCK:
        text = tokenizer.decode(ids, skip_special_tokens=True)
    if template.rstrip().endswith("<think>"):  # the template opened the thinking block itself
        text = "<think>\n" + text
    return {"prompt_ids": prompt_ids, "response_ids": ids, "log_probs": [float(e[0]) for e in entries],
            "text": text, "finish_reason": finish.get("type", "") if isinstance(finish, dict) else str(finish)}


def trajectory(args, group_index: int, index: int, sampling_params: dict) -> list:
    env, k = _env(args), int(_cfg(args, "k", 8))
    tasks = task_sequence(args, group_index, k)
    task_chat = Chat(_cfg(args, "task_url"), _cfg(args, "task_model"), temperature=0.0,
                     max_tokens=env.task_max_tokens, thinking=env.task_thinking)
    reward_kind = _cfg(args, "reward", "success")

    notebook = ""
    episode = env.solve(tasks[0], notebook, task_chat)
    samples = []
    for u in range(k):
        prompt = nb.render(notebook, episode.messages, episode.feedback, env.budget)
        gen = policy_generate(args, prompt, sampling_params)
        notebook = nb.parse(gen["text"], env.budget)
        episode = env.solve(tasks[u + 1], notebook, task_chat)
        n = len(gen["response_ids"])
        s = Sample(
            group_index=group_index, index=index, prompt=prompt,
            tokens=gen["prompt_ids"] + gen["response_ids"], response=gen["text"], response_length=n,
            rollout_log_probs=gen["log_probs"], loss_mask=[1] * n,
            status=Sample.Status.TRUNCATED if gen["finish_reason"] == "length" else Sample.Status.COMPLETED,
            metadata={"update_index": u, "task_id": tasks[u], "reward_task_id": tasks[u + 1],
                      "success": bool(episode.success), "pass_rate": float(episode.pass_rate)},
        )
        s.reward = float(episode.success) if reward_kind == "success" else float(episode.pass_rate)
        samples.append(s)
    return samples


def _removed(args, group_index: int, index: int, reason: str) -> list:
    """K masked placeholders for a trajectory that hit an infrastructure error.

    Slime still counts and forwards removed samples, so the trajectory keeps its K slots; one prefix
    token lets the forward pass produce the single (masked) response log-prob.
    """
    token = _tokenizer(args).eos_token_id
    out = []
    for u in range(int(_cfg(args, "k", 8))):
        s = Sample(group_index=group_index, index=index, prompt="", tokens=[token, token], response="",
                   response_length=1, rollout_log_probs=[0.0], loss_mask=[0], status=Sample.Status.COMPLETED,
                   metadata={"update_index": u, "removed": reason})
        s.reward = 0.0
        s.remove_sample = True
        out.append(s)
    return out


async def generate(args, sample, sampling_params: dict, evaluation: bool = False) -> list:
    group_index, index = int(sample.group_index), int(sample.index)

    def run():
        try:
            return trajectory(args, group_index, index, sampling_params)
        except Exception as exc:  # noqa: BLE001 - one broken episode must not stop the rollout
            print(f"trajectory g{group_index} i{index} removed: {exc!r}", flush=True)
            return _removed(args, group_index, index, repr(exc))

    return await asyncio.get_running_loop().run_in_executor(_executor(args), run)
