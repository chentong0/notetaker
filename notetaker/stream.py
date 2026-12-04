"""Run task streams with a notebook model and record every notebook update.

Used two ways:
  * SFT data: run the teacher as the notebook model on training streams; each record is one example.
  * Evaluation: run a (trained) notebook model on test streams and read the success rate.

    python -m notetaker.stream --env minigrid --split train --streams 50 --tasks 40 \\
        --task-url http://localhost:8001/v1 --task-model Qwen3.5-9B \\
        --notebook-url https://api.example.com/v1 --notebook-model kimi-k2.6 --notebook-thinking none \\
        --out data/minigrid_teacher.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor

from notetaker import notebook as nb
from notetaker.envs import ENVS, make_env
from notetaker.llm import Chat


def run_stream(env, task_ids: list[str], task_chat, notebook_chat, notebook: str = "") -> list[dict]:
    """Solve each task with the current notebook, then let the notebook model rewrite it."""
    records = []
    for i, task_id in enumerate(task_ids):
        episode = env.solve(task_id, notebook, task_chat)
        prompt = nb.render(notebook, episode.messages, episode.feedback)
        reply = notebook_chat([{"role": "user", "content": prompt}])
        new = nb.parse(reply["content"])  # handles reasoning left inline as <think>...</think>
        reasoning = reply["reasoning"]
        if not reasoning and "</think>" in reply["content"]:
            reasoning = reply["content"].split("</think>", 1)[0].replace("<think>", "", 1).strip()
        records.append({"position": i, "task_id": task_id, "success": episode.success,
                        "pass_rate": episode.pass_rate, "prompt": prompt, "reasoning": reasoning,
                        "finish_reason": reply["finish_reason"], "notebook_before": notebook,
                        "notebook": new})
        notebook = new
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--streams", type=int, default=50)
    p.add_argument("--tasks", type=int, default=40, help="tasks per stream")
    p.add_argument("--task-url", required=True)
    p.add_argument("--task-model", required=True)
    p.add_argument("--notebook-url", required=True)
    p.add_argument("--notebook-model", required=True)
    p.add_argument("--notebook-thinking", choices=["on", "off", "none"], default="on",
                   help="'none' sends no thinking switch (for hosted APIs that reject it)")
    p.add_argument("--notebook-temperature", type=float, default=1.0)
    p.add_argument("--notebook-max-tokens", type=int, default=32768)
    p.add_argument("--workers", type=int, default=8, help="streams run in parallel")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    env = make_env(args.env)
    task_chat = Chat(args.task_url, args.task_model, temperature=0.0, max_tokens=env.task_max_tokens,
                     thinking=env.task_thinking)
    thinking = {"on": True, "off": False, "none": None}[args.notebook_thinking]
    notebook_chat = Chat(args.notebook_url, args.notebook_model, temperature=args.notebook_temperature,
                         max_tokens=args.notebook_max_tokens, thinking=thinking)
    pool = env.task_ids(args.split)
    streams = [random.Random(f"{args.seed}:{args.env}:{args.split}:{s}").sample(pool, args.tasks)
               for s in range(args.streams)]

    lock, successes = threading.Lock(), []
    with open(args.out, "w") as out, ThreadPoolExecutor(args.workers) as ex:
        def one(stream_index: int) -> None:
            records = run_stream(env, streams[stream_index], task_chat, notebook_chat)
            with lock:
                for r in records:
                    out.write(json.dumps({"env": args.env, "stream": stream_index, **r}, ensure_ascii=False) + "\n")
                out.flush()
                successes.extend(r["success"] for r in records)
                print(f"stream {stream_index}: success {sum(r['success'] for r in records)}/{len(records)}", flush=True)

        list(ex.map(one, range(args.streams)))
    print(f"mean success over {len(successes)} tasks: {sum(successes) / max(1, len(successes)):.3f}")


if __name__ == "__main__":
    main()
