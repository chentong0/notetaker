"""Run task streams with a notebook model and record every notebook update.

Used two ways:
  * SFT data: run the teacher as the notebook model on training streams; each record is one example.
  * Evaluation: run a notebook model on 40-task streams and read the mean success. Tables 1-2 of the
    paper use the first 10 streams per split (the default); Table 3 uses 50.

    python -m notetaker.stream --env minigrid --split test --streams 10 --tasks 40 \\
        --task-url http://localhost:8001/v1 --task-model task \\
        --notebook-url http://localhost:8002/v1 --notebook-model notetaker \\
        --out results/minigrid_test.jsonl

Streams come from streams/<env>.json (the paper's frozen evaluation streams; splits train/test, and
train/test_normal/test_challenge for AppWorld) unless --sampled is given.

Paper conditions:
  --notebook-model none      "No memory": the task model always sees an empty notebook (Table 1)
  --feedback binary          the notebook model sees only SUCCESS/FAIL (Table 6)
  --freeze-after 8           stop updating the notebook after 8 updates (Table 7)
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from notetaker import notebook as nb
from notetaker.envs import ENVS, make_env
from notetaker.llm import Chat


STREAMS_DIR = Path(__file__).resolve().parent.parent / "streams"


def frozen_streams(env_name: str, split: str) -> list[list[str]] | None:
    """The paper's evaluation streams for one split, from ``streams/<env>.json`` (None if absent)."""
    path = STREAMS_DIR / f"{env_name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())["splits"].get(split)


def streams_for(env, split: str, n_streams: int, n_tasks: int, seed: int = 0,
                sampled: bool = False) -> list[list[str]]:
    """The evaluation streams: the paper's frozen ones when available (``streams/<env>.json``),
    otherwise sampled. Stream s is the same for any n_streams, so the first 10 of 50 match."""
    frozen = None if sampled else frozen_streams(env.name, split)
    if frozen is not None:
        if n_streams > len(frozen) or n_tasks > len(frozen[0]):
            raise ValueError(f"streams/{env.name}.json has {len(frozen)} x {len(frozen[0])} {split} "
                             f"tasks; asked for {n_streams} x {n_tasks} (use --sampled)")
        return [s[:n_tasks] for s in frozen[:n_streams]]
    return [env.sample_stream(split, n_tasks, random.Random(f"{seed}:{env.name}:{split}:{s}"), index=s)
            for s in range(n_streams)]


def run_stream(env, task_ids: list[str], task_chat, notebook_chat, notebook: str = "", *,
               feedback: str = "full", freeze_after: int | None = None) -> list[dict]:
    """Solve each task with the current notebook, then let the notebook model rewrite it."""
    records = []
    updates = 0
    for i, task_id in enumerate(task_ids):
        episode = env.solve(task_id, notebook, task_chat)
        record = {"position": i, "task_id": task_id, "success": episode.success,
                  "pass_rate": episode.pass_rate, "notebook_before": notebook}
        frozen = freeze_after is not None and updates >= freeze_after
        if notebook_chat is None or frozen:
            records.append({**record, "notebook": notebook})  # no update
            continue
        fb = nb.FEEDBACK_BINARY[bool(episode.success)] if feedback == "binary" else episode.feedback
        prompt = nb.render(notebook, episode.messages, fb, env.budget)
        reply = notebook_chat([{"role": "user", "content": prompt}])
        new = nb.parse(reply["content"], env.budget)  # handles inline <think>...</think>
        reasoning = reply["reasoning"]
        if not reasoning and "</think>" in reply["content"]:
            reasoning = reply["content"].split("</think>", 1)[0].replace("<think>", "", 1).strip()
        records.append({**record, "prompt": prompt, "reasoning": reasoning,
                        "finish_reason": reply["finish_reason"], "notebook": new})
        notebook = new
        updates += 1
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--streams", type=int, default=10)
    p.add_argument("--tasks", type=int, default=40, help="tasks per stream")
    p.add_argument("--task-url", required=True)
    p.add_argument("--task-model", required=True)
    p.add_argument("--notebook-url", default=None)
    p.add_argument("--notebook-model", required=True, help="'none' runs the No-memory baseline")
    p.add_argument("--notebook-thinking", choices=["on", "off", "none"], default="on",
                   help="'none' sends no thinking switch (for hosted APIs that reject it)")
    p.add_argument("--notebook-temperature", type=float, default=1.0)
    p.add_argument("--notebook-max-tokens", type=int, default=32768)
    p.add_argument("--feedback", choices=["full", "binary"], default="full")
    p.add_argument("--freeze-after", type=int, default=None, help="stop updating after this many updates")
    p.add_argument("--workers", type=int, default=8, help="streams run in parallel")
    p.add_argument("--seed", type=int, default=0, help="seed for --sampled streams")
    p.add_argument("--sampled", action="store_true",
                   help="sample new streams instead of the paper's frozen ones in streams/<env>.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    env = make_env(args.env)
    task_chat = Chat(args.task_url, args.task_model, temperature=0.0, max_tokens=env.task_max_tokens,
                     thinking=env.task_thinking)
    notebook_chat = None
    if args.notebook_model != "none":
        if not args.notebook_url:
            p.error("--notebook-url is required unless --notebook-model none")
        thinking = {"on": True, "off": False, "none": None}[args.notebook_thinking]
        notebook_chat = Chat(args.notebook_url, args.notebook_model, temperature=args.notebook_temperature,
                             max_tokens=args.notebook_max_tokens, thinking=thinking)
    streams = streams_for(env, args.split, args.streams, args.tasks, args.seed, args.sampled)

    lock, successes = threading.Lock(), []
    with open(args.out, "w") as out, ThreadPoolExecutor(args.workers) as ex:
        def one(stream_index: int) -> None:
            records = run_stream(env, streams[stream_index], task_chat, notebook_chat,
                                 feedback=args.feedback, freeze_after=args.freeze_after)
            with lock:
                for r in records:
                    out.write(json.dumps({"env": args.env, "split": args.split, "stream": stream_index, **r},
                                         ensure_ascii=False) + "\n")
                out.flush()
                successes.extend(r["success"] for r in records)
                print(f"stream {stream_index}: success {sum(r['success'] for r in records)}/{len(records)}", flush=True)

        list(ex.map(one, range(args.streams)))
    print(f"mean success over {len(successes)} tasks: {100 * sum(successes) / max(1, len(successes)):.1f}")


if __name__ == "__main__":
    main()
