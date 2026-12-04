"""Turn teacher stream records into Slime's SFT corpus.

Each record written by `python -m notetaker.stream` (with the teacher as the notebook model) becomes
one chat: the notebook prompt as the user turn, and the teacher's reasoning and new notebook as the
assistant turn. Slime renders it with the model's chat template and trains only the assistant turn
(`--input-key messages --loss-mask-type qwen3_5`).

    python -m sft.build_corpus data/*_teacher.jsonl --out data/sft.jsonl
"""

from __future__ import annotations

import argparse
import json


def _escape(text: str) -> str:
    """Keep chat-control strings in teacher text from tokenizing as special tokens."""
    return text.replace("<|im_end|>", "<| im_end |>").replace("<|im_start|>", "<| im_start |>")


def to_chat(record: dict) -> dict | None:
    # Skip records without an update, replies the teacher never finished, or ones that wipe the notebook.
    if "prompt" not in record or record.get("finish_reason") == "length" or not record["notebook"].strip():
        return None
    return {
        "messages": [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": _escape(record["notebook"]),
             "reasoning_content": _escape(record["reasoning"].strip())},
        ],
        "meta": {k: record.get(k) for k in ("env", "stream", "position", "task_id", "success")},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    kept = skipped = 0
    with open(args.out, "w") as out:
        for path in args.inputs:
            for line in open(path):
                row = to_chat(json.loads(line))
                if row is None:
                    skipped += 1
                    continue
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
    print(f"wrote {kept} examples to {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
