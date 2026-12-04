"""The notebook model's prompt and output parsing.

The notebook model reads what the task agent just did, the environment's feedback, and the current
notebook, and returns the complete next notebook ("rewrite" mode).
"""

from __future__ import annotations

import json
import re

MAX_BYTES = 16_384          # hard cap on the persisted notebook
MAX_MESSAGE_CHARS = 8_000   # each trace message is middle-clipped to this
MAX_PROMPT_CHARS = 100_000  # roughly a 32k-token prompt budget

PROMPT = """\
You maintain a notebook for another agent that works through a stream of tasks, one after
another. The notebook is the only thing that carries over: the agent starts every future task with
it and with nothing else it learned. You are judged solely on whether your notebook raises the
agent's success rate on future, unseen tasks, not on how well it describes what just happened.

Think it through before you write. Work out what actually happened, whether the cause was specific
to this one task or something that will recur, and what the agent would have needed to know in
advance.

## What the agent did

A JSON list of messages in order. Roles are `user` (the task), `assistant` (the agent's actions)
and `tool` (what the environment returned).

<messages>
{messages}
</messages>

## Feedback on the attempt

<feedback>
{feedback}
</feedback>

## The current notebook

Line numbers are shown for reference only. Do not copy them into your output.

<notebook>
{notebook}
</notebook>

## Output

Write a replacement notebook. Return the complete notebook as it should be for the next task, and
nothing else: no preamble, no explanation, no code fence, no line numbers. You may add, reword,
reorganise, merge or delete anything. If nothing was learned, return the notebook unchanged. Keep
the whole notebook under 16000 characters; near the limit, prune, merge or compress older material
before adding anything.
"""

_THINK_END = re.compile(r"^.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\n(.*?)\n```\s*$", re.DOTALL)
_LINE_NUMBER = re.compile(r"^\s*\d{1,4}:\s?")


def clip(text: str, limit: int = MAX_MESSAGE_CHARS) -> str:
    """Keep the head and tail of an over-long message."""
    if len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n...[{len(text) - limit} chars omitted]...\n{text[len(text) - (limit - head):]}"


def cap(notebook: str, max_bytes: int = MAX_BYTES) -> str:
    """Truncate to the byte cap, at a line boundary when possible."""
    data = notebook.encode("utf-8")
    if len(data) <= max_bytes:
        return notebook
    kept = data[:max_bytes].decode("utf-8", "ignore")
    return kept[: kept.rfind("\n")] if "\n" in kept else kept


def _numbered(notebook: str) -> str:
    if not notebook.strip():
        return "(the notebook is empty; add the first entries)"
    # A stray closing tag in model-written text would end the block early.
    safe = notebook.replace("</notebook>", "< /notebook>")
    return "\n".join(f"{i:4d}: {line}" for i, line in enumerate(safe.split("\n"), 1))


def render(notebook: str, messages: list[dict], feedback: str) -> str:
    """Build the notebook model's prompt (a single user turn)."""
    msgs = [{"role": m["role"], "content": clip(str(m["content"]))} for m in messages]

    def build(ms: list[dict]) -> str:
        return PROMPT.format(
            messages=json.dumps(ms, indent=1, ensure_ascii=False),
            feedback=feedback.strip() or "(no feedback was returned)",
            notebook=_numbered(notebook),
        )

    text = build(msgs)
    # Over budget: drop trace messages from the middle, keeping the task statement and the ending.
    while len(text) > MAX_PROMPT_CHARS and len(msgs) > 2:
        del msgs[len(msgs) // 2]
        text = build(msgs)
    return text


def parse(response: str) -> str:
    """Turn the notebook model's reply into the next notebook.

    Reasoning is dropped. A reply that never left its thinking block (cut off by the length limit)
    or is empty yields an empty notebook, which then gets the next task's ordinary reward.
    """
    text = response or ""
    if "</think>" in text:
        text = _THINK_END.sub("", text, count=1)
    elif "<think>" in text:
        return ""
    text = text.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    lines = text.split("\n")
    non_empty = [line for line in lines if line.strip()]
    if non_empty and sum(bool(_LINE_NUMBER.match(l)) for l in non_empty) >= max(2, 0.6 * len(non_empty)):
        lines = [_LINE_NUMBER.sub("", line) for line in lines]  # the model copied the numbering
    return cap("\n".join(lines).strip("\n"))
