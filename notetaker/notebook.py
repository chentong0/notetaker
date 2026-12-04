"""The notebook model's prompt and output parsing (paper, Appendix C.2).

The notebook model reads what the task agent just did, the environment's feedback, and the current
notebook, and returns the complete next notebook ("rewrite" mode). The prompts call the notebook a
"notepad".

The notebook budget is 16,384 bytes on every benchmark.
"""

from __future__ import annotations

import json
import re

MAX_BYTES = 16_384          # notebook budget
MAX_MESSAGE_CHARS = 8_000   # each trace message is middle-clipped to this
MAX_PROMPT_CHARS = 100_000  # roughly a 32k-token prompt budget

Budget = tuple[int, str]    # (limit, unit), shown to the notebook model
DEFAULT_BUDGET: Budget = (MAX_BYTES, "bytes")

PROMPT = """\
You maintain a notepad for another agent that is working through a stream of tasks, one after
another. The notepad is the only thing that carries over: the agent begins every future task
with it and with nothing else it learned. You are judged solely on whether the notepad you
produce raises that agent's success rate on **future, unseen tasks** — not on how well it
describes what just happened.

Think it through before you write. Work out what actually happened, whether the cause was
specific to this one task or something that will recur, and what the agent would have needed to
know in advance.

## What the agent did

A JSON list of messages in order. Roles may include `user`, `assistant`, `tool` and
`reasoning`.

<messages>
{messages}
</messages>

## Feedback on the attempt

Whatever the environment reported. This may include test results, scores, a reference
solution, or free-form notes, and it may be empty.

<feedback>
{feedback}
</feedback>

## The current notepad

Line numbers are shown **for reference only** — use them to talk about what to change. **Do not
copy the line numbers into your output.**

<notepad>
{notebook}
</notepad>

Keep the complete resulting notepad focused and within {budget_limit} {budget_unit}. If it
is near the limit, prune, merge, or compress older material before adding anything.

## Output

Return the complete notepad as it should be for the next task, and **nothing else** — no
preamble, no explanation, no code fence, no line numbers. You may add, reword, reorganise,
merge or delete anything. If nothing was learned, return the notepad unchanged.
"""

FEEDBACK_BINARY = {True: "Task outcome: SUCCESS", False: "Task outcome: FAIL"}  # Section A.4

_THINK_END = re.compile(r"^.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\n(.*?)\n```\s*$", re.DOTALL)
_LINE_NUMBER = re.compile(r"^\s*\d{1,4}:\s?")
# Tags and chat-role markers that would let model-written text escape its block in a later prompt.
_UNSAFE_TAG = re.compile(r"<(/?)(notepad|notebook|messages|feedback|think)>", re.IGNORECASE)
_UNSAFE_ROLE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")


def neutralize(text: str) -> str:
    """Break structural tags and chat-role markers so they read as plain text."""
    text = _UNSAFE_TAG.sub(lambda m: f"< {m.group(1)}{m.group(2)}>", text)
    return _UNSAFE_ROLE.sub(lambda m: f"<| {m.group(1)} |>", text)


def clip(text: str, limit: int = MAX_MESSAGE_CHARS) -> str:
    """Keep the head and tail of an over-long message."""
    if len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n...[{len(text) - limit} chars omitted]...\n{text[len(text) - (limit - head):]}"


def cap(notebook: str, budget: Budget = DEFAULT_BUDGET) -> str:
    """Truncate to the byte budget, at a line boundary when possible."""
    max_bytes = budget[0]
    data = notebook.encode("utf-8")
    if len(data) <= max_bytes:
        return notebook
    kept = data[:max_bytes].decode("utf-8", "ignore")
    return kept[: kept.rfind("\n")] if "\n" in kept else kept


def _numbered(notebook: str) -> str:
    if not notebook.strip():
        return "(the notepad is empty; add the first entries)"
    return "\n".join(f"{i:4d}: {line}" for i, line in enumerate(neutralize(notebook).split("\n"), 1))


def render(notebook: str, messages: list[dict], feedback: str, budget: Budget = DEFAULT_BUDGET) -> str:
    """Build the notebook model's prompt (a single user turn). Hidden reasoning is never included."""
    msgs = [{"role": m["role"], "content": clip(str(m["content"]))} for m in messages
            if m["role"] != "reasoning"]

    def build(ms: list[dict]) -> str:
        return PROMPT.format(
            messages=neutralize(json.dumps(ms, indent=1, ensure_ascii=False)),
            feedback=neutralize(feedback.strip()),
            notebook=_numbered(notebook),
            budget_limit=f"{budget[0]:,}", budget_unit=budget[1],
        )

    text = build(msgs)
    # Over budget: drop trace messages from the middle, keeping the task statement and the ending.
    while len(text) > MAX_PROMPT_CHARS and len(msgs) > 2:
        del msgs[len(msgs) // 2]
        text = build(msgs)
    return text


def parse(response: str, budget: Budget = DEFAULT_BUDGET) -> str:
    """Turn the notebook model's reply into the next notebook.

    Hidden reasoning is dropped, code fences and copied line numbers are removed, unsafe tags are
    neutralized and the result is truncated to the budget. A reply that never left its thinking
    block (cut off by the length limit) or is empty yields an empty notebook.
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
    return cap(neutralize("\n".join(lines).strip("\n")), budget)
