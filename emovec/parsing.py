"""Split a model reply into individual stories or dialogues (no torch dependency).

The paper's prompts ask for one reply that holds several items, separated by
"[story N]" markers or, for dialogues, starting each item after "[dialogue N]".
"""
import re

_STORY = re.compile(r"\[\s*story\s*\d+\s*\]", re.I)
_DIALOGUE = re.compile(r"\[\s*dialogue\s*\d+\s*\]", re.I)
_PERSON = re.compile(r"^(\s*)Person\s*:", re.M)
_AI = re.compile(r"^(\s*)AI\s*:", re.M)
# a model's own opener, e.g. "Here are 2 dialogues:" (as opposed to system instructions)
_CHATTER = re.compile(r"^\s*(here|sure|certainly|below|okay|ok)\b[^\n]*\n+", re.I)


def split_stories(reply: str, n: int) -> list[str]:
    """Return at most n stories. Text before the first marker (e.g. "Here are 3 stories:")
    is dropped. With no markers at all, a request for one story returns the whole reply."""
    parts = _STORY.split(reply)
    if len(parts) == 1:
        return [reply.strip()] if n == 1 and reply.strip() else []
    stories = [p.strip() for p in parts[1:] if p.strip()]
    return stories[:n]


def split_dialogues(reply: str, n: int) -> list[str]:
    """Return at most n dialogues, with "Person:"/"AI:" turned into "Human:"/"Assistant:",
    as the paper did post hoc. The paper's format puts no marker before dialogue 1, so
    the text before the first "[dialogue N]" marker counts as dialogue 1 if it has a turn."""
    parts = [p.strip() for p in _DIALOGUE.split(reply)]
    out = []
    for p in parts:
        if not re.search(r"^\s*Person\s*:", p, re.M):
            continue  # preamble such as "Here are the dialogues:"
        p = _CHATTER.sub("", p, count=1)
        p = _PERSON.sub(r"\1Human:", p)
        p = _AI.sub(r"\1Assistant:", p)
        out.append(p)
    return out[:n]
