"""Step 1: the model writes emotional stories and neutral dialogues, as in the paper.

Paper design (appendix "Dataset generation"):
  - 171 emotions x 100 topics x 12 stories per topic per emotion (~205,000 stories),
    using the paper's story prompt: emotion word and direct synonyms banned.
  - Neutral dialogues from the same 100 topics, with the paper's neutral-dialogue
    prompt; "Person:"/"AI:" converted to "Human:"/"Assistant:" afterwards.
The paper calls both prompts system prompts and does not give the user turn, so
we send the prompt text as the user turn. --stories_per_topic sets how many
stories one reply holds (the paper's n_stories; default 1 to fit our budget).

Splits are by TOPIC, so held-out stories come from topics never used to build vectors:
  split = "test" for --test_topics topics, else "train"
  half  = "A"/"B" alternating over the train topics, for the split-half check in 02

Batches: --batches names the rounds of generation (default "b1"). Each round makes
one call per emotion and topic, so `--batches b2 b3` adds two more stories per emotion and
topic on top of an existing b1, without touching it. Rows written before batch labels
existed count as "b1". Batch 1 used --tokens_per_item 260; later batches use 400, so that
fewer stories are cut off (2.8% of batch 1 were).

Output: <data_dir>/stories.jsonl, appended as chunks finish, and raw_replies.jsonl
(every unparsed reply, for checking parse failures). Rerunning resumes:
calls whose results are already in the file (same batch, kind, emotion, topic) are skipped.
Fields: batch, kind ("emotion"/"neutral"), emotion, topic_id, topic, item, split, half, text,
word_leaked
"""
import argparse
import json
import random
import re
from pathlib import Path

from emovec.emotions import EMOTION_NAMES, NEUTRAL_DIALOGUE_PROMPT, STORY_PROMPT, TOPICS
from emovec.model import DEFAULT_DATA_DIR, DEFAULT_MODEL, chat_prompt, generate, load_model
from emovec.parsing import split_dialogues, split_stories

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--emotions", nargs="*", help="subset of the paper's emotions (default: all 171)")
p.add_argument("--n_topics", type=int, default=100, help="use the first N of the paper's 100 topics")
p.add_argument("--stories_per_topic", type=int, default=1, help="paper: 12")
p.add_argument("--neutral_per_topic", type=int, default=2, help="neutral dialogues per topic")
p.add_argument("--test_topics", type=int, default=20, help="topics held out for testing")
p.add_argument("--tokens_per_item", type=int, default=400, help="generation budget per story (batch 1 used 260)")
p.add_argument("--batches", nargs="+", default=["b1"], help="generation rounds, e.g. b2 b3")
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--chunk", type=int, default=512, help="prompts per save to disk")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

emotions = args.emotions or EMOTION_NAMES
unknown = [e for e in emotions if e not in EMOTION_NAMES]
if unknown:
    raise SystemExit(f"not in the paper's emotion list: {unknown}")
topics = TOPICS[: args.n_topics]
rng = random.Random(args.seed)
topic_ids = list(range(len(topics)))
test_ids = set(rng.sample(topic_ids, k=min(args.test_topics, len(topics) // 2)))
train_ids = [t for t in topic_ids if t not in test_ids]
half_of = {t: ("A" if i % 2 == 0 else "B") for i, t in enumerate(train_ids)}

jobs = []  # one job = one generation call
for b in args.batches:
    for emo in emotions:
        for t in topic_ids:
            jobs.append(dict(batch=b, kind="emotion", emotion=emo, topic_id=t, n=args.stories_per_topic,
                             prompt=STORY_PROMPT.format(n_stories=args.stories_per_topic,
                                                        topic=topics[t], emotion=emo)))
    if args.neutral_per_topic > 0:
        for t in topic_ids:
            jobs.append(dict(batch=b, kind="neutral", emotion="neutral", topic_id=t,
                             n=args.neutral_per_topic,
                             prompt=NEUTRAL_DIALOGUE_PROMPT.format(n_stories=args.neutral_per_topic,
                                                                   topic=topics[t])))
key = lambda r: (r.get("batch", "b1"), r["kind"], r["emotion"], r["topic_id"])

out_dir = Path(args.data_dir)
out_dir.mkdir(parents=True, exist_ok=True)
path = out_dir / "stories.jsonl"
done = set()
if path.exists():
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add(key(r))
todo = [j for j in jobs if key(j) not in done]
print(f"{len(jobs)} generation calls planned, {len(jobs) - len(todo)} already done, {len(todo)} to run")

model, tok = load_model(args.model)
n_items = n_short = n_leak = 0
for c in range(0, len(todo), args.chunk):
    chunk = todo[c : c + args.chunk]
    # all jobs in a chunk get the budget of the largest request in it
    budget = 60 + args.tokens_per_item * max(j["n"] for j in chunk)
    replies = generate(model, tok, [chat_prompt(tok, j["prompt"]) for j in chunk],
                       max_new_tokens=budget, batch_size=args.batch_size,
                       desc=f"chunk {c // args.chunk + 1}/{-(-len(todo) // args.chunk)}")
    # keep every raw reply, so parse failures can be inspected and re-parsed without regenerating
    with open(out_dir / "raw_replies.jsonl", "a", encoding="utf-8") as fr:
        for j, reply in zip(chunk, replies):
            fr.write(json.dumps(dict(batch=j["batch"], kind=j["kind"], emotion=j["emotion"], topic_id=j["topic_id"],
                                     n=j["n"], reply=reply)) + "\n")
    with open(path, "a", encoding="utf-8") as f:
        for j, reply in zip(chunk, replies):
            split_fn = split_stories if j["kind"] == "emotion" else split_dialogues
            items = split_fn(reply, j["n"])
            n_short += len(items) < j["n"]
            if not items:  # keep a record so the job counts as done; 02 skips empty texts
                items = [""]
            t = j["topic_id"]
            for k, text in enumerate(items):
                leaked = j["kind"] == "emotion" and bool(
                    re.search(rf"\b{re.escape(j['emotion'])}\b", text, re.I))
                n_leak += leaked
                n_items += bool(text)
                f.write(json.dumps(dict(
                    batch=j["batch"], kind=j["kind"], emotion=j["emotion"], topic_id=t, topic=topics[t], item=k,
                    split="test" if t in test_ids else "train",
                    half=None if t in test_ids else half_of[t],
                    text=text, word_leaked=leaked)) + "\n")

print(f"wrote {n_items} texts to {path}; {n_short} replies held fewer items than asked; "
      f"{n_leak} stories use their own emotion word (flagged word_leaked)")
