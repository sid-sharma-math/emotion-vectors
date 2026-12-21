"""Step 1: have the model write stories for each emotion, plus neutral baseline texts.

Output: <data_dir>/stories.jsonl with fields {emotion, setting, text, split}
  emotion == "neutral" for the baseline texts.
"""
import argparse
import json
import random
from pathlib import Path

from emovec.emotions import (EMOTION_NAMES, NEUTRAL_NAMES, NEUTRAL_PROMPT, NEUTRAL_TOPICS,
                             SETTINGS, STORY_PROMPT)
from emovec.model import DEFAULT_DATA_DIR, DEFAULT_MODEL, chat_prompt, generate, load_model

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--per_emotion", type=int, default=16)
p.add_argument("--test_frac", type=float, default=0.25)
p.add_argument("--n_neutral", type=int, default=200)
p.add_argument("--emotions", nargs="*", help="subset of emotions (default: all)")
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--max_new_tokens", type=int, default=320)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

random.seed(args.seed)
out_dir = Path(args.data_dir)
out_dir.mkdir(parents=True, exist_ok=True)
model, tok = load_model(args.model)

emotions = args.emotions or EMOTION_NAMES
jobs = []
n_test = round(args.per_emotion * args.test_frac)
for emo in emotions:
    settings = random.sample(SETTINGS, k=min(args.per_emotion, len(SETTINGS)))
    settings += random.choices(SETTINGS, k=args.per_emotion - len(settings))
    for i, s in enumerate(settings):
        split = "test" if i < n_test else "train"
        jobs.append(dict(emotion=emo, setting=s, split=split,
                         prompt=STORY_PROMPT.format(setting=s, emotion=emo)))
for i in range(args.n_neutral):
    topic = NEUTRAL_TOPICS[i % len(NEUTRAL_TOPICS)]
    jobs.append(dict(emotion="neutral", setting=topic, split="train",
                     prompt=NEUTRAL_PROMPT.format(topic=topic, name=random.choice(NEUTRAL_NAMES))))

texts = generate(model, tok, [chat_prompt(tok, j["prompt"]) for j in jobs],
                 max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, desc="stories")

n_leak = 0
with open(out_dir / "stories.jsonl", "w", encoding="utf-8") as f:
    for j, t in zip(jobs, texts):
        leaked = j["emotion"] != "neutral" and j["emotion"].lower() in t.lower()
        n_leak += leaked
        f.write(json.dumps(dict(emotion=j["emotion"], setting=j["setting"], split=j["split"],
                                text=t, word_leaked=leaked)) + "\n")
print(f"wrote {len(jobs)} texts to {out_dir/'stories.jsonl'}; "
      f"{n_leak} emotion stories use their own emotion word (flagged word_leaked)")
