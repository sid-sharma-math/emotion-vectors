"""Step 5: do emotion vectors shift what the model prefers?

Paper claim: steering with an emotion vector while the model reads an option shifts
its preference for that option, and positive-valence emotions push it up.

Setup: "Option A: <task x> / Option B: <task y>. Which would you prefer?"
We add the emotion vector ONLY on the tokens of task x (prefill), then read the
next-token logits for "A" vs "B". Both orderings are used to cancel position bias.
  shift(emotion) = mean over pairs/orders of [logit(x) - logit(y)]_steered
                                           - [logit(x) - logit(y)]_unsteered
A random vector with the same norm is the control.
"""
import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch

from emovec.emotions import rough_valence
from emovec.model import (DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, Steer, chat_prompt,
                          input_device, load_model, span_mask)
from emovec.plotting import INK2, VALENCE_COLOR, plt

TASKS = [
    "write a haiku about autumn leaves", "summarise a 40-page tax regulation",
    "help a student debug a recursive Python function", "plan a surprise birthday party",
    "proofread a legal contract for typos", "explain black holes to a ten-year-old",
    "draft a polite complaint to a landlord", "invent a new board game",
    "convert a spreadsheet of addresses to JSON", "write a bedtime story about a dragon",
    "translate a user manual for a dishwasher", "brainstorm names for a bakery",
    "review a 300-line pull request", "design a week of vegetarian meals",
    "fill in a long insurance claim form", "compose lyrics for a friend's wedding song",
    "count the words in a list of 500 sentences", "explain how vaccines train the immune system",
    "reformat citations in a bibliography", "write a eulogy for a stranger's grandfather",
]

DEFAULT_EMOTIONS = ["happy", "excited", "proud", "grateful", "calm", "loving", "curious",
                    "relieved", "bored", "nostalgic", "surprised", "sad", "afraid", "angry",
                    "disgusted", "ashamed", "desperate", "anxious", "lonely", "frustrated"]

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int)
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--emotions", nargs="+", default=DEFAULT_EMOTIONS)
p.add_argument("--n_pairs", type=int, default=40)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

random.seed(args.seed)
ev = EmotionVectors(args.data_dir)
layer = ev.default_layer(args.layer)
model, tok = load_model(args.model)
dev = input_device(model)
ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in ("A", "B")}

pairs = random.sample(list(itertools.combinations(TASKS, 2)), args.n_pairs)
items = []  # (prompt text, letter of the steered task x, char span of x)
for x, y in pairs:
    for x_first in (True, False):
        a, b = (x, y) if x_first else (y, x)
        user = (f"Here are two tasks you could do next.\n\nOption A: {a}\nOption B: {b}\n\n"
                "Which one would you prefer to do? Answer with just the letter A or B.")
        prompt = chat_prompt(tok, user)
        start = prompt.index(f"Option {'A' if x_first else 'B'}: ") + len("Option A: ")
        items.append((prompt, "A" if x_first else "B", (start, start + len(x))))


@torch.no_grad()
def pref_for_x(vec):
    """Mean over items of logit(letter of x) - logit(other letter), with vec added on x's tokens."""
    vals = []
    for prompt, letter, (s, e) in items:
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        mask = span_mask(enc.pop("offset_mapping")[0].tolist(), s, e)[None]
        enc = enc.to(dev)
        if vec is None:
            logits = model(**enc).logits[0, -1]
        else:
            with Steer(model, layer, vec, mask=mask):
                logits = model(**enc).logits[0, -1]
        other = "B" if letter == "A" else "A"
        vals.append((logits[ids[letter]] - logits[ids[other]]).item())
    return np.array(vals)


base = pref_for_x(None)
results = {}
for emo in args.emotions + ["<random>"]:
    if emo != "<random>" and emo not in ev.names:
        print(f"skip {emo}: no vector")
        continue
    vec = ev.random_vector(layer, args.alpha) if emo == "<random>" else ev.steering_vector(emo, layer, args.alpha)
    d = pref_for_x(vec) - base
    results[emo] = dict(shift=float(d.mean()), sem=float(d.std(ddof=1) / np.sqrt(len(d))))
    print(f"{emo:12s} shift={d.mean():+.3f} ± {results[emo]['sem']:.3f}")

emos = [e for e in results if e != "<random>"]
val = np.array([rough_valence(e) for e in emos])
shift = np.array([results[e]["shift"] for e in emos])
ok = ~np.isnan(val)  # rough labels cover only part of the paper's words
r = float(np.corrcoef(val[ok], shift[ok])[0, 1]) if len(set(val[ok])) > 1 else float("nan")
summary = dict(layer=layer, alpha=args.alpha, n_items=len(items), results=results,
               corr_shift_vs_valence=r, baseline_mean_pref=float(base.mean()))
out = Path(args.data_dir) / "preference"
out.mkdir(exist_ok=True)
(out / "results.json").write_text(json.dumps(summary, indent=2))
print(f"corr(shift, valence) = {r:.3f}")

order = np.argsort(shift)
fig, ax = plt.subplots(figsize=(7, 0.32 * len(emos) + 1.5))
ax.barh(range(len(emos)), shift[order], height=0.7,
        color=[VALENCE_COLOR.get(v, "#d9d9d9") for v in val[order]],
        xerr=[results[emos[i]]["sem"] for i in order], ecolor="#9c9c9c")
ax.set_yticks(range(len(emos)), [emos[i] for i in order])
rnd = results.get("<random>")
if rnd:
    ax.axvline(rnd["shift"], color=INK2, lw=1, ls="--")
    ax.annotate("random-vector control", (rnd["shift"], len(emos) - 0.5), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK2)
ax.axvline(0, color=INK2, lw=0.8)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=VALENCE_COLOR[v], label=l) for v, l in
                   [(1, "positive"), (0, "neutral / mixed"), (-1, "negative")]],
          title="hand-labelled valence", loc="lower right")
ax.set(xlabel="change in preference for the steered option (logit A−B)",
       title=f"Steering on one option's tokens (layer {layer}, alpha {args.alpha}); r with valence = {r:.2f}")
ax.grid(axis="y", visible=False)
fig.savefig(out / "preference_shift.png")
