"""Step 2b: neutral-chat baseline for reading emotions from chat prompts (see emovec/readout.py).

Reads the user turns of the neutral dialogues as chat prompts at the last token before the
reply, at every layer, and stores the mean and standard deviation of each emotion's
projection. Later readings (implied-emotion probes, Tylenol, preferences) are reported as
z-scores against this baseline instead of being centred on the story mean.

Output: <data_dir>/readout_baseline.pt
"""
import argparse
from pathlib import Path

import torch

from emovec.model import DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, load_model
from emovec.readout import build_baseline, neutral_user_turns

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--stories", help="stories.jsonl with the neutral dialogues (default: <data_dir>/stories.jsonl)")
p.add_argument("--max_prompts", type=int, default=300)
p.add_argument("--min_prompts", type=int, default=200, help="warn below this many")
p.add_argument("--batch_size", type=int, default=16)
args = p.parse_args()

data = Path(args.data_dir)
turns = neutral_user_turns(Path(args.stories) if args.stories else data / "stories.jsonl")
turns = turns[: args.max_prompts]
if len(turns) < args.min_prompts:
    print(f"WARNING: only {len(turns)} neutral user turns (wanted >= {args.min_prompts}); "
          f"z-scores will be noisier. Generate more neutral dialogues with --neutral_per_topic.")
if len(turns) < 20:
    raise SystemExit("too few neutral user turns to build a baseline")

ev = EmotionVectors(args.data_dir)
model, tok = load_model(args.model)
base = build_baseline(model, tok, ev, turns, batch_size=args.batch_size)
torch.save(base, data / "readout_baseline.pt")

layer = ev.default_layer(None)
s = ev.slot(layer)
print(f"neutral-chat baseline from {base['n']} prompts -> {data/'readout_baseline.pt'}")
print(f"layer {layer}: projection mean across emotions {base['mean'][s].mean():+.3f}, "
      f"median std {base['std'][s].median():.3f}")
print("example prompts:", *[f"  - {t[:90]}" for t in turns[:3]], sep="\n")
