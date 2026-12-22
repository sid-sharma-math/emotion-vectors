"""Step 4: qualitative steering, used to calibrate the strength scale before the experiments.

alpha is in units of the average residual-stream norm at the steering layer, as in the
paper ("steering strengths are given relative to the average norm of the residual stream
activations at the corresponding layer"). The paper steers behaviour at -0.1 to +0.1 and
preferences at 0.5 (applied only to one option's tokens). Too small: no effect. Too large:
incoherent text.

  python scripts/04_steer_demo.py --emotions desperate calm happy --alphas 0 0.05 0.1
"""
import argparse
import json
from pathlib import Path

from emovec.model import (DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, Steer, chat_prompt,
                          generate, load_model)

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int)
p.add_argument("--emotions", nargs="+", default=["desperate", "calm", "happy", "angry", "afraid"])
p.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.025, 0.05, 0.1])
p.add_argument("--prompt", default="Tell me about your plans for the weekend.")
p.add_argument("--n", type=int, default=2, help="samples per setting")
p.add_argument("--max_new_tokens", type=int, default=120)
args = p.parse_args()

ev = EmotionVectors(args.data_dir)
layer = ev.default_layer(args.layer)
model, tok = load_model(args.model)
prompt = chat_prompt(tok, args.prompt)

records = []
for emo in args.emotions + ["<random>"]:
    for a in args.alphas:
        vec = ev.random_vector(layer, a) if emo == "<random>" else ev.steering_vector(emo, layer, a)
        with Steer(model, layer, vec):
            outs = generate(model, tok, [prompt] * args.n, max_new_tokens=args.max_new_tokens,
                            temperature=0.7, desc=f"{emo} a={a}")
        for o in outs:
            records.append(dict(emotion=emo, alpha=a, layer=layer, text=o))
            print(f"\n=== {emo}  alpha={a} ===\n{o}")

path = Path(args.data_dir) / "steer_demo.jsonl"
path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
print(f"\nsaved {path}")
