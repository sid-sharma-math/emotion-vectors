"""Extension: are emotion vectors inherited from pretraining?

Paper claim: the representations come from pretraining, and post-training changes
when they activate. Test: extract vectors from the base model on the SAME stories
(see 02_extract.py docstring), then compare with the instruct model's, per layer:
  - matched cosine: cos(v_e^base, v_e^instruct), averaged over emotions
  - unmatched cosine: the same for mismatched pairs (e != e'), as a floor
  - RSA: correlation between the two models' emotion x emotion similarity matrices
    (works even for models with different hidden sizes)

  python scripts/07_compare_models.py data/llama31-8b-instruct data/llama31-8b-base
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from emovec.model import EmotionVectors
from emovec.plotting import INK2, SERIES, plt

p = argparse.ArgumentParser()
p.add_argument("dir_a")
p.add_argument("dir_b")
p.add_argument("--out", default="data/compare")
args = p.parse_args()

a, b = EmotionVectors(args.dir_a), EmotionVectors(args.dir_b)
names = [n for n in a.names if n in b.names]
ia, ib = [a.names.index(n) for n in names], [b.names.index(n) for n in names]
layers = [h for h in a.layers if h in b.layers]
same_dim = a.vectors.shape[-1] == b.vectors.shape[-1]
off = ~torch.eye(len(names), dtype=torch.bool)

res = dict(layers=layers, matched=[], unmatched=[], rsa=[])
for h in layers:
    Va = F.normalize(a.vectors[ia, a.slot(h)], dim=-1)
    Vb = F.normalize(b.vectors[ib, b.slot(h)], dim=-1)
    Sa, Sb = Va @ Va.T, Vb @ Vb.T
    res["rsa"].append(float(np.corrcoef(Sa[off].numpy(), Sb[off].numpy())[0, 1]))
    if same_dim:
        X = Va @ Vb.T
        res["matched"].append(float(X.diag().mean()))
        res["unmatched"].append(float(X[off].mean()))

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "results.json").write_text(json.dumps(res, indent=2))

fig, ax = plt.subplots(figsize=(7, 3.8))
series = [("RSA", res["rsa"])] + ([("matched cosine", res["matched"]),
                                   ("unmatched cosine", res["unmatched"])] if same_dim else [])
for c, (lab, ys) in zip(SERIES, series):
    ax.plot(layers, ys, color=c, label=lab)
    ax.annotate(lab, (layers[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK2)
ax.legend(loc="lower left")
ax.set(xlabel="layer", ylabel="similarity", ylim=(-0.1, 1),
       title=f"{Path(args.dir_a).name} vs {Path(args.dir_b).name}")
fig.savefig(out / "compare.png")
print(json.dumps({k: [round(x, 3) for x in v] for k, v in res.items() if k != "layers"}))
