"""Step 2: record activations on the stories and build one vector per emotion per layer.

emotion vector (layer h) = mean activation over that emotion's TRAIN stories
                         - grand mean over all emotions' TRAIN stories
Optionally (--neutral_pcs k), project out the top-k principal components of the
neutral texts, which removes directions of plain "story content" variance that
have nothing to do with emotion.

To extract from a different model (e.g. the base model) on the same stories:
  python scripts/02_extract.py --model meta-llama/Llama-3.1-8B \
      --stories data/llama31-8b-instruct/stories.jsonl --data_dir data/llama31-8b-base

Outputs in <data_dir>: acts.pt (per-story mean activations), vectors.pt
"""
import argparse
import json
from pathlib import Path

import torch

from emovec.model import DEFAULT_DATA_DIR, DEFAULT_MODEL, load_model, mean_activations

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--stories", help="stories.jsonl (default: <data_dir>/stories.jsonl)")
p.add_argument("--layer_stride", type=int, default=1, help="keep every k-th layer to save disk")
p.add_argument("--neutral_pcs", type=int, default=0)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--reuse_acts", action="store_true", help="skip the forward passes, rebuild vectors")
args = p.parse_args()

out = Path(args.data_dir)
out.mkdir(parents=True, exist_ok=True)
stories_path = Path(args.stories) if args.stories else out / "stories.jsonl"
rows = [json.loads(l) for l in stories_path.read_text(encoding="utf-8").splitlines()]

if args.reuse_acts:
    saved = torch.load(out / "acts.pt")
    acts, token_norm, layers = saved["acts"], saved["token_norm"], saved["layers"]
else:
    model, tok = load_model(args.model)
    n_hidden = model.config.num_hidden_layers + 1
    layers = list(range(0, n_hidden, args.layer_stride))
    acts, token_norm = mean_activations(model, tok, [r["text"] for r in rows],
                                        batch_size=args.batch_size, layers=layers)
    torch.save(dict(acts=acts, token_norm=token_norm, layers=layers, rows=rows,
                    model=args.model), out / "acts.pt")

emotions = sorted({r["emotion"] for r in rows} - {"neutral"})
emo_idx = {e: i for i, e in enumerate(emotions)}
is_train = torch.tensor([r["split"] == "train" and r["emotion"] != "neutral" for r in rows])
is_neutral = torch.tensor([r["emotion"] == "neutral" for r in rows])
label = torch.tensor([emo_idx.get(r["emotion"], -1) for r in rows])

A = acts.float()  # [N, n_layers, D]
grand_mean = A[is_train].mean(0)
vectors = torch.stack([A[is_train & (label == i)].mean(0) for i in range(len(emotions))]) - grand_mean

if args.neutral_pcs > 0 and is_neutral.any():
    for s in range(len(layers)):
        Xn = A[is_neutral, s] - A[is_neutral, s].mean(0)
        _, _, Vt = torch.linalg.svd(Xn, full_matrices=False)
        P = Vt[: args.neutral_pcs]  # [k, D]
        vectors[:, s] -= (vectors[:, s] @ P.T) @ P

torch.save(dict(names=emotions, vectors=vectors, grand_mean=grand_mean, token_norm=token_norm,
                layers=layers, neutral_pcs=args.neutral_pcs, model=args.model), out / "vectors.pt")
print(f"{len(emotions)} emotion vectors x {len(layers)} layers -> {out/'vectors.pt'}")
