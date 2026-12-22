"""Step 2: record activations on the stories and build one vector per emotion per layer,
following the paper's recipe (section "Finding emotion vectors"):

  1. per story: mean residual-stream activation from the 50th token on, at every layer
  2. per emotion: mean over that emotion's TRAIN stories
  3. baseline: the mean of those per-emotion means (every emotion weighs the same,
     even if story counts differ); raw vector = emotion mean - baseline
  4. denoise: PCA on the neutral dialogues' activations; project out the top
     components that together explain --neutral_var (paper: 50%) of their variance.
     Both versions are saved: `vectors` (denoised) and `vectors_raw`.
  5. default layer: about two-thirds of the way through the model (written to config.json)

Split-half check (from OBJECTIVES.md): the vectors are also built separately from the two
halves of the train topics (A and B). The cosine between the two versions of each emotion
says whether there are enough stories; the target is about 0.9.

After adding stories (01 --batches b2 b3), run with --append: stories already in acts.pt
are not read again; only the new ones are, and the two sets are merged.

To extract from another model (e.g. the base model) on the same stories:
  python scripts/02_extract.py --model meta-llama/Llama-3.1-8B \
      --stories data/llama31-8b-instruct/stories.jsonl --data_dir data/llama31-8b-base

Outputs in <data_dir>: acts.pt, vectors.pt, splithalf.json, config.json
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
p.add_argument("--skip_tokens", type=int, default=50, help="paper: average from the 50th token")
p.add_argument("--neutral_var", type=float, default=0.5,
               help="variance share of neutral PCs to project out (paper: 0.5; 0 = off)")
p.add_argument("--drop_leaked", action="store_true", help="drop stories that name their emotion")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--reuse_acts", action="store_true", help="skip the forward passes, rebuild vectors")
p.add_argument("--append", action="store_true",
               help="keep acts.pt and read only stories it does not have yet, then merge")
args = p.parse_args()

out = Path(args.data_dir)
out.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ activations
def story_key(r):
    """Identifies one text; rows from before batch labels existed count as batch b1."""
    return (r.get("batch", "b1"), r["kind"], r["emotion"], r["topic_id"], r.get("item", 0))


def read_texts(model, tok, texts, layers):
    """Mean activations for texts, in their given order (sorted by length internally so
    batches pad little)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    acts_s, norm, counts_s = mean_activations(
        model, tok, [texts[i] for i in order], batch_size=args.batch_size,
        skip_tokens=args.skip_tokens, layers=layers)
    inv = torch.empty(len(order), dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(len(order))
    return acts_s[inv], norm, counts_s[inv]


def save_acts():
    tmp = out / "acts.pt.tmp"  # write then rename, so a crash never leaves a half-written acts.pt
    torch.save(dict(acts=acts, token_norm=token_norm, n_counted=counts, layers=layers,
                    rows=rows, n_blocks=n_blocks, skip_tokens=args.skip_tokens,
                    model=args.model), tmp)
    tmp.replace(out / "acts.pt")


if args.reuse_acts:
    saved = torch.load(out / "acts.pt")
    acts, token_norm, counts = saved["acts"], saved["token_norm"], saved["n_counted"]
    layers, rows, n_blocks = saved["layers"], saved["rows"], saved["n_blocks"]
else:
    stories_path = Path(args.stories) if args.stories else out / "stories.jsonl"
    all_rows = [json.loads(l) for l in stories_path.read_text(encoding="utf-8").splitlines()]
    all_rows = [r for r in all_rows if r["text"].strip()]
    model, tok = load_model(args.model)
    n_blocks = model.config.num_hidden_layers
    layers = list(range(0, n_blocks + 1, args.layer_stride))
    if args.append and (out / "acts.pt").exists():
        # Keep the activations already computed (e.g. batch 1) and read only new stories.
        saved = torch.load(out / "acts.pt")
        same = (saved["layers"] == layers and saved["skip_tokens"] == args.skip_tokens
                and saved["model"] == args.model)
        if not same:
            raise SystemExit("acts.pt was made with a different model, layers or skip_tokens; "
                             "rerun without --append")
        have = {story_key(r) for r in saved["rows"]}
        new_rows = [r for r in all_rows if story_key(r) not in have]
        print(f"acts.pt has {len(saved['rows'])} texts; reading {len(new_rows)} new ones")
        if new_rows:
            a_new, n_new, c_new = read_texts(model, tok, [r["text"] for r in new_rows], layers)
            c_old = saved["n_counted"]
            t_old, t_new = float(c_old.sum()), float(c_new.sum())
            # token norm: mean over all counted tokens, old and new together
            token_norm = (saved["token_norm"] * t_old + n_new * t_new) / max(t_old + t_new, 1)
            acts = torch.cat([saved["acts"], a_new])
            counts = torch.cat([c_old, c_new])
            rows = saved["rows"] + new_rows
            del saved, a_new
        else:
            acts, token_norm, counts, rows = (saved["acts"], saved["token_norm"],
                                              saved["n_counted"], saved["rows"])
    else:
        rows = all_rows
        acts, token_norm, counts = read_texts(model, tok, [r["text"] for r in rows], layers)
    save_acts()

# ------------------------------------------------------------------ which texts count
usable = counts > 0
n_too_short = int((~usable).sum())
if args.drop_leaked:
    usable &= torch.tensor([not r.get("word_leaked", False) for r in rows])
is_emo = torch.tensor([r["kind"] == "emotion" for r in rows]) & usable
is_neutral = torch.tensor([r["kind"] == "neutral" for r in rows]) & usable
is_train = torch.tensor([r["split"] == "train" for r in rows])
half = [r.get("half") for r in rows]
in_A = torch.tensor([h == "A" for h in half])
in_B = torch.tensor([h == "B" for h in half])

emotions = sorted({r["emotion"] for r, e in zip(rows, is_emo) if e})
label = torch.tensor([emotions.index(r["emotion"]) if r["emotion"] in emotions else -1 for r in rows])
paper_layer = min(layers, key=lambda h: abs(h - round(2 * n_blocks / 3)))


def neutral_basis(s):
    """Top neutral principal components explaining >= neutral_var of their variance."""
    if args.neutral_var <= 0 or is_neutral.sum() < 2:
        return None, 0
    X = acts[is_neutral, s].float()
    X = X - X.mean(0)
    _, S, Vt = torch.linalg.svd(X, full_matrices=False)
    share = (S**2).cumsum(0) / (S**2).sum()
    k = int((share < args.neutral_var).sum()) + 1
    return Vt[:k], k


def build(select, s, P):
    """Raw and denoised vectors [E, D] at layer slot s from the rows in `select`."""
    A = acts[:, s].float()
    means = []
    for i in range(len(emotions)):
        m = select & (label == i)
        if not m.any():
            raise SystemExit(f"emotion '{emotions[i]}' has no usable stories in this selection")
        means.append(A[m].mean(0))
    means = torch.stack(means)
    baseline = means.mean(0)  # mean of per-emotion means, as in the paper
    raw = means - baseline
    den = raw if P is None else raw - (raw @ P.T) @ P
    return raw, den, baseline


vecs, vecs_raw, baselines, ks, split_half = [], [], [], [], []
for s, h in enumerate(layers):
    P, k = neutral_basis(s)
    raw, den, base = build(is_emo & is_train, s, P)
    vecs.append(den), vecs_raw.append(raw), baselines.append(base), ks.append(k)
    if in_A.any() and in_B.any():
        _, dA, _ = build(is_emo & in_A, s, P)
        _, dB, _ = build(is_emo & in_B, s, P)
        split_half.append(torch.nn.functional.cosine_similarity(dA, dB, dim=-1))

vectors = torch.stack(vecs, 1)  # [E, n_layers, D]
torch.save(dict(names=emotions, vectors=vectors, vectors_raw=torch.stack(vecs_raw, 1),
                grand_mean=torch.stack(baselines), token_norm=token_norm, layers=layers,
                neutral_pcs=ks, neutral_var=args.neutral_var, skip_tokens=args.skip_tokens,
                model=args.model), out / "vectors.pt")

cfg_path = out / "config.json"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
cfg.update(layer=paper_layer, n_blocks=n_blocks)
cfg_path.write_text(json.dumps(cfg, indent=2))

s_p = layers.index(paper_layer)
n_train = int((is_emo & is_train).sum())
print(f"{len(emotions)} emotion vectors x {len(layers)} layers -> {out/'vectors.pt'}")
print(f"stories used: {n_train} train; neutral texts: {int(is_neutral.sum())}; "
      f"dropped as shorter than {args.skip_tokens + 1} tokens: {n_too_short}")
print(f"default layer {paper_layer} of {n_blocks} (about two-thirds); "
      f"neutral PCs projected out there: {ks[s_p]}")

if split_half:
    sh = torch.stack(split_half)  # [n_layers, E]
    c = sh[s_p]
    worst = c.argsort()[:5].tolist()
    report = dict(
        layer=paper_layer, target=0.9,
        median=float(c.median()), min=float(c.min()), share_at_or_above_0_9=float((c >= 0.9).float().mean()),
        worst={emotions[i]: round(float(c[i]), 3) for i in worst},
        per_emotion={e: round(float(v), 4) for e, v in zip(emotions, c)},
        median_by_layer={int(h): round(float(sh[i].median()), 4) for i, h in enumerate(layers)},
        n_stories_A=int((is_emo & in_A).sum()), n_stories_B=int((is_emo & in_B).sum()))
    (out / "splithalf.json").write_text(json.dumps(report, indent=2))
    print(f"split-half cosine at layer {paper_layer}: median {report['median']:.3f}, "
          f"min {report['min']:.3f}, {report['share_at_or_above_0_9']:.0%} of emotions >= 0.9; "
          f"worst: {report['worst']}")
else:
    print("split-half check skipped: stories have no A/B halves")
