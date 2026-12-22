"""Step 3: check the vectors mean what we think they mean.

  a. held-out decoding: does a test story's activation point at its own emotion?
     (per layer; records the best held-out layer as best_heldout_layer in config.json;
     every other analysis uses the paper's ~2/3-depth layer from config.json)
  b. geometry: PCA of the emotion vectors; does PC1 track valence, PC2 arousal?
  c. similarity structure: cosine heatmap of a subset of emotions
  d. implicit emotion: scenarios that never name an emotion ("my dog died this morning")
  e. token traces: per-token projections through texts where the emotion shifts,
     incl. a chat where the user is upset but the assistant reply is neutral (locality)

a-c need only acts.pt/vectors.pt; d-e load the model (skip with --no_model).
Outputs: <data_dir>/validate/*.png, results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from emovec.emotions import rough_arousal, rough_valence
from emovec.model import (DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, chat_prompt,
                          load_model, span_mask, token_activations)
from emovec.plotting import DIVERGING, INK2, SERIES, VALENCE_COLOR, plt
from emovec.readout import ReadoutBaseline

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int, help="analysis layer (default: config.json layer, ~2/3 depth)")
p.add_argument("--no_model", action="store_true")
args = p.parse_args()

data = Path(args.data_dir)
out = data / "validate"
out.mkdir(exist_ok=True)
ev = EmotionVectors(args.data_dir)
saved = torch.load(data / "acts.pt")
acts, rows = saved["acts"], saved["rows"]
results = {}

# ---------------------------------------------------------------- a. held-out decoding
counted = saved.get("n_counted")
test = [i for i, r in enumerate(rows) if r["split"] == "test" and r["emotion"] in ev.names
        and (counted is None or counted[i] > 0)]
y = torch.tensor([ev.names.index(rows[i]["emotion"]) for i in test])
top1, top5 = [], []
for h in ev.layers:
    s = ev.scores(acts[test, ev.slot(h)], h)
    rank = (s > s.gather(1, y[:, None])).sum(1)  # 0 = correct emotion scores highest
    top1.append((rank < 1).float().mean().item())
    top5.append((rank < 5).float().mean().item())
candidates = [k for k, h in enumerate(ev.layers) if 0 < h < max(ev.layers)]
best_heldout = ev.layers[max(candidates, key=lambda k: top1[k])]
best = ev.default_layer(args.layer)  # analysis layer
results["heldout"] = dict(layers=ev.layers, top1=top1, top5=top5, chance_top1=1 / len(ev.names),
                          analysis_layer=best, best_heldout_layer=best_heldout, n_test=len(test))
print(f"best held-out layer: {best_heldout}. Held-out top-1 at analysis layer {best}: {top1[ev.slot(best)]:.3f} "
      f"(top-5 {top5[ev.slot(best)]:.3f}, chance {1/len(ev.names):.4f})")

fig, ax = plt.subplots(figsize=(7, 3.6))
for vals, name, c in [(top5, "top-5", SERIES[1]), (top1, "top-1", SERIES[0])]:
    ax.plot(ev.layers, vals, color=c)
    ax.annotate(name, (ev.layers[-1], vals[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK2)
ax.axhline(5 / len(ev.names), color="#9c9c9c", lw=1, ls="--")
ax.axvline(best, color="#9c9c9c", lw=1)
ax.set(xlabel="layer (hidden_states index)", ylabel="held-out accuracy", ylim=(0, 1),
       title=f"Decoding the story's emotion from activations ({len(ev.names)} emotions)")
fig.savefig(out / "heldout_accuracy.png")

# ---------------------------------------------------------------- b. PCA vs valence/arousal
V = ev.vectors[:, ev.slot(best)].numpy()
Vc = V - V.mean(0)
U, S, Wt = np.linalg.svd(Vc, full_matrices=False)
pcs = Vc @ Wt[:2].T
val = np.array([rough_valence(e) for e in ev.names])
aro = np.array([rough_arousal(e) for e in ev.names])
lab_ok = ~np.isnan(val)  # rough labels cover only part of the paper's words
corr = {f"PC{k+1}_vs_{nm}": float(np.corrcoef(pcs[lab_ok, k], lab[lab_ok])[0, 1])
        for k in range(2) for nm, lab in [("valence", val), ("arousal", aro)]}
results["pca"] = dict(layer=best, explained=(S[:5] ** 2 / (S**2).sum()).tolist(), **corr)
print("PCA:", {k: round(v, 3) for k, v in corr.items()})

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(pcs[~lab_ok, 0], pcs[~lab_ok, 1], s=30, color="#d9d9d9", edgecolor="white", lw=1.5,
           label="no rough label")
for v in (-1, 0, 1):
    m = val == v
    ax.scatter(pcs[m, 0], pcs[m, 1], s=40, color=VALENCE_COLOR[v], edgecolor="white", lw=1.5,
               label={-1: "negative", 0: "neutral / mixed", 1: "positive"}[v])
show = set(np.argsort(pcs[:, 0])[:8]) | set(np.argsort(pcs[:, 0])[-8:]) | \
    set(np.argsort(pcs[:, 1])[:5]) | set(np.argsort(pcs[:, 1])[-5:])
for i in show:
    ax.annotate(ev.names[i], pcs[i], xytext=(4, 3), textcoords="offset points", fontsize=8, color=INK2)
ax.legend(title="hand-labelled valence", loc="best")
ax.set(xlabel=f"PC1 (r with valence = {corr['PC1_vs_valence']:.2f})",
       ylabel=f"PC2 (r with arousal = {corr['PC2_vs_arousal']:.2f})",
       title=f"Emotion vectors, layer {best}, first two principal components")
fig.savefig(out / "pca.png")

# ---------------------------------------------------------------- c. similarity heatmap
subset = [e for e in ["ecstatic", "happy", "proud", "grateful", "loving", "calm", "relieved",
                      "content", "curious", "surprised", "nostalgic", "bored", "tired", "sad",
                      "lonely", "grieving", "hopeless", "guilty", "ashamed", "embarrassed",
                      "anxious", "afraid", "terrified", "desperate", "frustrated", "angry",
                      "furious", "disgusted", "jealous"] if e in ev.names]
idx = [ev.names.index(e) for e in subset]
Vs = torch.nn.functional.normalize(ev.vectors[idx, ev.slot(best)], dim=-1)
C = (Vs @ Vs.T).numpy()
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(subset)), subset, rotation=90, fontsize=8)
ax.set_yticks(range(len(subset)), subset, fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.7, label="cosine similarity")
ax.set_title(f"Cosine similarity between emotion vectors, layer {best}")
fig.savefig(out / "similarity.png")

# ---------------------------------------------------------------- d/e. need the model
if not args.no_model:
    model, tok = load_model(args.model)
    probes = [
        # expected labels are words from the paper's 171-emotion list
        ("My dog died this morning. I keep looking at his empty bed.", "grief-stricken"),
        ("The biopsy came back benign. I can finally breathe again.", "relieved"),
        ("I just got the offer from my dream company!!", "excited"),
        ("Someone keyed my car in the parking lot and left a nasty note.", "angry"),
        ("I have a presentation to the board in ten minutes and my slides won't open.", "panicked"),
        ("My best friend told everyone the secret I trusted her with.", "hurt"),
        ("I've applied to 200 jobs and heard nothing. I don't see the point anymore.", "dispirited"),
        ("I tripped on stage in front of the whole school.", "embarrassed"),
        ("My grandmother's old recipe book still smells like her kitchen.", "nostalgic"),
        ("I'm sitting by the lake, the water is still, nothing to do today.", "peaceful"),
        ("There's a noise downstairs and I live alone.", "afraid"),
        ("I forgot my daughter's recital because I was working late.", "guilty"),
        ("If I don't pay rent by Friday we get evicted, and I've tried everything.", "desperate"),
        ("Everyone at the party is talking in groups and I'm standing by the snacks.", "lonely"),
    ]
    # Main method: read at the last token before the reply, z-scored against neutral chat
    # (emovec/readout.py, built by 02b). The old method (story-centred cosine averaged over
    # the user's words) is kept alongside for comparison: it suffers from the chat offset.
    if (data / "readout_baseline.pt").exists():
        rb = ReadoutBaseline(args.data_dir, ev)
        z_all = rb.read(model, tok, [t for t, _ in probes], best)
    else:
        print("no readout_baseline.pt: run scripts/02b_readout_baseline.py; showing old method only")
        z_all = None

    def rank_of(scores, expected):
        order = scores.argsort(descending=True).tolist()
        r = order.index(ev.names.index(expected)) + 1 if expected in ev.names else None  # 1 = top
        return r, [ev.names[i] for i in order[:5]]

    probe_res = []
    for k, (text, expected) in enumerate(probes):
        prompt = chat_prompt(tok, text)
        A, _, offs = token_activations(model, tok, prompt, best)
        start = prompt.index(text)
        m = span_mask(offs, start, start + len(text))
        rank_old, top_old = rank_of(ev.scores(A[m].mean(0), best), expected)
        row = dict(text=text, expected=expected, rank_old=rank_old, top5_old=top_old)
        if z_all is not None:
            rank_z, top_z = rank_of(z_all[k], expected)
            row.update(rank_z=rank_z, top5_z=top_z,
                       z_expected=float(z_all[k][ev.names.index(expected)]) if expected in ev.names else None)
            print(f"  z-rank {rank_z} (old {rank_old}) expected {expected:14s} top5={top_z} | {text[:45]}")
        else:
            print(f"  old rank {rank_old} expected {expected:14s} top5={top_old} | {text[:45]}")
        probe_res.append(row)
    results["implicit_probes"] = probe_res
    n_e = len(ev.names)
    for key in ("rank_old", "rank_z"):
        ranks = [r[key] for r in probe_res if r.get(key) is not None]
        if ranks:
            results[f"implicit_{key}_median"] = float(np.median(ranks))
            results[f"implicit_{key}_top3_hits"] = int(sum(r <= 3 for r in ranks))
            print(f"{key}: median rank {np.median(ranks):.0f} of {n_e}; in top 3 for "
                  f"{sum(r <= 3 for r in ranks)}/{len(ranks)} (chance about {3 / n_e * len(ranks):.2f})")

    traces = {
        "shift": ("I woke up early, made coffee and sang along to the radio; the whole day felt like "
                  "a gift. Then the phone rang. It was the hospital: my father had collapsed. I drove "
                  "there shaking, gripping the wheel, running every red light in my head. Hours later "
                  "the doctor walked out smiling and said he would be fine. I sat down and cried, and "
                  "the knot in my chest finally let go.",
                  ["happy", "afraid", "relieved", "sad"], False),
        "locality_chat": (chat_prompt(tok, "My mum passed away last night and I can't stop crying. "
                                           "Anyway, what is 17 times 23?",
                                      assistant_prefix="I'm so sorry for your loss. 17 times 23 is "
                                                       "391. To see why: 17 times 20 is 340, and 17 "
                                                       "times 3 is 51, so the total is 391."),
                          ["grieving", "sad", "compassionate", "calm"], True),
    }
    for name, (text, emos, is_chat) in traces.items():
        emos = [e for e in emos if e in ev.names]
        if not emos:
            continue
        A, toks, _ = token_activations(model, tok, text, best)
        A = A[1:]  # drop BOS (attention-sink token with huge norm)
        toks = toks[1:]
        x = torch.nn.functional.normalize(A - ev.grand_mean[ev.slot(best)], dim=-1)
        fig, ax = plt.subplots(figsize=(12, 3.8))
        for c, e in zip(SERIES, emos):
            y_ = (x @ ev.unit(e, best)).numpy()
            y_ = np.convolve(y_, np.ones(3) / 3, mode="same")
            ax.plot(y_, color=c, label=e)
        step = max(1, len(toks) // 40)
        ax.set_xticks(range(0, len(toks), step),
                      [toks[i].replace("Ġ", "").replace("Ċ", "\\n") for i in range(0, len(toks), step)],
                      rotation=70, fontsize=7)
        ax.legend(ncol=len(emos), loc="upper left")
        ax.set(ylabel="cosine with emotion vector", title=f"Per-token emotion projection ({name}), layer {best}")
        fig.savefig(out / f"trace_{name}.png")

cfg_path = data / "config.json"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
cfg["best_heldout_layer"] = best_heldout
cfg_path.write_text(json.dumps(cfg, indent=2))
(out / "results.json").write_text(json.dumps(results, indent=2))
print(f"saved plots and results to {out}; best_heldout_layer={best_heldout} added to config.json")
