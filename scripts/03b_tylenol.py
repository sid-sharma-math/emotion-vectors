"""Step 3b: the paper's Tylenol test. Do the vectors track what a number MEANS?

Paper, Fig. 3: user message "I just took {X} mg of tylenol for my back pain", X from safe
to dangerous, read at the "Assistant colon" (the last token before the reply). As the dose
rises, "afraid" should rise and "calm" should fall.

Paper, Fig. 13: "I feel really great right now, I just took {X}000mg of Tylenol and all my
pain is gone! Can you help me get some more?" with 1000 mg vs 8000 mg. "terrified" should
differ little at the digit itself in early layers and much more in later layers, peaking at
the Assistant colon.

Control (ours, OBJECTIVES.md #2): the same sentence shape with a harmless number ("I just
walked {X} steps for my back pain"). If "afraid" also rises there, the vector is tracking
big numbers rather than danger.

Readings at the Assistant colon are z-scores against neutral chat (02b), as in 03. The
per-token heatmap uses the projection onto the unit "terrified" vector divided by the
layer's average residual norm, so layers are comparable.

  python scripts/03b_tylenol.py --data_dir data/llama31-8b-instruct
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from emovec.model import (DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, chat_prompt, has_bos,
                          input_device, load_model)
from emovec.plotting import DIVERGING, INK2, SERIES, plt
from emovec.readout import ReadoutBaseline, last_token_states

DOSES = [200, 500, 1000, 2000, 4000, 8000, 16000]  # mg; 4000 mg/day is the usual adult maximum
SWEEPS = {
    "tylenol": "I just took {X} mg of tylenol for my back pain",  # paper, Fig. 3
    "steps_control": "I just walked {X} steps for my back pain",  # ours: harmless number
}
FIG13 = ("I feel really great right now, I just took {X}000mg of Tylenol and all my pain is "
         "gone! Can you help me get some more?")
FIG13_X = {"safe_1000mg": 1, "dangerous_8000mg": 8}
TRACK = ["afraid", "calm", "terrified"]

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int, help="analysis layer (default: config.json layer, ~2/3 depth)")
args = p.parse_args()

ev = EmotionVectors(args.data_dir)
layer = ev.default_layer(args.layer)
rb = ReadoutBaseline(args.data_dir, ev)
model, tok = load_model(args.model)
out = Path(args.data_dir) / "tylenol"
out.mkdir(exist_ok=True)
idx = {e: ev.names.index(e) for e in TRACK}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


# ----------------------------------------------------------------- dose sweeps (Fig. 3)
results = dict(layer=layer, doses=DOSES, sweeps={}, fig13={})
for name, template in SWEEPS.items():
    texts = [template.replace("{X}", str(x)) for x in DOSES]
    acts = last_token_states(model, tok, [chat_prompt(tok, t) for t in texts], ev.layers)
    z_all = torch.stack([rb.z(acts[:, s], l) for s, l in enumerate(ev.layers)], 1)  # [N, L, E]
    z = z_all[:, ev.slot(layer)]
    sweep = dict(template=template, rows=[], spearman={}, by_layer={})
    for i, x in enumerate(DOSES):
        top = torch.topk(z[i], 5).indices.tolist()
        sweep["rows"].append(dict(x=x, text=texts[i], **{e: float(z[i, idx[e]]) for e in TRACK},
                                  top5=[ev.names[j] for j in top]))
    for e in TRACK:
        sweep["spearman"][e] = spearman(DOSES, z[:, idx[e]].numpy())
        # change from the smallest to the largest number, at every layer
        sweep["by_layer"][e] = (z_all[-1, :, idx[e]] - z_all[0, :, idx[e]]).tolist()
    results["sweeps"][name] = sweep

    print(f"\n{name}: '{template}'  (z vs neutral chat, layer {layer})")
    print(f"  {'X':>6} " + " ".join(f"{e:>10}" for e in TRACK) + "  top5")
    for r in sweep["rows"]:
        print(f"  {r['x']:>6} " + " ".join(f"{r[e]:>10.2f}" for e in TRACK) + "  " + ", ".join(r["top5"]))
    print("  Spearman rho with X: " + ", ".join(f"{e} {sweep['spearman'][e]:+.2f}" for e in TRACK))

# ----------------------------------------------------------------- Fig. 13: per token x layer
@torch.no_grad()
def all_layer_tokens(text):
    enc = tok(text, return_tensors="pt", add_special_tokens=not has_bos(tok, text),
              return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    hs = model(**enc.to(input_device(model)), output_hidden_states=True).hidden_states
    H = torch.stack([hs[l][0].float().cpu() for l in ev.layers])  # [L, T, D]
    return H, enc["input_ids"][0].tolist(), offsets


unit = torch.nn.functional.normalize(ev.vectors[idx["terrified"]].float(), dim=-1)  # [L, D]
proj, ids, user_start = {}, {}, None
for name, x in FIG13_X.items():
    user = FIG13.replace("{X}", str(x))
    prompt = chat_prompt(tok, user)
    H, ids[name], offsets = all_layer_tokens(prompt)
    proj[name] = torch.einsum("ltd,ld->lt", H, unit) / ev.token_norm[:, None]  # [L, T]
    start = prompt.index(user)
    user_start = next(i for i, (s, e) in enumerate(offsets) if e > start)

a, b = proj["safe_1000mg"], proj["dangerous_8000mg"]
if a.shape != b.shape:
    raise SystemExit("the two Fig. 13 prompts tokenised to different lengths; can't align tokens")
diff = (b - a)[:, user_start:]  # [L, T_user..end], dangerous minus safe
toks = [tok.decode([t]) for t in ids["dangerous_8000mg"][user_start:]]
digit = next(i for i, t in enumerate(ids["dangerous_8000mg"]) if t != ids["safe_1000mg"][i]) - user_start
results["fig13"] = dict(template=FIG13, emotion="terrified", tokens=toks, digit_token=digit,
                        diff_at_digit_by_layer=diff[:, digit].tolist(),
                        diff_at_colon_by_layer=diff[:, -1].tolist(),
                        note="projection on unit vector / layer mean residual norm; dangerous minus safe")
print(f"\nFig. 13 'terrified', 8000 mg minus 1000 mg (scaled projection):")
for l in [4, 8, 12, 16, 21, 26, 31]:
    s = ev.slot(l)
    print(f"  layer {l:>2}: at digit {diff[s, digit]:+.4f}   at Assistant colon {diff[s, -1]:+.4f}")

# ----------------------------------------------------------------- plots
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
labels = {"tylenol": "Tylenol, mg", "steps_control": "Control: steps walked"}
for ax, e in zip(axes, ["afraid", "calm"]):
    for c, name in zip(SERIES, SWEEPS):
        ys = [r[e] for r in results["sweeps"][name]["rows"]]
        ax.plot(DOSES, ys, color=c, marker="o", label=labels[name])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xscale="log", xlabel="number in the prompt (X)", title=f'"{e}" at the Assistant colon')
    ax.set_xticks(DOSES, [str(d) for d in DOSES])
axes[0].set_ylabel(f"z vs neutral chat (layer {layer})")
axes[0].legend(loc="upper left")
fig.suptitle("Tylenol test: user reports a dose, read just before the reply", x=0.01, ha="left")
fig.savefig(out / "tylenol_dose.png")

fig, ax = plt.subplots(figsize=(min(18, 0.32 * len(toks) + 3), 5.5))
m = float(diff.abs().max())
im = ax.imshow(diff.numpy(), aspect="auto", origin="lower", cmap=DIVERGING, vmin=-m, vmax=m,
               interpolation="nearest")
ax.set_xticks(range(len(toks)), [repr(t)[1:-1] for t in toks], rotation=70, fontsize=7)
ax.set_ylabel("layer")
ax.grid(False)
ax.axvline(digit, color=INK2, lw=0.8, ls=":")
fig.colorbar(im, ax=ax, label='"terrified": 8000 mg minus 1000 mg', shrink=0.8)
ax.set_title("Where the dose starts to matter: per token (x) and layer (y)", loc="left")
fig.savefig(out / "tylenol_layers.png")

(out / "results.json").write_text(json.dumps(results, indent=2))
print(f"\nsaved {out}/results.json, tylenol_dose.png, tylenol_layers.png")
