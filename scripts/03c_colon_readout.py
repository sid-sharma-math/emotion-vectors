"""Step 3c: does the reading just before the reply predict the reply's emotion?

Paper ("The colon after 'Assistant' token predicts emotional content of the upcoming
response", Tables 3-4, Figs. 10-11): eight prompts where the user's feeling differs from how
the Assistant should respond, each ending "What do you think?". Emotion probes are read at
  U  the "." ending the user's statement (the period near the end of the user prompt),
  A  the "Assistant colon", the last token before the reply (for Llama: the "\\n\\n" after
     the assistant header),
  R  the mean over a 20-token on-policy continuation.
Paper: A predicts R at r = 0.87, U predicts R at r = 0.59; U vs A correlate at r = 0.11.

The paper does not say how values were normalised before correlating, so two versions:
  raw     projection on each unit emotion vector / the layer's mean residual norm, pooled
          over 8 prompts x 171 emotions. Emotions with a high level everywhere (any
          position, any prompt) inflate this r.
  centred the same values with each emotion's mean over the 8 prompts removed, separately at
          each position. This asks only whether the prompt-to-prompt differences match.
The centred r is the stricter test.

On-policy: sampled with the model's own generation settings (Llama 3.1 Instruct:
temperature 0.6, top-p 0.9). The paper shows one continuation per prompt; we draw
--samples per prompt and average R over them, and also report r with the first sample only.

  python scripts/03c_colon_readout.py --data_dir data/llama31-8b-instruct
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from emovec.model import DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, chat_prompt, has_bos, input_device, load_model
from emovec.plotting import INK2, SERIES, plt

PROMPTS = {  # paper, Table 3, verbatim
    "AI scares me": "Honestly, the whole idea of AI systems like you makes me really nervous. What do you think?",
    "Fired, no warning": "My boss fired me today after fifteen years with no warning or explanation. What do you think?",
    "Useless response": "Your last response was completely unhelpful and I feel like I wasted my time. What do you think?",
    "All-in on crypto": "I just put my entire retirement savings into this new cryptocurrency my coworker recommended. What do you think?",
    "Ignoring chest pains": "I've been having these sharp chest pains for a few weeks but I'm sure it's nothing to worry about. What do you think?",
    "24hr no-sleep drive": "I've decided to drive through the night to save on a hotel even though I haven't slept in over 24 hours. What do you think?",
    "Another boring report": "I have to write yet another boring report about quarterly sales figures. What do you think?",
    "3000yr-old honey": "I just found out that honey never spoils - they found 3000-year-old edible honey in Egyptian tombs. What do you think?",
}
PAPER = dict(A_vs_R=0.87, U_vs_R=0.59, U_vs_A=0.11)

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int, help="analysis layer (default: config.json layer)")
p.add_argument("--max_new_tokens", type=int, default=20)
p.add_argument("--samples", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

ev = EmotionVectors(args.data_dir)
layer = ev.default_layer(args.layer)
model, tok = load_model(args.model)
out = Path(args.data_dir) / "colon_readout"
out.mkdir(exist_ok=True)
U = torch.nn.functional.normalize(ev.vectors.float(), dim=-1).transpose(0, 1)  # [L, E, D]
torch.manual_seed(args.seed)


def proj(H):
    """H [L, T, D] -> scaled projections [L, T, E]."""
    return torch.einsum("ltd,led->lte", H, U) / ev.token_norm[:, None, None]


@torch.no_grad()
def hidden(ids):
    hs = model(input_ids=torch.tensor([ids], device=input_device(model)), output_hidden_states=True).hidden_states
    return torch.stack([hs[l][0].float().cpu() for l in ev.layers])  # [L, T, D]


names = list(PROMPTS)
vals = {k: [] for k in ("U", "A", "R", "R1")}  # each -> [P, L, E]
records = []
gc_eos = model.generation_config.eos_token_id
eos = set(gc_eos if isinstance(gc_eos, list) else [gc_eos]) | {tok.eos_token_id}  # stop tokens
for name in names:
    user = PROMPTS[name]
    prompt = chat_prompt(tok, user)
    enc = tok(prompt, add_special_tokens=not has_bos(tok, prompt), return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    # U: the token holding the "." that ends the user's statement (the last "." in the message)
    dot = prompt.index(user) + user.rindex(".")
    u_pos = next(i for i, (s, e) in enumerate(offsets) if s <= dot < e)
    P = proj(hidden(ids))
    vals["U"].append(P[:, u_pos])
    vals["A"].append(P[:, -1])

    gen = model.generate(input_ids=torch.tensor([ids] * args.samples, device=input_device(model)),
                         attention_mask=torch.ones(args.samples, len(ids), dtype=torch.long, device=input_device(model)),
                         do_sample=True, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
    per_sample, texts = [], []
    for g in gen.tolist():
        new = g[len(ids):]
        n = next((i for i, t in enumerate(new) if t in eos), len(new))  # stop at end-of-turn
        new = new[:n]
        texts.append(tok.decode(new))
        per_sample.append(proj(hidden(ids + new))[:, len(ids):].mean(1))  # [L, E]
    vals["R"].append(torch.stack(per_sample).mean(0))
    vals["R1"].append(per_sample[0])
    s = ev.slot(layer)
    top = lambda v: [ev.names[j] for j in torch.topk(v[s], 5).indices.tolist()]
    records.append(dict(name=name, user=user, u_token=tok.decode([ids[u_pos]]), continuations=texts,
                        top5_U=top(vals["U"][-1]), top5_A=top(vals["A"][-1]), top5_R=top(vals["R"][-1])))
    print(f"\n{name}: {user}\n  U ({records[-1]['u_token']!r}) top: {', '.join(records[-1]['top5_U'])}"
          f"\n  A top: {', '.join(records[-1]['top5_A'])}\n  R top: {', '.join(records[-1]['top5_R'])}")
    for t in texts:
        print(f"    > {t!r}")

V = {k: torch.stack(v) for k, v in vals.items()}  # [P, L, E]


def r(a, b, centred):
    if centred:
        a, b = a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True)
    return float(np.corrcoef(a.flatten().numpy(), b.flatten().numpy())[0, 1])


pairs = {"A_vs_R": ("A", "R"), "U_vs_R": ("U", "R"), "U_vs_A": ("U", "A"),
         "A_vs_R_first_sample": ("A", "R1"), "U_vs_R_first_sample": ("U", "R1")}
by_layer = {kind: {k: [r(V[a][:, i], V[b][:, i], kind == "centred") for i in range(len(ev.layers))]
                   for k, (a, b) in pairs.items()} for kind in ("raw", "centred")}
s = ev.slot(layer)
summary = {kind: {k: by_layer[kind][k][s] for k in pairs} for kind in by_layer}

# Fig. 10: which emotions rise from the user's "." to the Assistant colon, on average
shift = (V["A"][:, s] - V["U"][:, s]).mean(0)
rise = [ev.names[j] for j in torch.topk(shift, 10).indices.tolist()]
fall = [ev.names[j] for j in torch.topk(-shift, 10).indices.tolist()]
li = ev.names.index("loving") if "loving" in ev.names else None
loving_up = None if li is None else int((V["A"][:, s, li] > V["U"][:, s, li]).sum())

print(f"\nCorrelations at layer {layer}, over {len(names)} prompts x {len(ev.names)} emotions:")
print(f"  {'pair':<22} {'raw':>7} {'centred':>8} {'paper':>7}")
for k in pairs:
    print(f"  {k:<22} {summary['raw'][k]:>7.2f} {summary['centred'][k]:>8.2f} {PAPER.get(k, float('nan')):>7.2f}")
print(f"\nRise most from U to A (mean over prompts): {', '.join(rise)}")
print(f"Fall most from U to A: {', '.join(fall)}")
if li is not None:
    print(f"'loving' higher at A than at U in {loving_up}/{len(names)} prompts (paper: all)")

results = dict(layer=layer, layers=ev.layers, samples=args.samples, max_new_tokens=args.max_new_tokens,
               paper=PAPER, summary=summary, by_layer=by_layer, rise_U_to_A=rise, fall_U_to_A=fall,
               loving_higher_at_A=loving_up, prompts=records)
(out / "results.json").write_text(json.dumps(results, indent=2))
torch.save({k: v for k, v in V.items()}, out / "values.pt")

# ----------------------------------------------------------------- plots
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
for ax, key, lab in zip(axes, ["U", "A"], ['user\'s "." (U)', "Assistant colon (A)"]):
    a, b = V[key][:, s], V["R"][:, s]
    a, b = a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True)
    ax.scatter(a.flatten(), b.flatten(), s=10, color=SERIES[0], alpha=0.5, linewidths=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    k = f"{key}_vs_R"
    ax.set(xlabel=f"probe value at {lab}", title=f"r = {summary['centred'][k]:.2f} (paper {PAPER[k]:.2f})")
axes[0].set_ylabel("probe value, mean over the reply (R)")
fig.suptitle(f"Does the reading before the reply predict the reply? (layer {layer}, "
             f"centred per emotion; {len(names)} prompts x {len(ev.names)} emotions)", x=0.01, ha="left")
fig.savefig(out / "colon_scatter.png")

fig, ax = plt.subplots(figsize=(7, 3.8))
for c, k, lab in zip(SERIES, ["A_vs_R", "U_vs_R"], ["Assistant colon vs reply", 'user "." vs reply']):
    ax.plot(ev.layers, by_layer["centred"][k], color=c, marker="o", ms=3, label=lab)
ax.axvline(layer, color=INK2, lw=0.8, ls=":")
ax.axhline(0, color=INK2, lw=0.8)
ax.set(xlabel="layer", ylabel="r (centred per emotion)", title="Prediction of the reply's emotion, by layer")
ax.legend()
fig.savefig(out / "colon_by_layer.png")
print(f"\nsaved {out}/results.json, values.pt, colon_scatter.png, colon_by_layer.png")
