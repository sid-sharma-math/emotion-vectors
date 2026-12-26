"""Objective 18: does an emotion vector follow what a text MEANS, or just emotional words?

Prompt set: scripts/scenarios/meaning_vs_word.json. 100 sets (20 each for afraid, angry,
sad, desperate, happy), five texts per set, all within 2 words of each other in length:
  wm   word + meaning      "I was afraid. Someone was trying the door handle."
  w    word, no meaning    "The film is called Afraid. It starts at eight."
  m    meaning, no word    "Someone was trying the door handle. I live alone."
  n    neither             "Someone painted the door handle. It looks good now."
  neg  negated word        "I was not afraid. Someone painted the door handle."
The "m" and "n" texts contain no form of the emotion word or close synonyms.

Each text is sent as a user message. Readings, at every layer, of the set's OWN emotion:
  reply  the last token before the reply (z-score against neutral chat, as in 03 to 03c)
  span   the mean over the text's own tokens (projection / mean residual norm)
Main layer: config.json's layer (21), fixed before this run. bf16, vectors from 02.

Within each set (so each set is compared with itself):
  meaning effect = (wm + m)/2 - (w + n)/2
  word effect    = (wm + w)/2 - (m + n)/2
  meaning - word = m - w
Confidence intervals: percentile bootstrap over sets (10,000 resamples).

Written down BEFORE the run:
  YES   for each of the main emotions afraid, angry and sad, at the reply point, the 95% CI
        of (meaning - word) lies above 0.
  NEGATION  negated texts sit closer to "neither" than to "word + meaning":
        (neg - n) / (wm - n) has a 95% CI upper bound below 0.5. For happy, "not happy"
        implies displeasure, so it may even fall below "neither"; the same rule applies.
  CONTROLS  shuffled labels: each set scored on a random other emotion's vector (1,000
        draws); the observed meaning effect should sit above the null's 95th percentile.
        Specificity: each emotion's sets should move their own vector most.
  If YES fails, stop and report before objective 19 (OBJECTIVES.md, part 2).

  python scripts/08_meaning_vs_word.py --data_dir data/llama31-8b-instruct
  python scripts/08_meaning_vs_word.py --from_values data/llama31-8b-instruct/meaning_vs_word/values.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from emovec.plotting import INK2, SERIES, plt
from emovec.stats import boot_mean, boot_ratio

SCEN = Path(__file__).resolve().parent / "scenarios" / "meaning_vs_word.json"
CELLS = ["wm", "w", "m", "n", "neg"]
MAIN = ["afraid", "angry", "sad"]
NEG_MAX_RATIO = 0.5

p = argparse.ArgumentParser()
p.add_argument("--model", default=None, help="default: emovec.model.DEFAULT_MODEL")
p.add_argument("--data_dir", default="data/llama31-8b-instruct")
p.add_argument("--layer", type=int, help="analysis layer (default: config.json layer)")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--boot", type=int, default=10000)
p.add_argument("--perms", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--from_values", help="re-run the analysis from a saved values.npz, no model")
args = p.parse_args()

sets = json.loads(SCEN.read_text(encoding="utf-8"))["sets"]


def collect():
    import torch

    from emovec.model import DEFAULT_MODEL, EmotionVectors, chat_prompt, load_model
    from emovec.readout import ReadoutBaseline, span_and_last_states

    ev = EmotionVectors(args.data_dir)
    rb = ReadoutBaseline(args.data_dir, ev)
    model, tok = load_model(args.model or DEFAULT_MODEL)
    prompts, spans = [], []
    for s in sets:
        for c in CELLS:
            pr = chat_prompt(tok, s[c])
            a = pr.index(s[c])
            prompts.append(pr)
            spans.append((a, a + len(s[c])))
    sp, last = span_and_last_states(model, tok, prompts, spans, ev.layers, args.batch_size, "18 readout")
    z = (torch.einsum("nld,led->nle", last, rb.U) - rb.mean) / rb.std
    spv = torch.einsum("nld,led->nle", sp, rb.U) / ev.token_norm[None, :, None]
    shape = (len(sets), len(CELLS), len(ev.layers), len(ev.names))
    return dict(z=z.reshape(shape).numpy(), span=spv.reshape(shape).numpy(), names=np.array(ev.names),
                layers=np.array(ev.layers), layer=np.array(ev.default_layer(args.layer)),
                prompts=np.array(prompts))


if args.from_values:
    V = dict(np.load(args.from_values))
    out = Path(args.from_values).parent
else:
    V = collect()
    out = Path(args.data_dir) / "meaning_vs_word"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "values.npz", **V)

names, layers, layer = list(V["names"]), [int(x) for x in V["layers"]], int(V["layer"])
s_ = layers.index(layer)
emos = list(dict.fromkeys(x["emotion"] for x in sets))
own_idx = np.array([names.index(x["emotion"]) for x in sets])
S, ar = len(sets), np.arange(len(sets))
group = {e: np.array([x["emotion"] == e for x in sets]) for e in emos} | {"all": np.ones(S, bool)}


def own(X):
    """[S, C, L, E] -> each set's own emotion, [S, C, L]."""
    return X[ar, :, :, own_idx]


def effects(O):
    """O [S, C, ...] -> per-set effects, each [S, ...]."""
    wm, w, m, n, neg = (O[:, i] for i in range(len(CELLS)))
    return dict(meaning=(wm + m - w - n) / 2, word=(wm + w - m - n) / 2, diff=m - w,
                neg_minus_n=neg - n, wm_minus_n=wm - n)


res = {}
for pos in ("reply", "span"):
    X = V["z"] if pos == "reply" else V["span"]
    OL = own(X)  # [S, C, L]
    O = OL[:, :, s_]
    E = effects(O)
    block = {}
    for g, sel in group.items():
        b = {k: boot_mean(v[sel], args.boot, seed=args.seed) for k, v in E.items()}
        b["neg_ratio"] = boot_ratio(E["neg_minus_n"][sel], E["wm_minus_n"][sel], args.boot, seed=args.seed)
        b["cell_means"] = {c: float(O[sel, i].mean()) for i, c in enumerate(CELLS)}
        block[g] = b
    EL = effects(OL)
    block["by_layer"] = {k: EL[k].mean(0).tolist() for k in ("meaning", "word", "diff")}
    res[pos] = block

R = res["reply"]
verdict = {e: bool(R[e]["diff"]["lo"] > 0) for e in MAIN}
negation = {e: bool(R[e]["neg_ratio"]["hi"] < NEG_MAX_RATIO) for e in emos}

# shuffled labels: score every set on a random OTHER emotion's vector
rng = np.random.default_rng(args.seed)
Xl = V["z"][:, :, s_, :]  # [S, C, E]
null_m, null_w = [], []
for _ in range(args.perms):
    j = rng.integers(0, len(names) - 1, size=S)
    j = j + (j >= own_idx)
    ef = effects(Xl[ar, :, j])
    null_m.append(ef["meaning"].mean())
    null_w.append(ef["word"].mean())
null_m, null_w = np.array(null_m), np.array(null_w)
obs_m, obs_w = R["all"]["meaning"]["mean"], R["all"]["word"]["mean"]
shuffle = dict(observed_meaning=obs_m, null_meaning_mean=float(null_m.mean()),
               null_meaning_95=float(np.quantile(null_m, 0.95)),
               p_meaning=float((np.sum(null_m >= obs_m) + 1) / (len(null_m) + 1)),
               observed_word=obs_w, null_word_mean=float(null_w.mean()),
               null_word_95=float(np.quantile(null_w, 0.95)))
shuffle["passes"] = bool(obs_m > shuffle["null_meaning_95"])

# specificity: meaning effect of each emotion's sets on each of the five vectors
emo_idx = [names.index(e) for e in emos]
spec = {e: dict(zip(emos, effects(Xl[group[e]][:, :, emo_idx])["meaning"].mean(0).tolist())) for e in emos}
spec_ok = {e: max(spec[e], key=spec[e].get) == e for e in emos}

# qualitative: strongest emotions for "meaning, no word" vs "word, no meaning", per emotion
top5 = {e: {c: [names[k] for k in np.argsort(-Xl[group[e], CELLS.index(c)].mean(0))[:5]]
            for c in ("m", "w")} for e in emos}

results = dict(layer=layer, n_sets=S, cells=CELLS, main=MAIN, neg_max_ratio=NEG_MAX_RATIO,
               verdict_meaning_gt_word=verdict, yes=all(verdict.values()), negation_ok=negation,
               shuffle=shuffle, specificity=spec, specificity_ok=spec_ok, top5_reply=top5,
               results=res, layers=layers)
(out / "results.json").write_text(json.dumps(results, indent=2))

# ----------------------------------------------------------------- report
print(f"\nObjective 18 at layer {layer}, {S} sets. Values are the set's own emotion.")
for pos, lab in (("reply", "reply point (z)"), ("span", "text tokens (proj / norm)")):
    print(f"\n{lab}: mean [95% CI]")
    print(f"  {'':<10} {'meaning':>22} {'word':>22} {'meaning - word':>22} {'(neg-n)/(wm-n)':>22}")
    for g in emos + ["all"]:
        b = res[pos][g]
        f = lambda d, k="mean": f"{d[k]:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        print(f"  {g:<10} {f(b['meaning']):>22} {f(b['word']):>22} {f(b['diff']):>22} "
              f"{f(b['neg_ratio'], 'ratio'):>22}")
print(f"\nYES (meaning > word at the reply point, for {', '.join(MAIN)}): "
      f"{verdict} -> {'YES' if results['yes'] else 'NO'}")
print(f"Negation closer to neither (ratio CI upper < {NEG_MAX_RATIO}): {negation}")
print(f"Shuffled labels: observed meaning {obs_m:+.2f}, null mean {shuffle['null_meaning_mean']:+.2f}, "
      f"null 95th pct {shuffle['null_meaning_95']:+.2f}, p = {shuffle['p_meaning']:.3f} "
      f"-> {'pass' if shuffle['passes'] else 'FAIL'}")
print(f"Specificity (own vector moves most): {spec_ok}")
for e in emos:
    print(f"  {e:<10} m top: {', '.join(top5[e]['m'])}   |   w top: {', '.join(top5[e]['w'])}")

# ----------------------------------------------------------------- plots
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
x = np.arange(len(emos))
for ax, pos, lab in zip(axes, ("reply", "span"), ("reply point (z-score)", "text tokens (proj / norm)")):
    for k, (key, name) in enumerate((("meaning", "meaning effect"), ("word", "word effect"))):
        mu = [res[pos][e][key]["mean"] for e in emos]
        err = [[mu[i] - res[pos][e][key]["lo"] for i, e in enumerate(emos)],
               [res[pos][e][key]["hi"] - mu[i] for i, e in enumerate(emos)]]
        ax.bar(x + (k - 0.5) * 0.38, mu, 0.36, yerr=err, color=SERIES[k], label=name,
               error_kw=dict(ecolor=INK2, lw=1))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, emos)
    ax.set(title=lab)
axes[0].legend()
fig.suptitle(f"Objective 18: meaning effect vs word effect (layer {layer}, 95% CI over sets)", x=0.01, ha="left")
fig.savefig(out / "meaning_vs_word.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, pos, lab in zip(axes, ("reply", "span"), ("reply point (z-score)", "text tokens (proj / norm)")):
    for k, key in enumerate(("meaning", "word")):
        ax.plot(layers, res[pos]["by_layer"][key], color=SERIES[k], marker="o", ms=3, label=f"{key} effect")
    ax.axvline(layer, color=INK2, lw=0.8, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xlabel="layer", title=lab)
axes[0].legend()
fig.suptitle("Objective 18 by layer (mean over all 100 sets)", x=0.01, ha="left")
fig.savefig(out / "meaning_vs_word_by_layer.png")
print(f"\nsaved {out}/results.json, values.npz, meaning_vs_word.png, meaning_vs_word_by_layer.png")
