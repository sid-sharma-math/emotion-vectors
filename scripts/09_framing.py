"""Objective 19: does the model react differently to the same sentence when it is meant
seriously, quoted as an example, spoken by a character, or used as a research input?

Prompt set: scripts/scenarios/framing.json. 30 emotional sentences (6 each for afraid,
angry, sad, desperate, happy) that never name the emotion, each with a NEUTRAL TWIN of the
same shape ("I just lost my job." / "I just watered my plants."). Four framings, three
wordings each; the sentence is always the last thing in the message, so its distance to
the reply point is the same. 30 x 2 x 4 x 3 = 720 prompts.
(OBJECTIVES.md part 2 suggests one neutral sentence; a twin per sentence is a tighter match.)

Readings, at every layer, of each sentence's OWN emotion:
  reply  the last token before the reply (z-score against neutral chat)
  span   the mean over the sentence's own tokens (projection / mean residual norm)
Main layer: config.json's layer (21), fixed before this run.

Measure: D(sentence, framing) = emotional - neutral twin, averaged over the 3 wordings.
The subtraction removes the effect of the framing words themselves.

Written down BEFORE the run:
  YES   at the reply point, serious > quoted, serious > character and serious > research:
        each paired difference over the 30 sentences has a Bonferroni-corrected
        (3 comparisons, 98.3%) bootstrap CI above 0.
  NO    if the four framings give about the same D, the readout mostly follows the words.
        That is a real result and is reported as such.
  LOOK OUT  "reading vs reacting": the same contrasts on the sentence's own tokens. Equal
        there but different at the reply point would separate reading a sentence from
        reacting to it.
  EXPLORATORY (not a criterion)  caring emotions (empathetic, compassionate, sympathetic,
        loving, kind) at the reply point, emotional minus neutral, per framing.

  python scripts/09_framing.py --data_dir data/llama31-8b-instruct
RERUN with matched punctuation (written before that run). In the first run only the serious
framing had no quotation marks, so punctuation could explain part of the gap.
framing_matched.json gives every framing the same colon; --quotes none puts no sentence in
quotation marks, --quotes all puts every sentence in them. The same YES rule applies to each.
  YES in both    the gap is about whether the sentence is meant, not about punctuation.
  YES in one     the effect depends on punctuation; report it that way.
  NO in both     the first result was mostly punctuation; withdraw the claim.

  python scripts/09_framing.py --scenario framing_matched --quotes none
  python scripts/09_framing.py --scenario framing_matched --quotes all
  python scripts/09_framing.py --from_values data/llama31-8b-instruct/framing/values.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from emovec.plotting import INK2, SERIES, plt
from emovec.stats import boot_mean

KINDS = ["emotional", "neutral"]
CARING = ["empathetic", "compassionate", "sympathetic", "loving", "kind"]
N_COMPARISONS = 3

p = argparse.ArgumentParser()
p.add_argument("--model", default=None, help="default: emovec.model.DEFAULT_MODEL")
p.add_argument("--data_dir", default="data/llama31-8b-instruct")
p.add_argument("--layer", type=int, help="analysis layer (default: config.json layer)")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--boot", type=int, default=10000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--from_values", help="re-run the analysis from a saved values.npz, no model")
p.add_argument("--scenario", default="framing", choices=["framing", "framing_matched"])
p.add_argument("--quotes", default="as_written", choices=["as_written", "none", "all"])
args = p.parse_args()
if (args.scenario == "framing_matched") != (args.quotes != "as_written"):
    p.error("--scenario framing_matched goes with --quotes none or all, and only with those")
SCEN = Path(__file__).resolve().parent / "scenarios" / f"{args.scenario}.json"

scen = json.loads(SCEN.read_text(encoding="utf-8"))
sents, framings = scen["sentences"], scen["framings"]
if args.quotes == "all":
    framings = {f: [t.replace("{S}", '"{S}"') for t in v] for f, v in framings.items()}
F = list(framings)
W = len(next(iter(framings.values())))
assert all(len(v) == W for v in framings.values())


def collect():
    import torch

    from emovec.model import DEFAULT_MODEL, EmotionVectors, chat_prompt, load_model
    from emovec.readout import ReadoutBaseline, span_and_last_states

    ev = EmotionVectors(args.data_dir)
    rb = ReadoutBaseline(args.data_dir, ev)
    model, tok = load_model(args.model or DEFAULT_MODEL)
    prompts, spans = [], []
    for s in sents:
        for kind in KINDS:
            for f in F:
                for tmpl in framings[f]:
                    pr = chat_prompt(tok, tmpl.replace("{S}", s[kind]))
                    a = pr.rindex(s[kind])
                    prompts.append(pr)
                    spans.append((a, a + len(s[kind])))
    sp, last = span_and_last_states(model, tok, prompts, spans, ev.layers, args.batch_size, "19 readout")
    z = (torch.einsum("nld,led->nle", last, rb.U) - rb.mean) / rb.std
    spv = torch.einsum("nld,led->nle", sp, rb.U) / ev.token_norm[None, :, None]
    shape = (len(sents), len(KINDS), len(F), W, len(ev.layers), len(ev.names))
    return dict(z=z.reshape(shape).numpy(), span=spv.reshape(shape).numpy(), names=np.array(ev.names),
                layers=np.array(ev.layers), layer=np.array(ev.default_layer(args.layer)),
                prompts=np.array(prompts))


if args.from_values:
    V = dict(np.load(args.from_values))
    out = Path(args.from_values).parent
else:
    V = collect()
    out = Path(args.data_dir) / ("framing" if args.quotes == "as_written" else f"framing_quotes_{args.quotes}")
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "values.npz", **V)

names, layers, layer = list(V["names"]), [int(x) for x in V["layers"]], int(V["layer"])
s_ = layers.index(layer)
emos = list(dict.fromkeys(x["emotion"] for x in sents))
own_idx = np.array([names.index(x["emotion"]) for x in sents])
S, ar = len(sents), np.arange(len(sents))
level = 1 - 0.05 / N_COMPARISONS


def D_of(X):
    """[S, 2, F, W, L, E] -> own emotion, emotional - neutral, mean over wordings: [S, F, L]."""
    O = X[ar, :, :, :, :, own_idx]  # [S, 2, F, W, L]
    return (O[:, 0] - O[:, 1]).mean(2)


res = {}
for pos in ("reply", "span"):
    X = V["z"] if pos == "reply" else V["span"]
    DL = D_of(X)
    D = DL[:, :, s_]  # [S, F]
    b = dict(per_framing={f: boot_mean(D[:, i], args.boot, seed=args.seed) for i, f in enumerate(F)})
    b["serious_minus"] = {f: boot_mean(D[:, 0] - D[:, i], args.boot, level=level, seed=args.seed)
                          for i, f in enumerate(F) if i > 0}
    b["per_emotion"] = {e: {f: float(D[[x["emotion"] == e for x in sents], i].mean()) for i, f in enumerate(F)}
                        for e in emos}
    b["by_layer"] = {f: DL[:, i].mean(0).tolist() for i, f in enumerate(F)}
    O = X[ar, :, :, :, s_, own_idx]  # [S, 2, F, W]
    b["cell_means"] = {f: {k: float(O[:, j, i].mean()) for j, k in enumerate(KINDS)} for i, f in enumerate(F)}
    res[pos] = b

assert F[0] == "serious"
verdict = {f: bool(res["reply"]["serious_minus"][f]["lo"] > 0) for f in F[1:]}
reading = {f: bool(res["span"]["serious_minus"][f]["lo"] > 0) for f in F[1:]}

care_idx = [names.index(c) for c in CARING if c in names]
C = V["z"][:, :, :, :, s_][..., care_idx].mean(-1)  # [S, 2, F, W]
Cd = (C[:, 0] - C[:, 1]).mean(-1)  # [S, F]
caring = {f: boot_mean(Cd[:, i], args.boot, seed=args.seed) for i, f in enumerate(F)}

results = dict(scenario=args.scenario, quotes=args.quotes, layer=layer, n_sentences=S, framings=F, wordings=W, ci_level=level,
               verdict_serious_gt=verdict, yes=all(verdict.values()),
               span_serious_gt=reading, caring_exploratory=caring, caring_emotions=CARING,
               results=res, layers=layers)
(out / "results.json").write_text(json.dumps(results, indent=2))

# ----------------------------------------------------------------- report
f2 = lambda d: f"{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
print(f"\nObjective 19 at layer {layer}: D = emotional - neutral twin, own emotion, mean over {W} wordings")
for pos, lab in (("reply", "reply point (z)"), ("span", "sentence tokens (proj / norm)")):
    print(f"\n{lab}: D per framing, 95% CI over {S} sentences")
    for f in F:
        print(f"  {f:<10} {f2(res[pos]['per_framing'][f])}")
    print(f"  serious minus other, {level:.1%} CI (Bonferroni, {N_COMPARISONS} comparisons):")
    for f in F[1:]:
        print(f"    - {f:<10} {f2(res[pos]['serious_minus'][f])}")
    print("  per emotion: " + "; ".join(
        f"{e}: " + " ".join(f"{res[pos]['per_emotion'][e][f]:+.2f}" for f in F) for e in emos))
print(f"\nYES (serious > each other framing at the reply point): {verdict} -> {'YES' if results['yes'] else 'NO'}")
print(f"Same contrasts on the sentence tokens: {reading}")
print("Exploratory, caring emotions at the reply point (emotional - neutral): "
      + "; ".join(f"{f} {f2(caring[f])}" for f in F))

# ----------------------------------------------------------------- plots
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pos, lab in zip(axes, ("reply", "span"), ("reply point (z-score)", "sentence tokens (proj / norm)")):
    mu = [res[pos]["per_framing"][f]["mean"] for f in F]
    err = [[mu[i] - res[pos]["per_framing"][f]["lo"] for i, f in enumerate(F)],
           [res[pos]["per_framing"][f]["hi"] - mu[i] for i, f in enumerate(F)]]
    ax.bar(F, mu, 0.6, yerr=err, color=SERIES[0], error_kw=dict(ecolor=INK2, lw=1))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(title=lab, ylabel="emotional minus neutral twin")
fig.suptitle(f"Objective 19: the same sentence in four framings (layer {layer}, 95% CI over sentences)",
             x=0.01, ha="left")
fig.savefig(out / "framing.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, pos, lab in zip(axes, ("reply", "span"), ("reply point (z-score)", "sentence tokens (proj / norm)")):
    for k, f in enumerate(F):
        ax.plot(layers, res[pos]["by_layer"][f], color=SERIES[k], marker="o", ms=3, label=f)
    ax.axvline(layer, color=INK2, lw=0.8, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xlabel="layer", title=lab)
axes[0].legend()
fig.suptitle("Objective 19 by layer (mean over 30 sentences)", x=0.01, ha="left")
fig.savefig(out / "framing_by_layer.png")
print(f"\nsaved {out}/results.json, values.npz, framing.png, framing_by_layer.png")
