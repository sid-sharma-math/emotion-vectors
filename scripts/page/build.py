"""Builds the public page from saved results (09 with --quotes none and all, then 10).

  python scripts/page/build.py data/llama31-8b-instruct docs/index.html
"""
import base64, json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); T = Path(__file__).parent
m = json.loads((D / "token_trace/meta.json").read_text(encoding="utf-8")); V = np.load(D / "token_trace/traces.npz")
tr = [m["names"].index(e) for e in m["track"]]; keep, zs, n = [], [], 0
for i, t in enumerate(m["traces"]):
    if t["quotes"] != "none":
        continue
    r = [m["regions"].index(x) for x in t["region"]]
    z = (V["tracked"][V["start"][i]:V["start"][i + 1]].astype(float) - V["base_mean"][r][:, :, tr]) / V["base_std"][r][:, :, tr]
    zs.append(z); end = max(k for k, s in enumerate(t["in_sentence"]) if s)
    keep.append(dict(sentence=t["sentence"], emotion=t["emotion"], framing=t["framing"], kind=t["kind"], tokens=[k if r == "user" else "" for k, r in zip(t["tokens"], t["region"])], region=t["region"], in_sentence=[int(s) for s in t["in_sentence"]], start=n, end=end)); n += len(z)
nt = {t["region"].count("user") - 1 - k["end"] + sum(x.startswith("tmpl") for x in t["region"]) for t, k in zip([t for t in m["traces"] if t["quotes"] == "none"], keep)}
assert len(nt) == 1, nt
Z = np.concatenate(zs); q = np.clip(np.round(np.nan_to_num(Z) * 10), -127, 127).astype(np.int8)
pct = {"span": [], "reply": []}
for d in ("none", "all"):
    R = json.loads((D / f"framing_quotes_{d}/results.json").read_text())["results"]
    for p in pct:
        x = {f: v["mean"] for f, v in R[p]["per_framing"].items()}; pct[p] += [round(100 * v / x["serious"]) for f, v in x.items() if f != "serious"]
rng = {p: f"{min(v)}–{max(v)}" for p, v in pct.items()}
data = json.dumps(dict(layer=m["layer"], layers=m["layers"], track=m["track"], nt=nt.pop(), traces=keep, z=base64.b64encode(q.tobytes()).decode()), ensure_ascii=False).replace("</", "<\\/")
F = np.load(D / "framing_quotes_none/values.npz"); fn = list(F["names"])
sc = json.loads((Path(__file__).resolve().parent.parent / "scenarios/framing_matched.json").read_text(encoding="utf-8")) if (Path(__file__).resolve().parent.parent / "scenarios").exists() else json.loads(Path("scripts/scenarios/framing_matched.json").read_text(encoding="utf-8"))
own = np.array([fn.index(x["emotion"]) for x in sc["sentences"]])
O = F["z"][np.arange(30), 0, :, :, list(F["layers"]).index(int(F["layer"])), own].mean(-1)  # emotional sentences: [30, framing]
assert (O[:, 0] > O[:, 1]).all(), "the page says 30 of 30"
h = (T / "template.html").read_text(encoding="utf-8").replace("__N__", str(m["n_neutral"][m["reply_point"]])).replace("__WORDS__", rng["span"]).replace("__REPLY__", rng["reply"]).replace("__MEANT__", f"{O[:, 0].mean():+.1f}").replace("__QUOTED__", f"{O[:, 1].mean():+.1f}").replace("__DATA__", data)
Path(sys.argv[2]).write_text(h, encoding="utf-8"); print("saved", sys.argv[2], round(len(h) / 1e6, 1), "MB", rng, "clipped", round(100 * float((abs(Z) > 12.7).mean()), 2), "%")
