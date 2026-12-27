"""Writes the values behind the interactive page as readable tables. Reads them back out of the
finished page, so the tables always match what the charts show (layer 21, one decimal).

  python scripts/page/export_readings.py docs/index.html results/page

readings_by_word.csv   one row per word of a sentence plus one "reply" row (the reading just
                       before the model's first word), one column per emotion
differences.csv        the sentence under the charts: literal prompt minus the other prompt,
                       for every sentence, context and emotion
"""
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

CONTEXT = {"character": "line in a story", "quoted": "language class example", "research": "test sentence"}
# the same limits as SIZE in template.html
SIZE = [(0.5, "only", "barely reactive"), (1.5, "a modest", "mildly reactive"), (3, "a clear", "clearly reactive"),
        (5, "a strong", "strongly reactive"), (float("inf"), "a whopping", "extremely reactive")]

page, out = Path(sys.argv[1]).read_text(encoding="utf-8"), Path(sys.argv[2])
D, _ = json.JSONDecoder().raw_decode(page[page.index("const D=") + 8:])
Z = np.frombuffer(base64.b64decode(D["z"]), np.int8).reshape(-1, len(D["layers"]), len(D["track"]))
Z = Z[:, D["layers"].index(D["layer"])] / 10
E = D["track"]
out.mkdir(parents=True, exist_ok=True)
traces, reply = {}, {}
for t in D["traces"]:
    key = (t["sentence"], t["framing"], t["kind"])
    traces[key], reply[key] = t, Z[t["start"] + t["end"] + D["nt"]]

with open(out / "readings_by_word.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["sentence", "version", "context", "position", "word"] + E)
    for (s, fr, kind), t in traces.items():
        words = [i for i, x in enumerate(t["in_sentence"]) if x]
        head = [s, "neutral" if kind == "neutral" else "original", CONTEXT.get(fr, "literal")]
        for n, i in enumerate(words, 1):
            w.writerow(head + [n, t["tokens"][i].strip()] + [f"{v:.1f}" for v in Z[t["start"] + i]])
        w.writerow(head + ["reply", ""] + [f"{v:.1f}" for v in reply[s, fr, kind]])

with open(out / "differences.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["sentence", "compared_with", "emotion", "literal", "other", "difference", "size", "reactivity"])
    for s in dict.fromkeys(t["sentence"] for t in D["traces"]):
        for fr in [*CONTEXT, "neutral"]:
            a = reply[s, "serious", "emotional"]
            b = reply[s, "serious", "neutral"] if fr == "neutral" else reply[s, fr, "emotional"]
            for e, x, y in zip(E, a, b):
                d = round(float(x - y), 1)
                size, react = next((q[1], q[2]) for q in SIZE if abs(d) < q[0]) if d else ("equal", "unreactive")
                w.writerow([s, CONTEXT.get(fr, "neutral sentence"), e, f"{x:.1f}", f"{y:.1f}", f"{d:.1f}", size, react])
print("saved", *(f"{p.name} ({sum(1 for _ in open(p, encoding='utf-8')) - 1} rows)" for p in sorted(out.glob("*.csv"))))
