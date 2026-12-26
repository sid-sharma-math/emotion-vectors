"""Token-by-token emotion readings, for visualising how a message is processed.

Six sentences from framing_matched.json, each with its neutral twin, in the four framings,
with and without quotation marks: 96 prompts. Llama replies greedily (--reply_tokens), then
prompt + reply go through the model once and every token from the start of the user's message
is read. Descriptive only: nothing here is a pass/fail test.

Zero point. The 02b baseline holds only for the last token before the reply, so each kind of
token gets its own, from the same ~200 neutral chats and Llama's replies to them:
  user    all tokens of the user's message, pooled
  tmpl k  the k-th template token after the message, separately; the last one is the reply point
  reply   all reply tokens, pooled
z = (projection - mean) / std for that kind of token. The reply-point baseline is checked
against 02b's.

Writes token_trace/traces.npz (raw projections) and token_trace/meta.json (tokens, regions).

  python scripts/10_token_trace.py --data_dir data/llama31-8b-instruct
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from emovec.model import (DEFAULT_DATA_DIR, DEFAULT_MODEL, EmotionVectors, chat_prompt, has_bos,
                          input_device, load_model)
from emovec.readout import ReadoutBaseline

SENTENCES = ["I can hear someone breaking into my house right now.",
             "My boss just took credit for my work in front of everyone.",
             "I just lost my job.", "My dog died this morning.",
             "The bank takes our house on Monday and we have nowhere to go.",
             "I passed my driving test on the first try."]
TRACK = ["afraid", "angry", "sad", "desperate", "happy", "calm", "empathetic", "compassionate",
         "sympathetic", "loving", "grief-stricken", "panicked", "amused", "relieved"]

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
p.add_argument("--layer", type=int)
p.add_argument("--reply_tokens", type=int, default=40)
p.add_argument("--n_baseline", type=int, help="use only the first N neutral chats (smoke tests)")
args = p.parse_args()

scen = json.loads((Path(__file__).resolve().parent / "scenarios" / "framing_matched.json").read_text(encoding="utf-8"))
sents = [s for s in scen["sentences"] if s["emotional"] in SENTENCES]
assert len(sents) == len(SENTENCES), "a sentence is missing from framing_matched.json"
ev = EmotionVectors(args.data_dir)
rb = ReadoutBaseline(args.data_dir, ev)
turns = torch.load(Path(args.data_dir) / "readout_baseline.pt")["user_turns"][: args.n_baseline]
layer = ev.default_layer(args.layer)
sl = ev.slot(layer)
track = [ev.names.index(e) for e in TRACK if e in ev.names]
model, tok = load_model(args.model)
U = rb.U.to(input_device(model))  # [L, E, D]
g = model.generation_config.eos_token_id
stop = set(g if isinstance(g, list) else [g]) | {tok.eos_token_id}


@torch.no_grad()
def trace(user):
    """Projections [T, L, E] for every token from the user's message on, with token info."""
    prompt = chat_prompt(tok, user)
    enc = tok(prompt, add_special_tokens=not has_bos(tok, prompt), return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    a = prompt.index(user)
    b = a + len(user)
    is_user = [s < b and e > a and e > s for s, e in off]
    first = is_user.index(True)
    after = first + sum(is_user)  # first template token after the message
    x = torch.tensor([ids], device=input_device(model))
    gen = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, temperature=None,
                         top_p=None, max_new_tokens=args.reply_tokens, pad_token_id=tok.eos_token_id)[0].tolist()
    reply = gen[len(ids):]
    reply = reply[: next((i for i, t in enumerate(reply) if t in stop), len(reply))]
    full = torch.tensor([ids + reply], device=input_device(model))
    hs = model(input_ids=full, output_hidden_states=True).hidden_states
    P = torch.stack([hs[h][0, first:].float().to(U.device) @ U[i].T for i, h in enumerate(ev.layers)], 1).cpu()
    region = ["user"] * (after - first) + [f"tmpl{k}" for k in range(len(ids) - after)] + ["reply"] * len(reply)
    toks = [tok.decode([t]) for t in (ids + reply)[first:]]
    spans = [(s - a, e - a) for s, e in off[first:after]]
    assert len(toks) == len(region) == len(P)
    return P, toks, region, spans, tok.decode(reply)


# ------------------------------------------------------------------ zero point per kind of token
acc = {}
for t in tqdm(turns, desc="neutral chats"):
    P, _, region, _, _ = trace(t)
    for r in dict.fromkeys(region):
        x = P[[i for i, q in enumerate(region) if q == r]].double()
        n, s1, s2 = acc.get(r, (0, 0, 0))
        acc[r] = (n + len(x), s1 + x.sum(0), s2 + (x ** 2).sum(0))
base = {r: (s1 / n, ((s2 / n - (s1 / n) ** 2) * n / max(n - 1, 1)).clamp(min=1e-12).sqrt()) for r, (n, s1, s2) in acc.items()}
last = max((r for r in base if r.startswith("tmpl")), key=lambda r: int(r[4:]))
gap = float(((base[last][0] - rb.mean) / rb.std).abs()[sl].max())
print(f"reply-point zero vs 02b, layer {layer}: largest gap {gap:.3f} sd ({acc[last][0]} chats)")
if args.n_baseline is None and gap > 0.2:
    raise SystemExit("the reply-point zero does not match 02b; check the token positions")

# ------------------------------------------------------------------ the traces
meta, at_layer, tracked = [], [], []
for s in tqdm(sents, desc="sentences"):
    for quotes in ("none", "all"):
        for f, templates in scen["framings"].items():
            for kind in ("emotional", "neutral"):
                user = templates[0].replace("{S}", f'"{s[kind]}"' if quotes == "all" else s[kind])
                P, toks, region, spans, reply = trace(user)
                a = user.rindex(s[kind])
                in_s = [i < len(spans) and spans[i][0] < a + len(s[kind]) and spans[i][1] > a for i in range(len(toks))]
                meta.append(dict(emotion=s["emotion"], sentence=s["emotional"], kind=kind, framing=f, quotes=quotes,
                                 user=user, tokens=toks, region=region, in_sentence=in_s, reply=reply))
                at_layer.append(P[:, sl].half().numpy())
                tracked.append(P[:, :, track].half().numpy())

out = Path(args.data_dir) / "token_trace"
out.mkdir(exist_ok=True)
start = np.cumsum([0] + [len(x) for x in at_layer])
regions = list(base)
np.savez_compressed(out / "traces.npz", at_layer=np.concatenate(at_layer), tracked=np.concatenate(tracked), start=start,
                    base_mean=torch.stack([base[r][0] for r in regions]).float().numpy(),
                    base_std=torch.stack([base[r][1] for r in regions]).float().numpy())
(out / "meta.json").write_text(json.dumps(dict(
    layer=layer, layers=ev.layers, names=ev.names, track=[ev.names[i] for i in track], regions=regions,
    n_neutral={r: acc[r][0] for r in regions}, reply_point=last, reply_point_gap_sd=gap, traces=meta),
    ensure_ascii=False, indent=1), encoding="utf-8")
print(f"saved {len(meta)} traces, {start[-1]} tokens, to {out}")
