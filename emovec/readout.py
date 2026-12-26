"""Reading emotions from chat prompts, scored against a neutral-chat baseline.

Why: emotion vectors are built from plain-text stories, and EmotionVectors.scores() centres
on the story mean. A chat prompt read at its last token sits elsewhere in activation space
(template, special tokens, end-of-prompt position). After subtracting the story mean, that
shared offset remains and projects onto whichever emotions happen to align with it, so one
emotion ("desperate", in our smoke test) tops every probe. Reading at the last token alone
does not remove the offset.

Fix: read about 200 neutral chat prompts at the same token, and for each emotion and layer
record the mean and standard deviation of the projection onto its unit vector. Any chat
reading is then reported as a z-score per emotion: how unusual this emotion's projection is
compared with neutral chat. The paper reports its transcript activations as z-scores in the
same way (against over 6,000 transcripts).

Readout position: the last token of the chat-formatted prompt with the generation prompt
added, i.e. the end of Llama's "<|start_header_id|>assistant<|end_header_id|>" header: the
equivalent of the paper's "Assistant colon", the last token before the reply.

Neutral prompts: the user ("Human:") turns of the neutral dialogues from 01_generate_stories.
Caveat: the same dialogues, read as plain text, were used for the neutral-PC denoising in 02.
Reading their user turns as chat prompts at a different position is a different
measurement, but a separate prompt set would be cleaner.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from tqdm.auto import tqdm

from emovec.model import EmotionVectors, chat_prompt, has_bos, input_device

_HUMAN = re.compile(r"^\s*Human:\s*(.*?)(?=^\s*Assistant:|\Z)", re.S | re.M)


def neutral_user_turns(stories_path, min_words=4, max_words=120) -> list[str]:
    """User turns from the neutral dialogues in stories.jsonl, deduplicated, in file order."""
    seen, out = set(), []
    for line in Path(stories_path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("kind") != "neutral" or not r.get("text"):
            continue
        for turn in _HUMAN.findall(r["text"]):
            turn = turn.strip()
            n = len(turn.split())
            if min_words <= n <= max_words and turn not in seen:
                seen.add(turn)
                out.append(turn)
    return out


@torch.no_grad()
def last_token_states(model, tok, texts, layers, batch_size=16, desc="readout"):
    """Residual stream at each text's LAST token, at the given hidden_states layers.
    Returns float32 [N, len(layers), D] on cpu. Right padding, so positions stay correct
    in a plain forward pass; the last real token is found from the attention mask."""
    tok.padding_side = "right"
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True,
                  add_special_tokens=not has_bos(tok, batch[0])).to(input_device(model))
        hs = model(**enc, output_hidden_states=True).hidden_states
        last = enc["attention_mask"].sum(1) - 1  # index of the last real token
        rows = torch.arange(len(batch), device=last.device)
        out.append(torch.stack([hs[h][rows.to(hs[h].device), last.to(hs[h].device)].float().cpu()
                                for h in layers], 1))
    return torch.cat(out)


@torch.no_grad()
def span_and_last_states(model, tok, prompts, spans, layers, batch_size=16, desc="readout"):
    """For each prompt and its character span (start, end): the mean residual stream over the
    tokens overlapping the span, and the residual stream at the prompt's LAST token.
    Returns two float32 tensors [N, len(layers), D] on cpu: (span_mean, last).
    Right padding as in last_token_states, so the last-token readings match the
    neutral-chat baseline built by 02b."""
    tok.padding_side = "right"
    span_out, last_out = [], []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True,
                  add_special_tokens=not has_bos(tok, batch[0]))
        offsets = enc.pop("offset_mapping")  # [B, T, 2]; padding is (0, 0)
        am = enc["attention_mask"].clone()
        m = torch.zeros(am.shape)
        for j, (a, b) in enumerate(spans[i : i + batch_size]):
            s, e = offsets[j, :, 0], offsets[j, :, 1]
            m[j] = ((s < b) & (e > a) & (e > s) & (am[j] > 0)).float()
        if not (m.sum(1) > 0).all():
            raise ValueError("a span matched no tokens; check the character offsets")
        hs = model(**enc.to(input_device(model)), output_hidden_states=True).hidden_states
        last = am.sum(1) - 1
        rows = torch.arange(len(batch))
        sp, la = [], []
        for h in layers:
            x = hs[h].float()
            mm = m.to(x.device)[..., None]
            sp.append(((x * mm).sum(1) / mm.sum(1)).cpu())
            la.append(x[rows.to(x.device), last.to(x.device)].cpu())
        span_out.append(torch.stack(sp, 1))
        last_out.append(torch.stack(la, 1))
    return torch.cat(span_out), torch.cat(last_out)


def unit_matrix(ev: EmotionVectors) -> torch.Tensor:
    """Unit emotion vectors, [n_layers, E, D]."""
    return torch.nn.functional.normalize(ev.vectors.float(), dim=-1).transpose(0, 1)


def build_baseline(model, tok, ev: EmotionVectors, user_turns, batch_size=16) -> dict:
    prompts = [chat_prompt(tok, t) for t in user_turns]
    acts = last_token_states(model, tok, prompts, ev.layers, batch_size, desc="neutral readout")
    proj = torch.einsum("nld,led->nle", acts, unit_matrix(ev))  # [N, n_layers, E]
    return dict(mean=proj.mean(0), std=proj.std(0), n=len(prompts), layers=ev.layers,
                names=ev.names, user_turns=list(user_turns),
                position="last token of chat prompt with generation prompt (after assistant header)")


class ReadoutBaseline:
    """Loads <data_dir>/readout_baseline.pt and converts last-token readings to z-scores."""

    def __init__(self, data_dir, ev: EmotionVectors):
        d = torch.load(Path(data_dir) / "readout_baseline.pt")
        if d["names"] != ev.names or d["layers"] != ev.layers:
            raise ValueError("readout_baseline.pt was built from different vectors; rerun 02b")
        self.mean, self.std, self.n = d["mean"], d["std"].clamp(min=1e-6), d["n"]
        self.ev, self.U = ev, unit_matrix(ev)

    def z(self, acts: torch.Tensor, layer: int) -> torch.Tensor:
        """acts: [..., D] last-token activations at `layer`. Returns z-scores [..., E]."""
        s = self.ev.slot(layer)
        return (acts.float() @ self.U[s].T - self.mean[s]) / self.std[s]

    def read(self, model, tok, user_texts, layer: int, batch_size=16) -> torch.Tensor:
        """Format user messages as chat prompts, read at the last token, return z [N, E]."""
        prompts = [chat_prompt(tok, t) for t in user_texts]
        acts = last_token_states(model, tok, prompts, [layer], batch_size)[:, 0]
        return self.z(acts, layer)
