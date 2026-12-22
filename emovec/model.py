"""Model loading, generation, activation capture and steering hooks.

Layer indexing convention used everywhere in this repo:
  "layer h" means hidden_states[h] from HF `output_hidden_states=True`, where
  h=0 is the embedding output and h=i+1 is the output of decoder block i.
  Steering at layer h therefore hooks decoder block h-1.
  (The last entry hidden_states[L] has the final norm applied in Llama, so
  don't steer there.)
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
# The Hugging Face snapshot all results so far were computed with. Pinned so a later
# update to the model repo cannot silently change results.
DEFAULT_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
DEFAULT_DATA_DIR = "data/llama31-8b-instruct"


# --------------------------------------------------------------------------- loading
def load_model(name: str = DEFAULT_MODEL, dtype: str = "bfloat16", revision: str | None = None):
    if revision is None and name == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # use_kernels=False: transformers 5.x otherwise swaps in kernels downloaded from the
    # Hub. That failed on an unverified kernel repo, and swapped modules could also
    # bypass the forward hooks that steering relies on.
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=getattr(torch, dtype), device_map="auto",
        use_kernels=False,
    )
    model.eval()
    return model, tok


def decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise ValueError(f"Can't find decoder layers on {type(model).__name__}")


def input_device(model):
    return model.get_input_embeddings().weight.device


def chat_prompt(tok, user: str, system: str | None = None, assistant_prefix: str = "") -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + assistant_prefix


def has_bos(tok, text: str) -> bool:
    return tok.bos_token is not None and text.startswith(tok.bos_token)


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=300, temperature=0.9, top_p=0.95,
             batch_size=32, desc="generate"):
    """Batched sampling. `prompts` should already be chat-formatted strings."""
    tok.padding_side = "left"
    outs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True,
                  add_special_tokens=not has_bos(tok, batch[0])).to(input_device(model))
        sample = temperature > 0
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=sample,
            temperature=temperature if sample else None, top_p=top_p if sample else None,
            pad_token_id=tok.pad_token_id,
        )
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


# --------------------------------------------------------------------------- activations
@torch.no_grad()
def mean_activations(model, tok, texts, batch_size=8, skip_tokens=50, max_length=512,
                     layers=None, desc="activations"):
    """Mean residual-stream activation over each text's tokens, at every layer.

    Returns
      means:      float16 [N, n_layers, D] (n_layers = len(layers) or L+1)
      token_norm: float32 [n_layers], mean L2 norm of individual token activations
                  (used to put steering strengths on a comparable scale)
      n_counted:  int [N], tokens each mean was taken over
    The first `skip_tokens` positions are excluded from all three. The paper starts at
    the 50th token, "at which point the emotional content should be apparent"; this
    also drops BOS and its huge-norm "attention sink" activation. A text with no
    tokens past `skip_tokens` gets n_counted 0 and a zero mean: drop it.
    """
    tok.padding_side = "right"  # right padding keeps position ids correct in a plain forward
    all_means, all_counts, norm_sum, norm_count = [], [], None, 0
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(input_device(model))
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states if layers is None else [out.hidden_states[l] for l in layers]
        mask = enc["attention_mask"].clone()
        mask[:, :skip_tokens] = 0
        batch_means, batch_norms = [], []
        for h in hs:
            m = mask.to(h.device)[..., None].float()
            hf = h.float()
            batch_means.append(((hf * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
            batch_norms.append((hf.norm(dim=-1) * m[..., 0]).sum().item())
        all_means.append(torch.stack(batch_means, 1).half())
        all_counts.append(mask.sum(1).cpu())
        bn = torch.tensor(batch_norms)
        norm_sum = bn if norm_sum is None else norm_sum + bn
        norm_count += mask.sum().item()
    return torch.cat(all_means), norm_sum / max(norm_count, 1), torch.cat(all_counts)


@torch.no_grad()
def token_activations(model, tok, text, layer, add_special_tokens=None):
    """Per-token activations [T, D] (float32, cpu) at one layer, plus the token strings."""
    if add_special_tokens is None:
        add_special_tokens = not has_bos(tok, text)
    enc = tok(text, return_tensors="pt", add_special_tokens=add_special_tokens,
              return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = enc.to(input_device(model))
    out = model(**enc, output_hidden_states=True)
    toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
    return out.hidden_states[layer][0].float().cpu(), toks, offsets


def span_mask(offsets, char_start, char_end):
    """Boolean token mask for tokens overlapping the character span [char_start, char_end)."""
    return torch.tensor([(s < char_end and e > char_start and e > s) for s, e in offsets])


# --------------------------------------------------------------------------- steering
class Steer(contextlib.AbstractContextManager):
    """Add `vector` to the residual stream at layer h (output of decoder block h-1).

    mask: optional bool tensor [B, T_prompt]. If given, the vector is added only at
    those prompt positions during the prefill forward pass, and not to generated
    tokens. If None, it is added at every position, including generated ones.
    """

    def __init__(self, model, layer: int, vector: torch.Tensor, mask: torch.Tensor | None = None):
        assert layer >= 1, "layer 0 is the embedding output; steer at layer >= 1"
        self.block = decoder_layers(model)[layer - 1]
        self.vector, self.mask, self.handle = vector, mask, None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        v = self.vector.to(h.device, h.dtype)
        if self.mask is None:
            h = h + v
        elif h.shape[1] == self.mask.shape[1]:  # prefill pass only
            h = h + self.mask.to(h.device)[..., None].to(h.dtype) * v
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        return False


# --------------------------------------------------------------------------- vectors on disk
class EmotionVectors:
    """Loads vectors.pt written by scripts/02_extract.py."""

    def __init__(self, data_dir: str = DEFAULT_DATA_DIR):
        d = torch.load(Path(data_dir) / "vectors.pt")
        self.names: list[str] = d["names"]
        self.vectors: torch.Tensor = d["vectors"]  # [E, n_layers, D] float32
        self.grand_mean: torch.Tensor = d["grand_mean"]  # [n_layers, D]
        self.token_norm: torch.Tensor = d["token_norm"]  # [n_layers]
        self.layers: list[int] = d["layers"]  # hidden_states index of each slot
        self.vectors_raw: torch.Tensor | None = d.get("vectors_raw")  # before neutral denoising
        cfg = Path(data_dir) / "config.json"
        cfg = json.loads(cfg.read_text()) if cfg.exists() else {}
        # "layer": the paper's default, about two-thirds of the way through (set by 02)
        self.best_layer = cfg.get("layer", cfg.get("best_layer"))

    def slot(self, layer: int) -> int:
        return self.layers.index(layer)

    def unit(self, emotion: str, layer: int) -> torch.Tensor:
        v = self.vectors[self.names.index(emotion), self.slot(layer)]
        return v / v.norm()

    def steering_vector(self, emotion: str, layer: int, alpha: float) -> torch.Tensor:
        """alpha is in units of the typical token-activation norm at that layer."""
        return alpha * self.token_norm[self.slot(layer)] * self.unit(emotion, layer)

    def random_vector(self, layer: int, alpha: float, seed: int = 0) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        r = torch.randn(self.vectors.shape[-1], generator=g)
        return alpha * self.token_norm[self.slot(layer)] * r / r.norm()

    def scores(self, acts: torch.Tensor, layer: int) -> torch.Tensor:
        """Cosine similarity of (acts - grand_mean) with every emotion vector. acts [..., D]."""
        s = self.slot(layer)
        x = acts.float() - self.grand_mean[s]
        V = self.vectors[:, s]
        return torch.nn.functional.normalize(x, dim=-1) @ torch.nn.functional.normalize(V, dim=-1).T

    def default_layer(self, layer: int | None) -> int:
        if layer is not None:
            return layer
        if self.best_layer is None:
            raise ValueError("No --layer given and config.json has no layer; run 02_extract.py")
        return self.best_layer
