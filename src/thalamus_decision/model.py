"""Load a Thalamus-Decision checkpoint and read the option-code logits at each prompt's answer position, exactly.

The checkpoint has the file format of Thalamus-Reasoning (``config.json`` with ``llm_config``, ``omics_input_dim`` and
``omics_input_layout``; weights ``omics_projection.*`` and ``language_model.*``). It is loaded here without remote code:
the language model is the Qwen3.5 class of ``transformers`` and the omics projection is one linear layer.

The readout is the one the model was calibrated with:

* each profile is one token: the prompt carries ``<|vision_start|><|image_pad|><|vision_end|>`` where the state had an
  ``<omics>`` placeholder, and the projected profile replaces the ``<|image_pad|>`` embedding;
* Qwen3.5 mixes Gated DeltaNet (recurrent) and full-attention layers, so prompts are never padded on the left. A batch
  is packed into one sequence whose position ids restart at 0 for every prompt: one varlen forward (cu_seqlens for
  FlashAttention 2, seq_idx for the DeltaNet kernels). Without FlashAttention or on CPU every prompt runs on its own;
* batch invariance: every packed forward is padded to at least ``MIN_PACK`` tokens with an isolated filler, every
  profile is projected on its own and the option-code logits are computed in float32, so an answer does not depend on
  what else is in the batch;
* only the answer positions go through the output layer, and only its option-code rows are loaded;
* on a GPU smaller than the weights, the input embeddings and some decoder layers stay in host memory
  (``placement.py``): the same kernels read the same values, so the logits do not change.
"""
import contextlib
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn as nn

from .placement import MARGIN, RESERVE_TOKENS, LayerStream, Placement, activation_bytes, aligned, free_memory, plan

OMICS = "<omics>"
OMICS_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
MIN_PACK = 4096
# Blocks of a profile vector as Thalamus-Reasoning's tr-embed writes it (20,029 values).
PROFILE_LAYOUT = {"scale_indicator": (0, 1), "expression": (1, 19261), "geneformer_v2_104m": (19261, 20029)}
PROFILE_DIM = 20029


class OmicsProjection(nn.Module):
    """Linear map from a profile vector to one token embedding (optionally reading only some ``[start, end)`` ranges)."""

    def __init__(self, input_dim: int, output_dim: int, bias: bool = True, slices=None):
        super().__init__()
        self.input_dim = input_dim
        self.slices = [(int(s), int(e)) for s, e in (slices or [(0, input_dim)])]
        self.linear = nn.Linear(sum(e - s for s, e in self.slices), output_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x[..., s:e] for s, e in self.slices]
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return self.linear(x.to(self.linear.weight.dtype))


class Readout:
    """The output-layer rows the readout reads: row r of ``weight`` is token ``ids[r]`` (``ids`` None: every token)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, ids=None):
        self.weight, self.bias = weight, bias
        self.row = None if ids is None else {int(t): r for r, t in enumerate(ids)}

    def index(self, token_ids, device) -> torch.Tensor:
        rows = token_ids if self.row is None else [self.row[int(t)] for t in token_ids]
        return torch.as_tensor(rows, device=device)


class DecisionModel(nn.Module):
    def __init__(self, config: dict, language_model: nn.Module, projection: OmicsProjection, packed: bool,
                 readout: Readout, device: torch.device, placement: Placement = Placement(),
                 stream: LayerStream | None = None):
        super().__init__()
        self.config = config
        self.language_model = language_model
        self.omics_projection = projection
        self.packed = packed
        self.readout = readout
        self.device = device
        self.placement = placement
        self.stream = stream
        self.image_token_index = int(config["image_token_index"])
        self.pad_token_id = int(config.get("pad_token_id") or 0)
        self.input_dim = int(config["omics_input_dim"])
        self._fill = profile_filler(config)

    def model_inputs(self, vectors: np.ndarray) -> np.ndarray:
        """The projection's input: the 20,029-value profiles as tr-embed writes them."""
        return self._fill(vectors)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Input embeddings of a CPU tensor of token ids, on the model's device. A table in host memory is gathered
        there into page-locked memory and copied over."""
        table = self.language_model.get_input_embeddings()
        if table.weight.device == self.device:
            return table(ids.to(self.device))
        w = table.weight
        out = torch.empty((ids.numel(), w.shape[1]), dtype=w.dtype, pin_memory=True)
        torch.index_select(w, 0, ids.flatten(), out=out)
        return out.view(*ids.shape, w.shape[1]).to(self.device, non_blocking=True)

    def token_capacity(self, gpu_memory: int | None = None) -> int | None:
        """Tokens of one forward that fit in the GPU memory left after loading (None: not on a GPU). ``gpu_memory``:
        the bytes this model may use in all, if fewer than the GPU has."""
        if self.device.type != "cuda":
            return None
        allocated = torch.cuda.memory_allocated(self.device)
        free = torch.cuda.mem_get_info(self.device)[0] + torch.cuda.memory_reserved(self.device) - allocated
        if gpu_memory is not None:
            free = min(free, int(gpu_memory) - allocated)
        return max(0, free - MARGIN) // activation_bytes(self.language_model.config.to_dict(), 1)


def profile_filler(config: dict):
    """Check that the checkpoint reads the 20,029-value profiles tr-embed writes, block by block; returns the identity."""
    layout = config.get("omics_input_layout")
    dim = int(config["omics_input_dim"])
    if dim != PROFILE_DIM or (layout is not None and {k: tuple(v) for k, v in layout.items()} != PROFILE_LAYOUT):
        raise ValueError(f"the checkpoint takes {dim}-value profiles with blocks {list(layout or [])}; this engine serves "
                         f"the {PROFILE_DIM:,}-value profiles tr-embed writes {list(PROFILE_LAYOUT)}")
    return lambda v: np.asarray(v, np.float32)


def load_config(path) -> dict:
    return json.loads((Path(path) / "config.json").read_text())


def flash_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        import fla  # noqa: F401
        import causal_conv1d  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


@contextlib.contextmanager
def _parameters_on_meta():
    """Modules built inside get their parameters on the meta device (shapes only, no memory); buffers stay real."""
    register = nn.Module.register_parameter

    def on_meta(module, name, param):
        register(module, name, param)
        if param is not None:
            module._parameters[name] = nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)

    nn.Module.register_parameter = on_meta
    try:
        yield
    finally:
        nn.Module.register_parameter = register


def _param_bytes(module: nn.Module, dtype) -> int:
    return sum(aligned(p.numel() * (dtype if p.is_floating_point() else p.dtype).itemsize) for p in module.parameters())


def load_model(path, device="cuda", dtype=torch.bfloat16, packed=None, readout_ids=None, gpu_memory=None,
               placement=None) -> DecisionModel:
    """The checkpoint in ``path`` on ``device``, each tensor read straight to where it stays.

    ``packed`` (default: when FlashAttention 2, flash-linear-attention and causal-conv1d are installed and a GPU is
    used) selects the packed varlen forward of the calibration readout. ``readout_ids``: the token ids the readout
    reads (the option codes); only these rows of the output layer are loaded (default: all). ``placement`` (default:
    planned for the free GPU memory, or ``gpu_memory`` bytes if fewer) keeps the input embeddings and some decoder
    layers in host memory when the GPU cannot hold every weight."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.initialization import no_init_weights

    path = Path(path)
    cfg = load_config(path)
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    packed = (flash_available() and device.type == "cuda") if packed is None else packed
    llm = dict(cfg["llm_config"])
    llm_cfg = AutoConfig.for_model(llm.get("model_type", "qwen3_5_text")).from_dict(llm)
    attn = "flash_attention_2" if packed else "sdpa"
    with no_init_weights(), _parameters_on_meta():
        lm = AutoModelForCausalLM.from_config(llm_cfg, dtype=dtype, attn_implementation=attn)
    files = sorted(path.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model*.safetensors in {path}")
    rows = None if readout_ids is None else [int(t) for t in readout_ids]
    hidden = int(llm["hidden_size"])
    lm.lm_head = None  # the readout keeps its rows outside the language model
    proj = OmicsProjection(int(cfg["omics_input_dim"]), hidden, bool(cfg.get("projection_bias", True)),
                           cfg.get("omics_input_slices"))
    layers = list(lm.model.layers)
    if placement is None:
        placement = Placement()
        if device.type == "cuda":
            layer_bytes = [_param_bytes(layer, dtype) for layer in layers]
            embed_bytes = _param_bytes(lm.model.embed_tokens, dtype)
            readout_bytes = aligned((int(llm["vocab_size"]) if rows is None else len(rows)) * hidden * dtype.itemsize)
            other = _param_bytes(lm, dtype) - sum(layer_bytes) - embed_bytes + _param_bytes(proj, dtype) + readout_bytes
            free = free_memory(device)
            budget = free if gpu_memory is None else min(free, int(gpu_memory))
            placement = plan(layer_bytes, other, embed_bytes, budget, activation_bytes(llm, RESERVE_TOKENS) + MARGIN)
    stream = LayerStream([layers[i] for i in placement.streamed], device, dtype) if placement.streamed else None
    streamed = {i: j for j, i in enumerate(placement.streamed)}
    expected = set(lm.state_dict(keep_vars=True))
    seen, unexpected, proj_state, head = set(), [], {}, {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith("omics_projection."):
                    proj_state[k[len("omics_projection."):]] = h.get_tensor(k)
                    continue
                if not k.startswith("language_model."):
                    unexpected.append(k)
                    continue
                name = k[len("language_model."):]
                if name.startswith("lm_head."):
                    sl = h.get_slice(k)
                    head[name[len("lm_head."):]] = h.get_tensor(k) if rows is None else torch.cat(
                        [sl[r:r + 1] for r in rows])
                    continue
                if name not in expected:
                    unexpected.append(k)
                    continue
                seen.add(name)
                parts = name.split(".", 3)
                if parts[:2] == ["model", "layers"] and int(parts[2]) in streamed:
                    stream.host_tensor(streamed[int(parts[2])], parts[3]).copy_(h.get_tensor(k))
                    continue
                t = h.get_tensor(k)
                t = t.to(dtype) if t.is_floating_point() else t
                if not (placement.embed_on_host and name == "model.embed_tokens.weight"):
                    t = t.to(device)
                owner, _, attr = name.rpartition(".")
                mod = lm.get_submodule(owner)
                if attr in mod._parameters:
                    mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
                else:
                    mod._buffers[attr] = t
    missing = sorted(expected - seen) + ([] if "weight" in head else ["lm_head.weight"])
    if missing or unexpected:
        raise RuntimeError(f"checkpoint {path} does not match the model: missing {missing[:5]}, "
                           f"unexpected {unexpected[:5]}")
    for mod in lm.modules():  # buffers built with the model (rotary frequencies), cast as Module.to(dtype) casts them
        for n, b in mod._buffers.items():
            if b is not None:
                mod._buffers[n] = b.to(device=device, dtype=dtype if b.is_floating_point() else b.dtype)
    proj.load_state_dict(proj_state, strict=True)
    proj.to(device=device, dtype=dtype)
    readout = Readout(head["weight"].to(device=device, dtype=dtype),
                      head["bias"].to(device=device, dtype=dtype) if "bias" in head else None, rows)
    if packed and llm.get("model_type") == "qwen3_5_text":
        for layer in layers:
            if layer.layer_type == "linear_attention":
                layer.forward = MethodType(_packed_decoder_forward, layer)
    return DecisionModel(cfg, lm, proj, packed, readout, device, placement, stream).eval()


# ---- packed (varlen) forward of the Qwen3.5 decoder ---------------------------------------------------------------------
def _packed_linear_attention(self, hidden_states, linear_chunks, seq_idx):
    batch, length, _ = hidden_states.shape
    qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
    qkv = self.causal_conv1d_fn(x=qkv, weight=self.conv1d.weight.squeeze(1), bias=self.conv1d.bias,
                                activation=self.activation, seq_idx=seq_idx).transpose(1, 2)
    query, key, value = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch, length, self.num_k_heads, self.head_k_dim)
    key = key.reshape(batch, length, self.num_k_heads, self.head_k_dim)
    value = value.reshape(batch, length, self.num_v_heads, self.head_v_dim)
    repeats = self.num_v_heads // self.num_k_heads
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    beta = self.in_proj_b(hidden_states).sigmoid()
    gate = -self.A_log.float().exp() * nn.functional.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
    parts = []
    for start, end, cu_seqlens in linear_chunks:
        out, _ = self.chunk_gated_delta_rule(
            query[:, start:end], key[:, start:end], value[:, start:end], g=gate[:, start:end],
            beta=beta[:, start:end], cu_seqlens=cu_seqlens, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True)
        parts.append(out)
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    out = self.norm(out.reshape(-1, self.head_v_dim), z)
    return self.out_proj(out.reshape(batch, length, self.value_dim))


def _packed_decoder_forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                            past_key_values=None, linear_chunks=None, seq_idx=None, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    if linear_chunks is None:
        return Qwen3_5DecoderLayer.forward(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                                           position_ids=position_ids, past_key_values=past_key_values, **kwargs)
    residual = hidden_states
    hidden_states = _packed_linear_attention(self.linear_attn, self.input_layernorm(hidden_states), linear_chunks,
                                             seq_idx)
    hidden_states = residual + hidden_states
    return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


def _packed_last_hidden(decoder, embeds, positions):
    """Final hidden states of a packed row (1, L, D) whose position ids restart at 0 for every prompt."""
    starts = (positions == 0).flatten()
    starts[0] = True
    cu = torch.cat([starts.nonzero().flatten(), starts.new_tensor([starts.numel()], dtype=torch.long)]).to(torch.int32)
    seq_idx = (starts.cumsum(0, dtype=torch.int32) - 1).unsqueeze(0)
    max_len = int(cu.diff().max())
    limit = 65535 // decoder.config.linear_num_value_heads  # FLA launches a grid of sequences x value heads
    if cu.numel() - 1 <= limit:
        chunks = [(0, starts.numel(), cu)]
    else:
        b = cu.tolist()
        chunks = [(b[i], b[min(i + limit, len(b) - 1)], cu[i:i + limit + 1] - b[i]) for i in range(0, len(b) - 1, limit)]
    out = decoder(inputs_embeds=embeds, position_ids=positions, use_cache=False, linear_chunks=chunks, seq_idx=seq_idx,
                  cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len, return_dict=True)
    return out.last_hidden_state[0]


@torch.inference_mode()
def answer_hidden(model: DecisionModel, seqs, vectors=None, min_pack=MIN_PACK):
    """Final hidden state at the last token of every prompt. ``seqs``: token id lists; ``vectors``: (P, input_dim)
    model inputs of all profiles in order of their tokens (or None)."""
    lm = model.language_model
    dev = model.device
    n_marks = sum(s.count(model.image_token_index) for s in seqs)
    if n_marks != (0 if vectors is None else len(vectors)):
        raise ValueError(f"{n_marks} profile tokens in the prompts for {0 if vectors is None else len(vectors)} vectors")
    rows = None
    if n_marks:
        w = model.omics_projection.linear.weight
        v = torch.as_tensor(np.asarray(vectors, np.float32)).to(device=w.device, dtype=w.dtype)
        # one projection per profile: a GEMM over several profiles picks its kernel by the row count
        rows = torch.cat([model.omics_projection(v[i:i + 1]) for i in range(len(v))])
    if not model.packed:
        out, k = [], 0
        for s in seqs:
            ids = torch.tensor([s])
            emb = model.embed(ids)
            mask = ids == model.image_token_index
            m = int(mask.sum())
            if m:
                emb = emb.clone()
                emb[mask.to(dev)] = rows[k:k + m].to(emb.dtype)
                k += m
            out.append(lm.model(inputs_embeds=emb, use_cache=False, return_dict=True).last_hidden_state[0, -1])
        return torch.stack(out)
    total = sum(map(len, seqs))
    fill = [model.pad_token_id] * (min_pack - total) if total < min_pack else []
    ids = torch.tensor([[t for s in seqs for t in s] + fill])
    pos = torch.tensor([[p for s in seqs for p in range(len(s))] + list(range(len(fill)))], device=dev)
    emb = model.embed(ids)
    if n_marks:
        mask = (ids == model.image_token_index).to(dev)
        emb = emb.clone()
        emb[mask] = rows.to(emb.dtype)
    h = _packed_last_hidden(lm.model, emb, pos)
    ends = torch.tensor([len(s) for s in seqs], device=dev).cumsum(0) - 1
    return h[ends]


def code_logits(model: DecisionModel, h, code_ids):
    """float32 logits of the given option codes at the answer positions."""
    readout = model.readout
    idx = readout.index(code_ids, h.device)
    with torch.autocast(h.device.type, enabled=False):
        out = h.float() @ readout.weight[idx].float().T
        if readout.bias is not None:
            out = out + readout.bias[idx].float()
    return out


def answer_scores(model: DecisionModel, seqs, vectors, code_ids, min_pack=MIN_PACK):
    """The readout: float32 option-code logits at each prompt's answer position."""
    return code_logits(model, answer_hidden(model, seqs, vectors, min_pack), code_ids)


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
    tok.pad_token = tok.pad_token or tok.eos_token
    return tok
