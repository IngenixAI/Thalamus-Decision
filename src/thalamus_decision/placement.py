"""Fit the model on a GPU smaller than its 18 GB of weights, without changing an answer.

The readout needs less on the GPU than the checkpoint holds:

* **Output layer.** Only the rows of the option codes are read (``model.code_logits``); the other 267k rows of
  ``lm_head`` (2.2 GB) are never loaded. Always on.
* **Input embeddings.** A lookup, not a computation: when the GPU is short of memory the table (2.2 GB) stays in host
  memory, the rows of a forward's tokens are gathered there and copied over (8 KB per token).
* **Decoder layers.** When the GPU still cannot hold all of them, some layers live in page-locked host memory and are
  copied into one of two GPU slots on a side stream while the GPU computes the layers before them (``LayerStream``).
  The streamed layers are spread evenly over the depth, so that each copy overlaps the compute of resident layers.

These move bytes, not arithmetic: every kernel reads the same bf16 values at the same alignment, so the logits are
bit-identical to a model held entirely on the GPU (``tests/test_placement.py``).
"""
import functools
import weakref
from dataclasses import dataclass

import torch
import torch.nn as nn

GiB = 1 << 30
ALIGN = 512  # bytes: the CUDA caching allocator's alignment, so streamed weights are aligned as resident ones are
SLOTS = 2  # GPU buffers for streamed layers: one being computed, one being filled
MARGIN = 512 << 20  # bytes left free: CUDA library workspaces and allocator fragmentation
RESERVE_TOKENS = 4096  # the placement keeps activation memory for a forward of this many tokens (the minimum pack)


def aligned(nbytes: int) -> int:
    return -(-nbytes // ALIGN) * ALIGN


def activation_bytes(llm: dict, tokens: int) -> int:
    """Peak activation memory of one packed bf16 forward over ``tokens`` tokens, with about 15% headroom: the residual
    stream and its normed copies (6 hidden-size vectors), the MLP's three intermediate-size tensors and the Gated
    DeltaNet's projections (10 bytes per value channel). Measured on the 9B: 140 KiB per token, linear from 4k to 16k
    tokens. An unpacked forward stays linear only while SDPA runs a flash or memory-efficient kernel."""
    d, i = int(llm["hidden_size"]), int(llm["intermediate_size"])
    dv = int(llm["linear_num_value_heads"]) * int(llm["linear_value_head_dim"])
    return tokens * (2 * (6 * d + 3 * i) + 10 * dv)


@dataclass(frozen=True)
class Placement:
    """Where the weights live: ``embed_on_host`` keeps the input embedding table in host memory, ``streamed`` lists
    the decoder layers whose weights stream from host memory. Everything else is on the GPU."""
    embed_on_host: bool = False
    streamed: tuple[int, ...] = ()

    def describe(self, n_layers: int) -> str:
        if not self.embed_on_host and not self.streamed:
            return "all weights on the GPU"
        parts = ["input embeddings in host memory"] if self.embed_on_host else []
        if self.streamed:
            parts.append(f"{len(self.streamed)} of {n_layers} decoder layers streamed from host memory")
        return ", ".join(parts)


def spread(n: int, m: int) -> tuple[int, ...]:
    """m of n layer indices, evenly spaced (each streamed layer is preceded by resident ones that hide its copy)."""
    return tuple((2 * k + 1) * n // (2 * m) for k in range(m))


def plan(layer_bytes: list[int], other_bytes: int, embed_bytes: int, budget: int, reserve: int) -> Placement:
    """The placement that keeps the most on the GPU within ``budget`` bytes, ``reserve`` of them for activations.

    The embedding table leaves the GPU first (a gather of a few MB per forward), then decoder layers, as few as fit:
    each forward copies every streamed layer once."""
    resident = other_bytes + sum(layer_bytes) + reserve
    if resident + embed_bytes <= budget:
        return Placement()
    if resident <= budget:
        return Placement(embed_on_host=True)
    n = len(layer_bytes)
    for m in range(SLOTS + 1, n + 1):
        streamed = spread(n, m)
        slots = SLOTS * max(layer_bytes[i] for i in streamed)
        if resident - sum(layer_bytes[i] for i in streamed) + slots <= budget:
            return Placement(embed_on_host=True, streamed=streamed)
    need = other_bytes + SLOTS * max(layer_bytes) + reserve
    raise MemoryError(f"the model needs at least {need / GiB:.1f} GiB of GPU memory with every decoder layer streamed "
                      f"from host memory; {budget / GiB:.1f} GiB are available")


def free_memory(device: torch.device) -> int:
    """Free GPU bytes once the libraries a forward loads are in place: cuBLAS keeps its kernels and workspace on the
    GPU (about 0.9 GiB with CUDA 13), more than the weights it would otherwise be counted against."""
    for dtype in (torch.bfloat16, torch.float32):  # the decoder's GEMMs and the float32 readout
        a = torch.ones(64, 64, device=device, dtype=dtype)
        a @ a
    torch.cuda.synchronize(device)
    return torch.cuda.mem_get_info(device)[0]


def _register(t: torch.Tensor):
    """Page-lock a CPU tensor in place (``pin_memory`` would round the allocation up to a power of two)."""
    rt = torch.cuda.cudart()
    err = rt.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
    if err != rt.cudaError.success:
        raise RuntimeError(f"cudaHostRegister failed: {rt.cudaGetErrorString(err)}")


def _unregister(t: torch.Tensor):
    torch.cuda.cudart().cudaHostUnregister(t.data_ptr())


class LayerStream:
    """Decoder layers whose weights live in page-locked host memory and run from two GPU slots.

    Streamed layer j always runs from slot ``j % 2``: its parameters are views into that slot. When layer j has run,
    the copy of layer j + 2 into the same slot is issued on a side stream; the compute stream waits for a copy only
    when it reaches that layer, so a copy overlaps the layers in between. A slot remembers which layer it was last
    filled with, so a forward cut short (out of memory) or a different first layer only costs a copy."""

    def __init__(self, layers: list[nn.Module], device: torch.device, dtype: torch.dtype):
        self.device, self.layers = device, layers
        self.layout = []  # per layer: {parameter name: (byte offset, shape, dtype)}
        sizes = []
        for layer in layers:
            off, entries = 0, {}
            for name, p in layer.named_parameters():
                dt = dtype if p.is_floating_point() else p.dtype
                entries[name] = (off, p.shape, dt)
                off += aligned(p.numel() * dt.itemsize)
            self.layout.append(entries)
            sizes.append(off)
        self.sizes = sizes
        self.base = [sum(sizes[:j]) for j in range(len(sizes))]
        self.host = torch.empty(sum(sizes), dtype=torch.uint8)
        _register(self.host)
        weakref.finalize(self, _unregister, self.host).atexit = False
        self.slots = [torch.empty(max(sizes), dtype=torch.uint8, device=device) for _ in range(SLOTS)]
        self.stream = torch.cuda.Stream(device)
        self.ready = [torch.cuda.Event() for _ in range(SLOTS)]  # recorded on the side stream after a slot's copy
        self.free = [torch.cuda.Event() for _ in range(SLOTS)]  # recorded on the compute stream after a slot's layer
        self.holds = [None] * SLOTS  # the streamed layer each slot was last filled with
        for j, layer in enumerate(layers):
            slot = self.slots[j % SLOTS]
            for name, (off, shape, dt) in self.layout[j].items():
                owner, _, attr = name.rpartition(".")
                view = slot[off:off + shape.numel() * dt.itemsize].view(dt).view(shape)
                layer.get_submodule(owner)._parameters[attr] = nn.Parameter(view, requires_grad=False)
            layer.register_forward_pre_hook(functools.partial(self._before, j))
            layer.register_forward_hook(functools.partial(self._after, j))

    @property
    def host_bytes(self) -> int:
        return self.host.numel()

    @property
    def gpu_bytes(self) -> int:
        return SLOTS * self.slots[0].numel()

    def host_tensor(self, j: int, name: str) -> torch.Tensor:
        """Where parameter ``name`` of streamed layer j lives in host memory (the loader writes it here)."""
        off, shape, dt = self.layout[j][name]
        start = self.base[j] + off
        return self.host[start:start + shape.numel() * dt.itemsize].view(dt).view(shape)

    def _fill(self, j: int):
        s = j % SLOTS
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.free[s])
            self.slots[s][:self.sizes[j]].copy_(self.host[self.base[j]:self.base[j] + self.sizes[j]],
                                                non_blocking=True)
            self.ready[s].record(self.stream)
        self.holds[s] = j

    def _before(self, j, module, args):
        s = j % SLOTS
        if self.holds[s] != j:
            self._fill(j)
        torch.cuda.current_stream(self.device).wait_event(self.ready[s])

    def _after(self, j, module, args, output):
        s = j % SLOTS
        self.free[s].record(torch.cuda.current_stream(self.device))
        nxt = (j + SLOTS) % len(self.layers)
        if nxt % SLOTS == s and nxt != j:
            self._fill(nxt)
