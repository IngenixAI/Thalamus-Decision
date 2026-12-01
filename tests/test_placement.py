"""Placement: a tiny random Qwen3.5 checkpoint in the Thalamus format; its logits must not depend on where the weights
live (all on the GPU, embeddings in host memory, decoder layers streamed from host memory)."""
import json

import numpy as np
import pytest
import torch

from thalamus_decision.model import PROFILE_DIM, PROFILE_LAYOUT, answer_scores, load_model
from thalamus_decision.placement import GiB, Placement, plan

IMAGE = 500
CODES = [10, 11, 12, 13]
LLM = {
    "model_type": "qwen3_5_text", "vocab_size": 512, "hidden_size": 128, "intermediate_size": 256,
    "num_hidden_layers": 6, "layer_types": ["linear_attention", "linear_attention", "full_attention"] * 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "attn_output_gate": True,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4, "hidden_act": "silu", "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [3, 3, 2]},
    "tie_word_embeddings": False, "dtype": "bfloat16",
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(0)
    lm = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3_5_text").from_dict(LLM)).to("cpu", torch.bfloat16)
    # noise on every tensor: the zero-initialised norms would hide a norm loaded in the wrong place
    state = {f"language_model.{k}": (v.float() + torch.randn(v.shape) * 0.1).to(v.dtype)
             for k, v in lm.state_dict().items()}
    state["omics_projection.linear.weight"] = (torch.randn(LLM["hidden_size"], PROFILE_DIM) * 0.01).to(torch.bfloat16)
    state["omics_projection.linear.bias"] = torch.zeros(LLM["hidden_size"], dtype=torch.bfloat16)
    folder = tmp_path_factory.mktemp("tiny")
    save_file(state, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({
        "image_token_index": IMAGE, "pad_token_id": 0, "omics_input_dim": PROFILE_DIM,
        "omics_input_layout": {k: list(v) for k, v in PROFILE_LAYOUT.items()}, "projection_bias": True,
        "llm_config": LLM}))
    return folder, state


def _prompts():
    rng = np.random.default_rng(1)
    seqs = [list(rng.integers(20, 400, n)) for n in (37, 5, 120, 64)]
    seqs[0][3] = seqs[2][50] = seqs[2][90] = IMAGE
    vectors = rng.standard_normal((3, PROFILE_DIM)).astype(np.float32)
    return [[int(t) for t in s] for s in seqs], vectors


def _logits(model, seqs, vectors):
    out, k = [], 0
    for s in seqs:  # one prompt at a time, twice over: the slots must follow a new forward from any layer
        m = s.count(IMAGE)
        out.append(answer_scores(model, [s], vectors[k:k + m] if m else None, CODES).cpu())
        k += m
    return torch.cat(out)


def test_loader_matches_the_checkpoint(checkpoint):
    """Each tensor loaded straight to its place: the readout's logits are those of the model ``from_config`` +
    ``load_state_dict`` builds, with the full output layer."""
    from transformers import AutoConfig, AutoModelForCausalLM

    folder, state = checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3_5_text").from_dict(LLM))
    ref.load_state_dict({k[len("language_model."):]: v for k, v in state.items() if k.startswith("language_model.")})
    ref = ref.to(device=device, dtype=torch.bfloat16).eval()
    model = load_model(folder, device=device, packed=False, readout_ids=CODES, placement=Placement())
    assert model.readout.weight.shape == (len(CODES), LLM["hidden_size"])
    seqs, _ = _prompts()
    with torch.inference_mode():
        for s in seqs[1:2] + seqs[3:]:
            h = ref.model(input_ids=torch.tensor([s], device=device), use_cache=False).last_hidden_state[0, -1:]
            want = h.float() @ ref.lm_head.weight[CODES].float().T
            assert torch.equal(answer_scores(model, [s], None, CODES), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_placement_does_not_change_logits(checkpoint):
    folder, _ = checkpoint
    seqs, vectors = _prompts()
    want = None
    for placement in [Placement(), Placement(embed_on_host=True), Placement(True, (0, 2, 4)),
                      Placement(True, (1, 2, 3, 4)), Placement(True, tuple(range(6)))]:
        model = load_model(folder, readout_ids=CODES, placement=placement)
        got = [_logits(model, seqs, vectors), _logits(model, seqs[::-1], vectors[::-1].copy())]
        if model.packed:  # several prompts in one packed forward
            got.append(answer_scores(model, seqs, vectors, CODES).cpu())
        got = torch.cat(got)
        if want is None:
            want = got
        assert torch.equal(got, want), placement
        del model


def test_plan_moves_embeddings_before_layers():
    layers, other, embed, reserve = [GiB] * 8, GiB // 4, 2 * GiB, GiB // 2
    total = other + sum(layers) + reserve
    assert plan(layers, other, embed, total + embed, reserve) == Placement()
    assert plan(layers, other, embed, total, reserve) == Placement(embed_on_host=True)
    p = plan(layers, other, embed, total - 2 * GiB, reserve)  # two layers' worth short: stream 4 (2 slots back)
    assert p.embed_on_host and len(p.streamed) == 4 and len(set(p.streamed)) == 4
    with pytest.raises(MemoryError):
        plan(layers, other, embed, other + reserve + GiB, reserve)
