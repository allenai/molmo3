"""The multimodal (t, h, w) RoPE kernel in `RotaryEmbedding`.

`mrope_section` validation lives in `tests/preprocessing/test_dynamic_crop_mode.py`, next to the
preprocessing side that produces the position ids. This file covers the rotary itself and the
config-time refusals of rope variants it cannot honour.
"""
from dataclasses import replace

import pytest
import torch

from olmo.nn.llm import (
    MROPE_AXES,
    QWEN3_VL_MROPE_SECTION,
    LlmConfig,
    RopeType,
    RotaryEmbedding,
)
from olmo.torch_util import BufferCache


HEAD_DIM = 128
ROTARY_DIM = HEAD_DIM // 2


def rotary(head_dim=HEAD_DIM, use_multimodal_rope=True, **kwargs):
    config = LlmConfig(
        d_model=head_dim * 4, n_heads=4, head_dim=head_dim, n_layers=2,
        max_sequence_length=64, rope=True, rope_full_precision=True,
        use_multimodal_rope=use_multimodal_rope, **kwargs)
    return RotaryEmbedding(config, BufferCache())


# ---------------------------------------------------------------------------
# The headline check: degenerate 3-axis ids must be bit-identical to 1-D rope
# ---------------------------------------------------------------------------

def test_degenerate_axes_reproduce_one_dimensional_rope_exactly():
    """With `t == h == w`, multi-axis RoPE is mathematically plain RoPE: every axis carries the same
    position, so whichever axis owns a frequency contributes the same angle.

    Any difference here is a bug in the interleaving, the frequency table, or `attention_factor` --
    and it needs no reference implementation to detect, which is why this is the strongest check
    available. It also pins that turning multimodal RoPE on does not silently rescale positions.
    """
    seq_len, n_heads = 12, 4
    torch.manual_seed(0)
    q = torch.randn(2, n_heads, seq_len, HEAD_DIM, dtype=torch.float64)
    k = torch.randn(2, n_heads, seq_len, HEAD_DIM, dtype=torch.float64)

    flat = torch.arange(seq_len)[None].expand(2, -1)
    baseline = rotary(use_multimodal_rope=False)(q.clone(), k.clone(), position_ids=flat)

    stacked = flat[:, None, :].expand(2, MROPE_AXES, seq_len).contiguous()
    multimodal = rotary()(q.clone(), k.clone(), position_ids=stacked)

    for name, got, want in zip(("q", "k"), multimodal, baseline):
        assert torch.equal(got, want), \
            f"{name}: max|diff| {(got - want).abs().max().item():.3e} (expected exactly 0)"


def test_distinct_axes_actually_change_the_result():
    """The other half of the check above: if the axes are *not* degenerate the output must move,
    otherwise the degenerate agreement would just mean the extra axes are being ignored."""
    seq_len = 12
    torch.manual_seed(0)
    q = torch.randn(1, 4, seq_len, HEAD_DIM, dtype=torch.float64)
    k = torch.randn(1, 4, seq_len, HEAD_DIM, dtype=torch.float64)
    module = rotary()

    flat = torch.arange(seq_len)[None, None, :].expand(1, MROPE_AXES, seq_len).contiguous()
    varied = flat.clone()
    varied[:, 1] = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])  # h, as an image row index
    varied[:, 2] = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])  # w, as a column index

    (q_flat, _), (q_varied, _) = module(q.clone(), k.clone(), position_ids=flat), \
        module(q.clone(), k.clone(), position_ids=varied)
    assert not torch.allclose(q_flat, q_varied)


# ---------------------------------------------------------------------------
# apply_interleaved_mrope
# ---------------------------------------------------------------------------

def owned_indices(section, rotary_dim=ROTARY_DIM):
    """Which frequency index each axis ends up owning, read off the module's own output."""
    module = rotary(mrope_section=section)
    # one distinct constant per axis, so the output value names its owner
    freqs = torch.zeros(1, MROPE_AXES, 1, rotary_dim)
    for axis in range(MROPE_AXES):
        freqs[:, axis] = axis
    out = module.apply_interleaved_mrope(freqs, section)[0, 0]
    return [torch.nonzero(out == axis).flatten().tolist() for axis in range(MROPE_AXES)]


@pytest.mark.parametrize("section", [QWEN3_VL_MROPE_SECTION, (22, 21, 21), (32, 16, 16)])
def test_every_frequency_has_exactly_one_owner(section):
    owners = owned_indices(section)
    assert sorted(sum(owners, [])) == list(range(ROTARY_DIM)), \
        "each frequency must be claimed by exactly one axis"


def test_axes_are_strided_not_chunked():
    """h and w take every third frequency rather than a contiguous block -- this is what makes each
    axis span the whole high-to-low spectrum, and what makes Qwen2-VL's sections wrong here."""
    _, h, w = owned_indices(QWEN3_VL_MROPE_SECTION)
    assert h[:4] == [1, 4, 7, 10] and w[:4] == [2, 5, 8, 11]
    assert all(b - a == MROPE_AXES for a, b in zip(h, h[1:]))
    assert all(b - a == MROPE_AXES for a, b in zip(w, w[1:]))


def test_realized_split_matches_the_configured_section():
    """`mrope_section[0]` is never read: t keeps whatever h and w do not claim. Validation is what
    makes the leftover equal the configured value, so check the two agree."""
    for section in [QWEN3_VL_MROPE_SECTION, (22, 21, 21), (32, 16, 16)]:
        assert [len(owned) for owned in owned_indices(section)] == list(section)


def test_freqs_is_not_mutated():
    """`freqs[:, 0]` is a view; without the `.clone()` the slice assignments write back into the
    caller's tensor, which under autograd means mutating an input in place."""
    module = rotary()
    freqs = torch.randn(2, MROPE_AXES, 5, ROTARY_DIM)
    before = freqs.clone()
    module.apply_interleaved_mrope(freqs, QWEN3_VL_MROPE_SECTION)
    assert torch.equal(freqs, before)


def test_gradients_route_only_to_the_owning_axis():
    """A frequency belongs to one axis, so the gradient of the output at that index must reach only
    that axis' position -- the sharpest statement of what the interleaving means."""
    module = rotary()
    freqs = torch.zeros(1, MROPE_AXES, 1, ROTARY_DIM, requires_grad=True)
    out = module.apply_interleaved_mrope(freqs, QWEN3_VL_MROPE_SECTION)
    out[0, 0, 4].backward()  # index 4 is owned by h (1, 4, 7, ...)
    grad = freqs.grad[0, :, 0, :]
    assert grad[1, 4] == 1
    assert grad.sum() == 1, "gradient leaked to a frequency the axis does not own"


def test_axis_count_mismatch_is_caught():
    module = rotary()
    with pytest.raises(AssertionError, match="position axes"):
        module.apply_interleaved_mrope(torch.zeros(1, 2, 5, ROTARY_DIM), QWEN3_VL_MROPE_SECTION)


# ---------------------------------------------------------------------------
# multimodal_pos_sin_cos
# ---------------------------------------------------------------------------

def test_padded_positions_stay_finite():
    """The collator pads position ids with -1. Those rows belong to masked tokens, but NaN/inf in
    them would still poison the whole batch through the attention softmax."""
    module = rotary()
    position_ids = torch.arange(6)[None, None, :].expand(1, MROPE_AXES, 6).contiguous()
    position_ids[..., 4:] = -1
    q = torch.randn(1, 4, 6, HEAD_DIM)
    sin, cos = module.multimodal_pos_sin_cos(position_ids, q, key_len=6)
    assert torch.isfinite(sin).all() and torch.isfinite(cos).all()
    # -1 clamps to 0, i.e. the same angles as position 0
    assert torch.equal(sin[0, 0, 4], sin[0, 0, 0]) and torch.equal(sin[0, 0, 5], sin[0, 0, 0])


def test_two_dimensional_position_ids_are_rejected_with_a_useful_message():
    """The failure mode this guards is a config where multimodal RoPE is on but nothing threads it
    into the preprocessor, so it silently does nothing."""
    module = rotary()
    q = torch.randn(1, 4, 6, HEAD_DIM)
    with pytest.raises(AssertionError, match="not actually wired up"):
        module.multimodal_pos_sin_cos(torch.arange(6)[None], q, key_len=6)


def test_missing_position_ids_are_rejected():
    module = rotary()
    with pytest.raises(AssertionError, match="must not fall back"):
        module.multimodal_pos_sin_cos(None, torch.randn(1, 4, 6, HEAD_DIM), key_len=6)


def test_single_token_decode_step_shape():
    """During decode `q` and `k` are one token wide. `attention` applies rotary before the KV cache
    concat, so `key_len == query_len == 1` and no cache-length bookkeeping is needed here."""
    module = rotary()
    q = torch.randn(3, 4, 1, HEAD_DIM)
    sin, cos = module.multimodal_pos_sin_cos(
        torch.full((3, MROPE_AXES, 1), 17), q, key_len=1)
    assert sin.shape == (3, 1, 1, HEAD_DIM) and cos.shape == (3, 1, 1, HEAD_DIM)


def test_inv_freq_is_cached_and_follows_the_device():
    module = rotary()
    first, factor = module.get_inv_freq(torch.device("cpu"))
    second, factor2 = module.get_inv_freq(torch.device("cpu"))
    assert first is second and factor == factor2 == 1.0
    assert first.shape == (ROTARY_DIM,)


# ---------------------------------------------------------------------------
# Config-time refusals: rope variants multimodal RoPE cannot honour
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rope_type", [r for r in RopeType if r != RopeType.default])
def test_scaled_rope_types_are_refused(rope_type):
    """`get_inv_freq` pins `RopeType.default`, so a scaled rope would have its scaling and
    `attention_factor` silently discarded. This repo ships YaRN configs, so it is a live risk."""
    with pytest.raises(AssertionError, match="only supports rope_type=default"):
        LlmConfig(d_model=512, n_heads=4, head_dim=HEAD_DIM,
                  use_multimodal_rope=True, rope_type=rope_type)


def test_scaled_rope_types_are_still_fine_without_multimodal_rope():
    for rope_type in RopeType:
        LlmConfig(d_model=512, n_heads=4, head_dim=HEAD_DIM, rope_type=rope_type)


def test_shipped_scaled_rope_presets_are_caught():
    """The refusal has to fire on the real presets, not just a hand-built config: this repo ships
    YaRN and llama3 LLM configs, and pairing one with multimodal RoPE is the plausible mistake."""
    from olmo import model_configs

    scaled = [
        (name, obj) for name in dir(model_configs)
        if isinstance(obj := getattr(model_configs, name), LlmConfig)
        and obj.rope_type != RopeType.default
    ]
    assert scaled, "expected at least one shipped preset with a scaled rope type"
    for name, llm in scaled:
        with pytest.raises(AssertionError, match="only supports rope_type=default"):
            replace(llm, use_multimodal_rope=True)
