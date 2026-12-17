"""3D (t, h, w) multimodal RoPE through molmo3.

The rotary kernel and the position-id construction are covered in `tests/nn/test_multimodal_rope.py`
and `tests/preprocessing/test_dynamic_crop_mode.py`. This file covers molmo3's wiring, which differs
in two places worth testing separately: molmo3 truncates by iterating every key (so the `(n_axes, seq_len)` ids need
special handling there, not a whitelist), and its `generate` decode advance had to change from
`position_ids[:, -1:]` to a max over the sequence axis.
"""
import numpy as np
import pytest
import torch
from dataclasses import replace

from olmo.nn.llm import MROPE_AXES, RotaryEmbedding
from tests.models.test_dynamic_resolution_molmo3 import (
    EXAMPLES,
    POOLING,
    needs_flash,
    small_model_config,
)

# head_dim is 16, so there are 8 frequencies to divide between three axes
SMALL_SECTION = (4, 2, 2)

POINT_EXAMPLE = dict(question="point to the cat", label="cat", points=[[15, 30]],
                     point_scale=100, style="pointing")


def mrope_config(enabled=True, spatial_reset=False, **llm_kwargs):
    config = small_model_config("dynamic")
    llm = replace(
        config.llm, use_multimodal_rope=enabled,
        mrope_section=SMALL_SECTION if enabled else None,
        mrope_spatial_reset=spatial_reset, **llm_kwargs)
    # multimodal RoPE advances past an image by its grid extent, which column tokens break
    image = replace(config.mm_preprocessor.image, use_col_tokens=not enabled)
    return replace(config, llm=llm,
                   mm_preprocessor=replace(config.mm_preprocessor, image=image))


def preprocess(config, example=None, shape=(300, 200), seed=0, max_seq_len=256, **build_kwargs):
    build_kwargs.setdefault("for_inference", False)
    build_kwargs.setdefault("is_training", True)
    preprocessor = config.build_preprocessor(max_seq_len=max_seq_len, **build_kwargs)
    rng = np.random.RandomState(seed)
    example = dict(example or POINT_EXAMPLE)
    example["image"] = rng.randint(64, 192, (*shape, 3)).astype(np.uint8)
    return preprocessor, preprocessor(example, rng=np.random.RandomState(1))


def collate(config, outs):
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    collator = config.build_collator(
        preprocessor.get_output_shapes(), pad_mode="to_max", include_metadata=False)
    batch = collator([dict(o) for o in outs])
    batch.pop("n_truncated", None)  # a metric the trainer pops before the forward
    return batch


def cuda_batch(config, outs):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in collate(config, outs).items()}


def build_model(config, seed=0):
    torch.manual_seed(seed)
    model = config.build_model(device=None)
    model.reset_parameters()
    return model.cuda().eval()


# ---------------------------------------------------------------------------
# The flag reaches molmo3's preprocessor
# ---------------------------------------------------------------------------

def test_position_ids_are_three_axis_when_enabled():
    _, out = preprocess(mrope_config())
    assert out["position_ids"].shape[0] == MROPE_AXES
    assert out["position_ids"].shape[1] == len(out["input_tokens"])


def test_position_ids_stay_one_dimensional_when_disabled():
    _, out = preprocess(mrope_config(enabled=False))
    assert out["position_ids"].ndim == 1


def test_multimodal_rope_requires_dynamic_crops():
    """The ids are laid out from each image's patch grid, which only `dynamic` produces."""
    config = mrope_config()
    fixed = replace(config.mm_preprocessor.image, crop_mode="overlap-and-resize-c2")
    config = replace(config, mm_preprocessor=replace(config.mm_preprocessor, image=fixed))
    with pytest.raises(AssertionError, match="crop_mode='dynamic'"):
        config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=256)


def test_multimodal_rope_rejects_column_tokens():
    config = mrope_config()
    image = replace(config.mm_preprocessor.image, use_col_tokens=True)
    config = replace(config, mm_preprocessor=replace(config.mm_preprocessor, image=image))
    with pytest.raises(AssertionError, match="use_col_tokens=False"):
        config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=256)


def test_multimodal_rope_rejects_non_square_pooling():
    config = mrope_config()
    image = replace(config.mm_preprocessor.image, pooling_h=POOLING, pooling_w=POOLING + 1)
    config = replace(config, mm_preprocessor=replace(config.mm_preprocessor, image=image))
    with pytest.raises(AssertionError, match="square pooling"):
        config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=256)


def test_truncation_cuts_the_sequence_axis_not_the_axis_axis():
    """molmo3 truncates with `for k, v in ex.items(): v[:n]`, which on `(n_axes, seq_len)` ids would
    keep the first `n` *axes* and leave the sequence at full length."""
    config = mrope_config()
    # A long answer, so the cut lands inside it and some loss tokens survive
    long_answer = dict(question="What is this?", answer="a cat " * 100, style="vqa2")
    _, untruncated = preprocess(config, long_answer, max_seq_len=4096)
    _, out = preprocess(config, long_answer, max_seq_len=128)
    assert len(out["input_tokens"]) < len(untruncated["input_tokens"]), \
        "this test is only meaningful if truncation actually happened"
    assert out["position_ids"].shape[0] == MROPE_AXES
    assert out["position_ids"].shape[1] == len(out["input_tokens"]) <= 128


def tiled_mrope_config():
    """overlap-and-resize-c2 with tiled M-RoPE: `mrope_section` set, `use_multimodal_rope` off."""
    config = small_model_config("overlap-and-resize-c2")
    image = replace(config.mm_preprocessor.image, use_col_tokens=False,
                    use_single_crop_col_tokens=False)
    return replace(config, llm=replace(config.llm, mrope_section=SMALL_SECTION),
                   mm_preprocessor=replace(config.mm_preprocessor, image=image))


def test_tiled_mrope_truncation_cuts_the_sequence_axis():
    """Tiled M-RoPE ids are `(seq_len, n_axes)`, so the sequence axis is first."""
    config = tiled_mrope_config()
    long_answer = dict(question="What is this?", answer="a cat " * 100, style="vqa2")
    _, untruncated = preprocess(config, long_answer, max_seq_len=4096)
    _, out = preprocess(config, long_answer, max_seq_len=128)
    assert untruncated["position_ids"].shape == (len(untruncated["input_tokens"]), MROPE_AXES)
    assert len(out["input_tokens"]) < len(untruncated["input_tokens"]), \
        "this test is only meaningful if truncation actually happened"
    assert out["position_ids"].shape == (len(out["input_tokens"]), MROPE_AXES)
    np.testing.assert_array_equal(
        out["position_ids"], untruncated["position_ids"][:len(out["input_tokens"])])


def test_collated_batch_keeps_the_axis_and_pads_the_sequence():
    config = mrope_config()
    outs = [preprocess(config, ex, shape=shape, seed=i)[1]
            for i, (ex, shape) in enumerate(zip(EXAMPLES, [(300, 200), (120, 400)]))]
    batch = collate(config, outs)
    assert batch["position_ids"].shape[:2] == (2, MROPE_AXES)
    for row, out in zip(batch["position_ids"], outs):
        n = out["position_ids"].shape[1]
        assert (row[:, :n].numpy() == out["position_ids"]).all()
        assert (row[:, n:] == -1).all(), "padding must be -1, which the rotary clamps"


# ---------------------------------------------------------------------------
# Token offsets vs position offsets
# ---------------------------------------------------------------------------

def test_an_image_advances_positions_by_its_extent_not_its_token_count():
    preprocessor, out = preprocess(mrope_config())
    tokens = out["input_tokens"]
    is_visual = tokens == preprocessor.tokenizer.image_patch_token_id
    grid_h, grid_w = out["vit_patch_grids"][0] // POOLING
    n_visual = int(is_visual.sum())

    assert n_visual == grid_h * grid_w, "one token per pooled patch"
    positions = out["position_ids"]
    spanned = int(positions[:, is_visual].max()) - int(positions[:, is_visual].min()) + 1
    assert spanned == max(grid_h, grid_w) < n_visual, \
        f"image spans {spanned} positions for {n_visual} tokens (grid {grid_h}x{grid_w})"
    assert positions.max() < len(tokens) - 1, "positions must lag token offsets after an image"


def test_visual_tokens_have_a_constant_temporal_axis_and_a_grid_of_h_w():
    preprocessor, out = preprocess(mrope_config())
    is_visual = out["input_tokens"] == preprocessor.tokenizer.image_patch_token_id
    t, h, w = out["position_ids"][:, is_visual]
    grid_h, grid_w = out["vit_patch_grids"][0] // POOLING

    assert len(set(t.tolist())) == 1, "a single image is one frame"
    assert (np.diff(h.reshape(grid_h, grid_w), axis=1) == 0).all()
    assert (np.diff(w.reshape(grid_h, grid_w), axis=1) == 1).all()
    assert (np.diff(h.reshape(grid_h, grid_w)[:, 0]) == 1).all()


def test_text_tokens_carry_the_same_position_on_all_three_axes():
    preprocessor, out = preprocess(mrope_config())
    is_visual = out["input_tokens"] == preprocessor.tokenizer.image_patch_token_id
    text = out["position_ids"][:, ~is_visual]
    assert (text[0] == text[1]).all() and (text[1] == text[2]).all()


def test_positions_never_decrease_across_the_sequence_maximum():
    """`generate` resumes from `position_ids.max()`, which is the last real token's position only if
    the running maximum is monotone."""
    _, out = preprocess(mrope_config())
    running_max = np.maximum.accumulate(out["position_ids"], axis=1)
    assert (running_max[:, -1] == out["position_ids"].max()).all()


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

@needs_flash
def test_forward_and_backward():
    config = mrope_config()
    outs = [preprocess(config, ex, shape=shape, seed=i)[1]
            for i, (ex, shape) in enumerate(zip(EXAMPLES, [(300, 200), (120, 400)]))]
    batch = cuda_batch(config, outs)

    torch.manual_seed(0)
    model = config.build_model(device=None)
    model.reset_parameters()
    model = model.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**batch)
    out.logits.float().pow(2).mean().backward()

    named = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    assert named, "no parameter received a gradient"
    assert all(torch.isfinite(p.grad).all() for _, p in named)
    assert any(n.startswith("vit.") for n, _ in named), "gradients must reach the ViT"
    assert any(n.startswith("transformer.") for n, _ in named), "...and the LLM"
    assert any(n.startswith("connector.") for n, _ in named), "...and the connector between them"


@needs_flash
def test_forward_refuses_to_invent_position_ids():
    """`forward` builds 1-D ids from the attention mask when none are passed, which under multimodal
    RoPE would be a silent downgrade."""
    config = mrope_config()
    _, out = preprocess(config)
    batch = cuda_batch(config, [out])
    batch.pop("position_ids")
    model = build_model(config)
    with pytest.raises(AssertionError, match="requires position_ids"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**batch)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def inference_batch(config):
    preprocessor = config.build_preprocessor(
        for_inference=True, is_training=False, max_seq_len=256)
    rng = np.random.RandomState(0)
    example = dict(POINT_EXAMPLE, image=rng.randint(64, 192, (300, 200, 3)).astype(np.uint8))
    out = preprocessor(example, rng=np.random.RandomState(1))
    collator = config.build_collator(
        preprocessor.get_output_shapes(), pad_mode="to_max", include_metadata=False)
    batch = collator([dict(out)])
    batch.pop("n_truncated", None)
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}


def spy_rotary(config, batch, seed=0, **generate_kwargs):
    """Run the model, capturing `position_ids` from every `RotaryEmbedding` call.

    The ids the rotary actually receives are the honest probe here: with `reset_parameters` the
    logits are dominated by the 152k-row embedding, so a logit diff says nothing about whether RoPE
    is wired at all.
    """
    seen = []
    original = RotaryEmbedding.forward

    def spy(self, q, k, position_ids=None, **kwargs):
        out = original(self, q, k, position_ids=position_ids, **kwargs)
        seen.append(None if position_ids is None else position_ids.detach().clone())
        return out

    model = build_model(config, seed)
    RotaryEmbedding.forward = spy
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            result = (model.generate(batch, **generate_kwargs) if generate_kwargs
                      else model(**batch))
    finally:
        RotaryEmbedding.forward = original
    # one call per layer per forward; every layer sees the same ids
    return result, seen[::config.llm.n_layers]


@needs_flash
@pytest.mark.parametrize("enabled", [False, True])
def test_generate_runs(enabled):
    config = mrope_config(enabled=enabled)
    batch = inference_batch(config)
    assert (batch["position_ids"].ndim == 3) == enabled
    out, _ = spy_rotary(config, batch, max_steps=4)
    assert out.token_ids.shape[-1] == 4


@needs_flash
def test_prefill_consumes_the_batch_ids_rather_than_rebuilding_them():
    """molmo3's `generate` derived positions from `cumsum(attention_mask) - 1`, ignoring
    `batch["position_ids"]`, so inference would have used 1-D positions on a 3-D-trained model."""
    config = mrope_config()
    batch = inference_batch(config)
    _, calls = spy_rotary(config, batch, max_steps=4)
    prefill = calls[0]
    assert prefill.ndim == 3 and prefill.shape[1] == MROPE_AXES
    assert torch.equal(prefill, batch["position_ids"])


@needs_flash
def test_decode_advances_every_axis_by_one_and_stays_contiguous():
    """`position_ids[:, -1:]` would slice the *axis* dimension, keeping only the `w` row."""
    config = mrope_config()
    batch = inference_batch(config)
    _, calls = spy_rotary(config, batch, max_steps=4)
    prefill, decodes = calls[0], calls[1:]
    assert len(decodes) == 3, "one forward per generated token after the prefill"

    last_real = int(prefill.max())
    for step, ids in enumerate(decodes, start=1):
        assert ids.shape == (prefill.shape[0], MROPE_AXES, 1), \
            f"step {step}: {tuple(ids.shape)} -- `[:, -1:]` would give (batch, 1, seq)"
        axes = ids[0, :, 0].tolist()
        assert len(set(axes)) == 1, f"step {step}: generated text must advance all axes together"
        assert axes[0] == last_real + step, \
            f"step {step}: expected position {last_real + step}, got {axes[0]}"


@needs_flash
def test_decode_ignores_the_padding_in_the_prefill_ids():
    """The 1-D `cumsum` plateaus over right padding, so its last element is the last real position;
    the multimodal ids pad with -1, so taking the last element would restart at position 0."""
    config = mrope_config()
    batch = inference_batch(config)
    position_ids = batch["position_ids"]
    assert (position_ids[..., -1] == -1).all(), \
        "this test is only meaningful if the batch really is padded"

    _, calls = spy_rotary(config, batch, max_steps=2)
    first_decode = int(calls[1][0, 0, 0])
    assert first_decode == int(position_ids.max()) + 1
    assert first_decode > 1, "generation restarted from the padding instead of the last real token"


@needs_flash
def test_generate_refuses_a_batch_without_position_ids():
    config = mrope_config()
    batch = inference_batch(config)
    batch.pop("position_ids")
    model = build_model(config)
    with pytest.raises(AssertionError, match="needs position_ids in the batch"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.generate(batch, max_steps=2)
