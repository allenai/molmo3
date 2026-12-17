"""Tests for the packed ViTs used by `crop_mode="dynamic"`.

The GPU tests need flash-attn, since packed ViTs have no non-flash path by design. Note flash-attn 4
is *not* exercised on an H100 (`has_flash_attn_4()` gates on compute capability `> (9, 0)`), so the
FA4 head-dim padding in `ViTMultiHeadDotProductAttention.__init__` stays uncovered here.
"""
import os
from dataclasses import replace

import pytest
import torch

from olmo.model_configs import SIGLIP2_VISION_BACKBONE
from olmo.nn.flash_attention_api import has_flash_attn_2, has_flash_attn_3, has_flash_attn_4
from olmo.nn.image_vit import VitConfig

SIGLIP2_CHECKPOINT = os.path.join(
    os.environ.get("MOLMO_DATA_DIR", ""), "pretrained_image_encoders", "siglip2-so400m-14-384.pt")

PATCH = 14
SIDE = 6  # native grid side, so image_num_pos is SIDE*SIDE (+1 where there is a class token)
FAMILIES = ["siglip", "openai", "dino"]

needs_flash = pytest.mark.skipif(
    not (has_flash_attn_2() or has_flash_attn_3() or has_flash_attn_4()) or
    not torch.cuda.is_available(),
    reason="packed ViTs are flash-attn only, which needs a GPU")


def small_config(kind, side=SIDE, layers=3):
    packed = "packed" in kind
    prefix = 0 if "siglip" in kind else 1
    return VitConfig(
        image_model_type=kind,
        image_default_input_size=(side * PATCH, side * PATCH),
        image_patch_size=PATCH, image_emb_dim=32, image_num_heads=4,
        image_num_key_value_heads=4, image_head_dim=8, image_num_layers=layers,
        image_mlp_dim=64, image_num_pos=side * side + prefix, image_norm_eps=1e-6,
        attention_type="flash" if packed else "sdpa", float32_attention=False,
    )


def build(kind, seed=0, **kw):
    torch.manual_seed(seed)
    vit = small_config(kind, **kw).build(None)
    vit.reset_parameters()
    return vit


def patches(n, generator):
    return torch.randn(n, PATCH * PATCH * 3, generator=generator)


def padded_batch(shapes, generator):
    """A right-padded `images` batch plus its grids, one image per row."""
    max_patches = max(h * w for h, w in shapes)
    x = torch.zeros(len(shapes), max_patches, PATCH * PATCH * 3)
    for row, (h, w) in enumerate(shapes):
        x[row, :h * w] = patches(h * w, generator)
    return x, torch.tensor([[list(s)] for s in shapes])


def run_packed(vit, x, grids, layers=(0, 1, 2)):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return vit(x.cuda(), grids.cuda(), list(layers))


# ---------------------------------------------------------------------------
# Construction and config validation (CPU)
# ---------------------------------------------------------------------------

@needs_flash
@pytest.mark.parametrize("family", FAMILIES)
def test_packed_parameters_match_the_non_packed_family(family):
    """Constraint (i): identical parameter names, so the same checkpoints load."""
    plain = dict(build(family).named_parameters())
    packed = dict(build(f"{family}_packed").named_parameters())
    assert set(plain) == set(packed)
    for name in plain:
        assert plain[name].shape == packed[name].shape, name


@needs_flash
@pytest.mark.parametrize("family", FAMILIES)
def test_packed_state_dict_loads_into_the_non_packed_class(family):
    plain, packed = build(family), build(f"{family}_packed", seed=1)
    errors = packed.load_state_dict(plain.state_dict(), strict=True)
    assert errors.missing_keys == [] and errors.unexpected_keys == []


def test_packed_requires_flash_attention():
    with pytest.raises(AssertionError, match="attention_type=flash"):
        replace(small_config("siglip_packed"), attention_type="sdpa")


def test_packed_requires_a_square_position_table():
    with pytest.raises(AssertionError, match="square position table"):
        replace(small_config("siglip_packed"), image_num_pos=15)


def test_non_packed_config_is_not_constrained():
    # The validation must only apply to packed backbones; sdpa and odd tables stay legal
    replace(small_config("siglip"), attention_type="sdpa", image_num_pos=15)


@pytest.mark.parametrize("kind,expected", [
    ("siglip", 0), pytest.param("siglip_packed", 0, marks=needs_flash), ("openai", 1),
    pytest.param("openai_packed", 1, marks=needs_flash), ("dino", 1),
    pytest.param("dino_packed", 1, marks=needs_flash)])
def test_num_prefix_tokens(kind, expected):
    assert small_config(kind).num_prefix_tokens == expected
    assert build(kind).num_prefix_tokens == expected


@needs_flash
def test_vit_layers_is_required():
    """Un-padding is per-layer, so the packed forward cannot default to "all of them"."""
    vit = build("siglip_packed")
    x, grids = padded_batch([(SIDE, SIDE)], torch.Generator().manual_seed(0))
    with pytest.raises(AssertionError, match="vit_layers must be given"):
        vit(x, grids, [])


@pytest.mark.skipif(not os.path.exists(SIGLIP2_CHECKPOINT), reason="SigLIP2 checkpoint not downloaded")
def test_loads_the_real_siglip2_checkpoint():
    """The payoff of keeping separate wq/wk/wv: no repacked checkpoint is needed.

    `molmo-point-4b` initializes its ViT from this exact file, so its weights stay usable.
    """
    state_dict = torch.load(SIGLIP2_CHECKPOINT, map_location="cpu", weights_only=True)
    for kind, attention in [("siglip", "sdpa"), ("siglip_packed", "flash")]:
        config = replace(SIGLIP2_VISION_BACKBONE, image_model_type=kind, attention_type=attention)
        errors = config.build(None).load_state_dict(state_dict, strict=False)
        assert errors.missing_keys == [], (kind, errors.missing_keys[:5])
        unexpected = [k for k in errors.unexpected_keys
                      if not k.startswith("transformer.resblocks.")]
        assert unexpected == [], (kind, unexpected[:5])


# ---------------------------------------------------------------------------
# Numerical behaviour (GPU + flash)
# ---------------------------------------------------------------------------

@needs_flash
@pytest.mark.parametrize("family", FAMILIES)
def test_packed_matches_non_packed_at_the_native_grid(family):
    """The one grid where both paths agree, since interpolation is the identity for each.

    Away from it they legitimately differ: the packed path is bilinear/corner-aligned while
    `add_pos_emb` is bicubic with antialiasing.
    """
    plain = build(family)
    packed = build(f"{family}_packed", seed=1)
    packed.load_state_dict(plain.state_dict())
    plain, packed = plain.cuda().eval(), packed.cuda().eval()

    x, grids = padded_batch([(SIDE, SIDE)] * 3, torch.Generator().manual_seed(1))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = plain(x.cuda())
    got = run_packed(packed, x, grids)

    for i, layer in enumerate((0, 1, 2)):
        # The non-packed output still carries its prefix token; the packed one never does
        expected = reference[layer][:, plain.num_prefix_tokens:]
        assert got[i].shape == expected.shape
        assert (got[i].float() - expected.float()).abs().max() < 2e-2


@needs_flash
@pytest.mark.parametrize("family", FAMILIES)
def test_an_images_features_do_not_depend_on_its_batch(family):
    """Heterogeneous grids, where there is no non-packed reference to compare against.

    Instead each image is re-run on its own: batching and packing must be irrelevant.
    """
    vit = build(f"{family}_packed").cuda().eval()
    shapes = [(4, 5), (7, 2), (3, 8)]  # none equal the native grid, so interpolation is live
    x, grids = padded_batch(shapes, torch.Generator().manual_seed(1))
    batched = run_packed(vit, x, grids)

    for row, (h, w) in enumerate(shapes):
        alone = run_packed(vit, x[row:row + 1, :h * w], torch.tensor([[[h, w]]]))
        for layer in range(3):
            assert (batched[layer][row, :h * w].float()
                    - alone[layer][0].float()).abs().max() < 2e-2, (row, layer)


@needs_flash
@pytest.mark.parametrize("family", FAMILIES)
def test_attention_does_not_leak_between_images(family):
    """Perturbing one image must leave the others bit-identical."""
    vit = build(f"{family}_packed").cuda().eval()
    shapes = [(4, 5), (7, 2), (3, 8)]
    x, grids = padded_batch(shapes, torch.Generator().manual_seed(1))
    before = run_packed(vit, x, grids)

    perturbed = x.clone()
    perturbed[1] = torch.randn_like(perturbed[1])
    after = run_packed(vit, perturbed, grids)

    assert (before[2][1] - after[2][1]).abs().max() > 0, "the perturbation had no effect"
    for row, (h, w) in enumerate(shapes):
        if row == 1:
            continue
        for layer in range(3):
            leaked = (before[layer][row, :h * w] - after[layer][row, :h * w]).abs().max()
            assert leaked == 0, f"{family}: image {row} changed by {leaked} at layer {layer}"


@needs_flash
def test_packing_images_into_one_row_changes_nothing():
    """The case the per-image `cu_seqlens` exists for: `dynamic_pack` puts several images in a row.

    With the reference's per-row segments these two images would form one fused attention segment
    and both would come out different.
    """
    vit = build("siglip_packed").cuda().eval()
    first, second = (4, 5), (7, 2)
    generator = torch.Generator().manual_seed(3)
    a, b = patches(first[0] * first[1], generator), patches(second[0] * second[1], generator)

    one_row = torch.zeros(1, len(a) + len(b), PATCH * PATCH * 3)
    one_row[0, :len(a)], one_row[0, len(a):] = a, b
    together = run_packed(
        vit, one_row, torch.tensor([[list(first), list(second)]]), layers=(2,))[0]

    separate_rows = torch.zeros(2, max(len(a), len(b)), PATCH * PATCH * 3)
    separate_rows[0, :len(a)], separate_rows[1, :len(b)] = a, b
    apart = run_packed(
        vit, separate_rows, torch.tensor([[list(first)], [list(second)]]), layers=(2,))[0]

    assert (together[0, :len(a)] - apart[0, :len(a)]).abs().max() == 0
    assert (together[0, len(a):] - apart[1, :len(b)]).abs().max() == 0


@needs_flash
def test_padding_rows_produce_padding_features():
    vit = build("siglip_packed").cuda().eval()
    x, _ = padded_batch([(4, 5), (3, 3)], torch.Generator().manual_seed(0))
    grids = torch.tensor([[[4, 5]], [[-1, -1]]])  # second row is entirely padding
    out = run_packed(vit, x, grids, layers=(2,))[0]
    assert (out[1] == 0).all(), "an all-padding row should come back as pad_value"
    assert not (out[0, :20] == 0).all(), "the real row should have real features"
