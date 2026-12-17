"""Tests for `crop_mode="dynamic"` and the 3D (t, h, w) multimodal RoPE built on top of it."""
import numpy as np
import pytest

from olmo.nn.llm import MROPE_AXES, QWEN3_VL_MROPE_SECTION, LlmConfig
from olmo.preprocessing.image_preprocessor import ImagePreprocessor, get_smart_size
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.multimodal_collator import _collate
from olmo.preprocessing.multimodal_preprocessor import (
    MultimodalPreprocessor,
    get_multimodal_rope_index,
)
from olmo.preprocessing.preprocessor_utils import n_vit_patches
from olmo.preprocessing.text_preprocessor import InterleavedTextPreprocessor
from olmo.tokenizer import TokenizerConfig

FACTOR = 28  # image_patch_size(14) * pooling_size(2)
MIN_AREA = 14 * 14
MAX_AREA = 1408


def get_tokenizer():
    return TokenizerConfig("Qwen/Qwen3-4B").build(None)


def get_vit_preprocessor(resize="siglip-dynamic"):
    return ImagePreprocessor(
        normalize="siglip", resize=resize, image_patch_size=14,
        base_image_input_size=(378, 378), resize_factor=FACTOR,
    )


def get_dynamic_preprocessor(tokenizer, max_area=MAX_AREA, min_area=MIN_AREA,
                             use_col_tokens=True, max_images=None):
    cfg = MultiCropConfig(
        crop_mode="dynamic", min_area=min_area, max_area=max_area,
        pooling_w=2, pooling_h=2, use_col_tokens=use_col_tokens, max_images=max_images,
    )
    return cfg.build_image_preprocessor(
        tokenizer, get_vit_preprocessor(), image_padding_mask=False)


# ---------------------------------------------------------------------------
# get_smart_size
# ---------------------------------------------------------------------------

SIZES = [
    (1, 1), (10, 10), (28, 28), (378, 378), (500, 120), (768, 1024), (1024, 768),
    (1920, 1080), (2000, 1000), (4000, 3000), (100, 3000), (8000, 50), (50000, 50000),
    (1, 50000), (50000, 1),
]


@pytest.mark.parametrize("height,width", SIZES)
def test_get_smart_size_satisfies_its_constraints(height, width):
    h, w = get_smart_size(height, width, FACTOR, MIN_AREA, MAX_AREA)
    assert h % FACTOR == 0 and w % FACTOR == 0, "both sides must be multiples of factor"
    blocks = (h // FACTOR) * (w // FACTOR)
    assert MIN_AREA <= blocks <= MAX_AREA, f"{blocks} blocks outside [{MIN_AREA}, {MAX_AREA}]"


def test_get_smart_size_preserves_aspect_ratio_when_it_can():
    # Ratios that comfortably fit the budget should come back close to the original. Extreme
    # ratios are excluded: hitting min_area/max_area can force the ratio to be sacrificed.
    for height, width in [(1024, 768), (768, 1024), (1920, 1080), (4000, 3000), (2000, 1000)]:
        h, w = get_smart_size(height, width, FACTOR, MIN_AREA, MAX_AREA)
        assert abs(np.log((h / w) / (height / width))) < 0.05


def test_get_smart_size_upscales_below_min_area():
    # min_area is a floor, so a tiny image is scaled up rather than left small
    h, w = get_smart_size(10, 10, FACTOR, MIN_AREA, MAX_AREA)
    assert (h // FACTOR) * (w // FACTOR) == MIN_AREA


def test_get_smart_size_rejects_degenerate_input():
    with pytest.raises(ValueError):
        get_smart_size(0, 10, FACTOR, MIN_AREA, MAX_AREA)


# ---------------------------------------------------------------------------
# The dynamic branch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("height,width", [
    (378, 378), (1024, 768), (2000, 1000), (100, 3000), (10, 10), (4000, 3000)])
def test_dynamic_branch_output_contract(height, width):
    tokenizer = get_tokenizer()
    preprocessor, _ = get_dynamic_preprocessor(tokenizer)
    out = preprocessor(np.zeros([height, width, 3], dtype=np.uint8))

    grid_h, grid_w = out.vit_patch_grids[0]
    assert out.vit_patch_grids.shape == (1, 2)
    # One crop per image, so the crop axis is dropped and `images` is 2-D
    assert out.images.ndim == 2
    assert out.images.shape[0] == grid_h * grid_w

    n_patch_tokens = (out.tokens == tokenizer.image_patch_token_id).sum()
    assert out.token_pooling.shape[0] == n_patch_tokens

    # `resize_factor == patch_size * pooling_size` makes the grid divide evenly by the pooling
    # window, so `arange_for_pooling` never has to pad
    assert grid_h % 2 == 0 and grid_w % 2 == 0
    assert (out.token_pooling < 0).sum() == 0

    assert out.vit_patch_grids.tolist() == [[grid_h, grid_w]]


def test_dynamic_branch_respects_the_area_budget():
    tokenizer = get_tokenizer()
    preprocessor, _ = get_dynamic_preprocessor(tokenizer, max_area=256, min_area=16)
    for height, width in SIZES:
        out = preprocessor(np.zeros([height, width, 3], dtype=np.uint8))
        grid_h, grid_w = out.vit_patch_grids[0]
        n_visual_tokens = (grid_h // 2) * (grid_w // 2)
        assert 16 <= n_visual_tokens <= 256, f"{height}x{width} -> {n_visual_tokens} tokens"


def test_get_output_shapes_bounds_every_output():
    """The probe shapes must be genuine upper bounds, including for extreme aspect ratios.

    The pre-existing probes (50000x100 etc.) do not bound the dynamic mode, since `get_smart_size`
    rescales everything to the area budget -- the worst case depends on the aspect ratio instead.
    In particular the token count peaks at a one-block-wide column, not at a near-square grid.

    Uses the production `max_area`: at small values the old probes happen to land on the extreme
    column anyway, which would hide the gap (at 1408 they fall 1232 tokens short of it).
    """
    tokenizer = get_tokenizer()
    preprocessor, _ = get_dynamic_preprocessor(tokenizer, max_area=MAX_AREA, min_area=MIN_AREA)
    spec = preprocessor.get_output_shapes()

    rng = np.random.RandomState(0)
    sizes = list(SIZES)
    sizes += [(rng.randint(1, 6000), rng.randint(1, 6000)) for _ in range(40)]
    sizes += [(rng.randint(1, 60), rng.randint(2000, 60000)) for _ in range(20)]
    sizes += [(rng.randint(2000, 60000), rng.randint(1, 60)) for _ in range(20)]

    for height, width in sizes:
        out = preprocessor(np.zeros([height, width, 3], dtype=np.uint8))
        for key in ["images", "token_pooling", "tokens", "vit_patch_grids"]:
            actual = getattr(out, key).shape
            limit = spec[key].shape
            assert len(actual) == len(limit)
            for i, (a, b) in enumerate(zip(actual, limit)):
                assert a <= b, f"{height}x{width}: {key} dim{i} is {a} > spec {b}"


def test_get_output_shapes_bound_is_tight():
    """A bound nobody reaches wastes padded memory on every batch, so check it is attained."""
    tokenizer = get_tokenizer()
    preprocessor, _ = get_dynamic_preprocessor(tokenizer, max_area=MAX_AREA, min_area=MIN_AREA)
    spec = preprocessor.get_output_shapes()
    # The one-block-wide column maximizes tokens: 2 + max_area visual + max_area column tokens
    assert spec["tokens"].shape[0] == 2 + 2 * MAX_AREA
    # `images` is rounded up to a multiple of 128 for padding stability
    assert spec["images"].shape[0] == (4 * MAX_AREA + 127) // 128 * 128
    assert spec["token_pooling"].shape[0] == MAX_AREA


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def test_dynamic_images_collate_and_unpad_by_grid():
    tokenizer = get_tokenizer()
    preprocessor, _ = get_dynamic_preprocessor(tokenizer, max_area=256, min_area=16)
    spec = preprocessor.get_output_shapes()

    outs = [preprocessor(np.zeros([h, w, 3], dtype=np.uint8))
            for h, w in [(600, 400), (200, 1400), (500, 500), (100, 100)]]
    batch = _collate([o.images for o in outs], spec["images"].shape, np.float32,
                     pad="to_max", pad_value=-1, allow_truncate=False)
    assert batch.shape == (4,) + tuple(spec["images"].shape)

    for i, out in enumerate(outs):
        grid_h, grid_w = out.vit_patch_grids[0]
        n = grid_h * grid_w
        assert (batch[i, :n].numpy() == out.images).all(), "the real patches must survive padding"
        assert (batch[i, n:].numpy() == -1).all(), "everything past the grid must be padding"


def test_multi_image_pooling_offsets_partition_the_patch_axis():
    """`token_pooling` indexes the flat patch axis, so per-image offsets must be patch counts.

    Using `prod(images.shape[:2])` -- correct for the 3-D multi-crop layout -- would offset by
    `n_patches * patch_dim` here and index far out of range.
    """
    tokenizer = get_tokenizer()
    _, multi = get_dynamic_preprocessor(tokenizer, max_area=400, min_area=196, max_images=3)
    parts = multi([
        np.zeros([600, 400, 3], dtype=np.uint8),
        np.zeros([200, 1400, 3], dtype=np.uint8),
        np.zeros([500, 500, 3], dtype=np.uint8),
    ])
    assert len({tuple(p.vit_patch_grids[0]) for p in parts}) == 3, "grids should differ"

    all_crops, pooled = [], []
    for part in parts:
        offset = sum(n_vit_patches(x) for x in all_crops)
        pooled.append(np.where(part.token_pooling >= 0, part.token_pooling + offset,
                               part.token_pooling))
        all_crops.append(part.images)
    images = np.concatenate(all_crops)
    token_pooling = np.concatenate(pooled)

    starts = np.cumsum([0] + [n_vit_patches(x) for x in all_crops])
    assert starts[-1] == images.shape[0]
    assert token_pooling.max() < images.shape[0]
    row = 0
    for i, part in enumerate(parts):
        block = token_pooling[row:row + part.token_pooling.shape[0]]
        assert (block == part.token_pooling + starts[i]).all()
        assert block.min() >= starts[i] and block.max() < starts[i + 1]
        row += part.token_pooling.shape[0]


def test_n_vit_patches_handles_both_layouts():
    assert n_vit_patches(np.zeros((7, 729, 588), np.float32)) == 7 * 729  # multi-crop
    assert n_vit_patches(np.zeros((4144, 588), np.float32)) == 4144       # dynamic


# ---------------------------------------------------------------------------
# 3D (t, h, w) multimodal RoPE
# ---------------------------------------------------------------------------

START, PATCH, END, TEXT = 100, 101, 102, 5
POOLING = 2


def build_mrope_tokens(grids, pooling=POOLING, pre=3, mid=2, post=4):
    """A `use_col_tokens=False` stream: text, then <start> patch* <end> per image, then text."""
    tokens = [TEXT] * pre
    for grid_h, grid_w in grids:
        tokens += [START] + [PATCH] * ((grid_h // pooling) * (grid_w // pooling))
        tokens += [END] + [TEXT] * mid
    return np.array(tokens + [TEXT] * post, dtype=np.int64)


def test_mrope_index_golden_values():
    grids = np.array([[6, 8]], dtype=np.int32)  # pooled 3x4
    tokens = build_mrope_tokens([(6, 8)], pre=3, mid=0, post=2)
    pos = get_multimodal_rope_index(tokens, grids, POOLING, START, PATCH)

    assert pos.shape == (MROPE_AXES, len(tokens))
    # text (incl. <start>) is sequential on every axis
    assert pos[:, :4].tolist() == [[0, 1, 2, 3]] * 3
    # the image block: t pinned to the anchor, (h, w) sweeping the pooled grid from the anchor
    anchor = 4
    assert pos[0, 4:16].tolist() == [anchor] * 12
    assert pos[1, 4:16].tolist() == [anchor + r for r in [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]]
    assert pos[2, 4:16].tolist() == [anchor + c for c in [0, 1, 2, 3] * 3]
    # text resumes past the extent the image occupied (<end> plus the two trailing text tokens)
    assert pos[:, 16:].tolist() == [[8, 9, 10]] * 3


def test_mrope_index_golden_values_with_spatial_reset():
    grids = np.array([[6, 8]], dtype=np.int32)
    tokens = build_mrope_tokens([(6, 8)], pre=3, mid=0, post=2)
    pos = get_multimodal_rope_index(tokens, grids, POOLING, START, PATCH, spatial_reset=True)

    anchor = 4
    assert pos[0, 4:16].tolist() == [anchor] * 12, "t still carries the anchor"
    assert pos[1, 4:16].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], "h restarts at 0"
    assert pos[2, 4:16].tolist() == [0, 1, 2, 3] * 3, "w restarts at 0"
    # The spatial extent is still reserved, so following text is unaffected
    assert pos[:, 16:].tolist() == [[8, 9, 10]] * 3


@pytest.mark.parametrize("grids", [[], [(4, 4)], [(2, 6), (8, 2)], [(6, 8), (4, 4), (2, 2)]])
def test_mrope_index_invariants(grids):
    tokens = build_mrope_tokens(grids)
    grid_arr = (np.array(grids, dtype=np.int32).reshape(-1, 2) if grids
                else np.zeros((0, 2), dtype=np.int32))
    plain = get_multimodal_rope_index(tokens, grid_arr, POOLING, START, PATCH)
    reset = get_multimodal_rope_index(tokens, grid_arr, POOLING, START, PATCH, spatial_reset=True)

    is_visual = tokens == PATCH
    for pos in (plain, reset):
        assert pos.shape == (MROPE_AXES, len(tokens))
        # Only `t` is monotonic overall: within an image `w` restarts on every row and `h` repeats
        # along one, which is the whole point of the 2D layout.
        assert (np.diff(pos[0]) >= 0).all(), "t must be non-decreasing"
        for axis in pos:
            assert (np.diff(axis[~is_visual]) >= 0).all(), "text positions must be non-decreasing"

    # Text shares one position across all axes, and is unaffected by spatial_reset
    assert (plain[:, ~is_visual] == reset[:, ~is_visual]).all()
    assert (plain[0, ~is_visual] == plain[1, ~is_visual]).all()
    assert (plain[1, ~is_visual] == plain[2, ~is_visual]).all()

    # Every image block holds t constant, and spatial_reset restarts its (h, w) at 0
    for i, start in enumerate(np.argwhere(tokens == START)[:, 0]):
        grid_h, grid_w = grid_arr[i] // POOLING
        block = slice(start + 1, start + 1 + grid_h * grid_w)
        assert len(set(plain[0, block].tolist())) == 1
        assert len(set(reset[0, block].tolist())) == 1
        assert reset[1, block].min() == 0 and reset[2, block].min() == 0


def test_mrope_index_text_only_is_plain_sequential():
    tokens = np.array([TEXT] * 5, dtype=np.int64)
    pos = get_multimodal_rope_index(tokens, np.zeros((0, 2), np.int32), POOLING, START, PATCH)
    assert (pos == np.broadcast_to(np.arange(5), (MROPE_AXES, 5))).all()


def test_mrope_index_rejects_non_contiguous_visual_tokens():
    """Column tokens break the arithmetic, so it must fail rather than mis-assign positions."""
    grids = np.array([[6, 8]], dtype=np.int32)
    with_col_tokens = np.array(
        [TEXT] * 3 + [START] + ([PATCH] * 4 + [999]) * 3 + [END], dtype=np.int64)
    with pytest.raises(AssertionError, match="use_col_tokens"):
        get_multimodal_rope_index(with_col_tokens, grids, POOLING, START, PATCH)


# ---------------------------------------------------------------------------
# End to end, and the config guards
# ---------------------------------------------------------------------------

def build_mrope_pipeline(crop_mode="dynamic", use_col_tokens=False, spatial_reset=False):
    tokenizer = get_tokenizer()
    cfg = MultiCropConfig(
        crop_mode=crop_mode, min_area=4, max_area=64, pooling_w=2, pooling_h=2,
        max_crops=4, use_col_tokens=use_col_tokens,
    )
    image_preprocessor, _ = cfg.build_image_preprocessor(
        tokenizer, get_vit_preprocessor(), image_padding_mask=False)
    return MultimodalPreprocessor(
        text_preprocessor=InterleavedTextPreprocessor(
            tokenizer=tokenizer, max_sequence_length=4096),
        image_preprocessor=image_preprocessor,
        use_multimodal_rope=True,
        mrope_spatial_reset=spatial_reset,
    ), tokenizer


@pytest.mark.parametrize("spatial_reset", [False, True])
def test_mrope_position_ids_flow_through_text_interleaving(spatial_reset):
    preprocessor, tokenizer = build_mrope_pipeline(spatial_reset=spatial_reset)
    example = preprocessor(["Describe this image.", "A cat."],
                           image=np.zeros([400, 600, 3], dtype=np.uint8))

    position_ids, tokens = example["position_ids"], example["input_tokens"]
    assert position_ids.shape == (MROPE_AXES, len(tokens))

    is_visual = tokens == tokenizer.image_patch_token_id
    assert is_visual.sum() > 0
    assert len(set(position_ids[0][is_visual].tolist())) == 1, "t constant across the image"
    text = position_ids[:, ~is_visual]
    assert (text[0] == text[1]).all() and (text[1] == text[2]).all()


def test_mrope_requires_dynamic_crop_mode():
    preprocessor, _ = build_mrope_pipeline(crop_mode="overlap-and-resize-c2")
    with pytest.raises(ValueError, match="vit_patch_grids"):
        preprocessor(["Describe this image.", "A cat."],
                     image=np.zeros([400, 600, 3], dtype=np.uint8))


def test_mrope_rejects_column_tokens():
    preprocessor, _ = build_mrope_pipeline(use_col_tokens=True)
    with pytest.raises(AssertionError, match="use_col_tokens"):
        preprocessor(["Describe this image.", "A cat."],
                     image=np.zeros([400, 600, 3], dtype=np.uint8))


def test_collate_pads_multi_axis_position_ids_along_the_sequence_axis():
    short = np.arange(MROPE_AXES * 5).reshape(MROPE_AXES, 5)
    long = np.arange(MROPE_AXES * 8).reshape(MROPE_AXES, 8) * 10
    batch = _collate([short, long], [10, MROPE_AXES], np.int64,
                     pad="to_max", pad_value=-1, transpose=(1, 0))
    assert batch.shape == (2, MROPE_AXES, 10)
    assert (batch[0, :, :5].numpy() == short).all() and (batch[0, :, 5:].numpy() == -1).all()
    assert (batch[1, :, :8].numpy() == long).all() and (batch[1, :, 8:].numpy() == -1).all()
    assert batch.is_contiguous()


def test_collate_leaves_one_dimensional_position_ids_alone():
    batch = _collate([np.arange(4), np.arange(6)], [6], np.int64, pad="to_max")
    assert batch.shape == (2, 6)


# ---------------------------------------------------------------------------
# mrope_section validation
# ---------------------------------------------------------------------------

def llm_config(**kwargs):
    return LlmConfig(d_model=2560, n_heads=32, head_dim=128, **kwargs)


@pytest.mark.parametrize("section", [QWEN3_VL_MROPE_SECTION, (22, 21, 21), (32, 16, 16)])
def test_mrope_section_accepts_a_realizable_split(section):
    # head_dim 128 -> 64 rotary frequencies to divide between (t, h, w)
    assert llm_config(use_multimodal_rope=True, mrope_section=list(section)).mrope_section == section


def test_mrope_section_defaults_to_the_qwen3_vl_value():
    assert llm_config(use_multimodal_rope=True).mrope_section == QWEN3_VL_MROPE_SECTION
    # but stays None when MRoPE is off, since None is what keeps it off
    assert llm_config().mrope_section is None


def test_mrope_section_must_have_one_entry_per_axis():
    with pytest.raises(AssertionError, match="entries for"):
        llm_config(mrope_section=(24, 20, 20, 8))


def test_mrope_section_must_sum_to_half_the_head_dim():
    """The temporal axis takes whatever is left over, so `mrope_section[0]` is never read directly
    and a section that does not sum correctly silently means something else."""
    with pytest.raises(AssertionError, match="sum to head_dim"):
        llm_config(mrope_section=(16, 16, 16))


def test_mrope_section_rejects_a_chunked_qwen2_vl_section():
    """`(16, 24, 24)` is Qwen2.5-VL's *chunked* value and sums to 64, so the sum check alone lets it
    through -- but this is Qwen3-VL's *interleaved* scheme, where axis 1's stride would need 72
    frequencies and get truncated, realizing `(22, 21, 21)` instead of what the config claims.
    """
    with pytest.raises(AssertionError, match="does not fit"):
        llm_config(mrope_section=(16, 24, 24))


def test_mrope_section_validated_against_inferred_head_dim():
    config = LlmConfig(d_model=2048, n_heads=16, mrope_section=QWEN3_VL_MROPE_SECTION)
    assert config.effective_head_dim == 128
    with pytest.raises(AssertionError, match="sum to head_dim"):
        LlmConfig(d_model=1024, n_heads=16, mrope_section=QWEN3_VL_MROPE_SECTION)


# ---------------------------------------------------------------------------
# The existing multi-crop path must be untouched
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

def make_packable_dynamic_example(grid_h, grid_w, n_tokens):
    n_patches = grid_h * grid_w
    return dict(
        input_tokens=np.zeros(n_tokens, np.int64), target_tokens=np.zeros(n_tokens, np.int64),
        loss_masks=np.zeros(n_tokens, np.float32), position_ids=np.arange(n_tokens),
        images=np.zeros((n_patches, 588), np.float32),
        token_pooling=np.arange(n_patches).reshape(-1, 4),
        vit_patch_grids=np.array([[grid_h, grid_w]], np.int32),
    )


def make_packable_text_example(n_tokens):
    return dict(
        input_tokens=np.zeros(n_tokens, np.int64), target_tokens=np.zeros(n_tokens, np.int64),
        loss_masks=np.zeros(n_tokens, np.float32), position_ids=np.arange(n_tokens))


def test_pack_handles_differing_grids_and_text_only_examples():
    from olmo.data.dynamic_packer import pack

    first = make_packable_dynamic_example(6, 8, 60)
    second = make_packable_dynamic_example(4, 6, 40)
    out = pack(dict(first), dict(second), make_packable_text_example(20))

    assert out["vit_patch_grids"].tolist() == [[6, 8], [4, 6]], "one row per image, text adds none"

    # the second image's pooling indices must be offset past the first image's patches
    assert out["images"].shape[0] == 48 + 24
    assert out["token_pooling"][:12].max() < 48
    assert out["token_pooling"][12:].min() >= 48
    assert out["token_pooling"].max() < out["images"].shape[0]


def test_multi_crop_modes_do_not_emit_the_dynamic_fields():
    tokenizer = get_tokenizer()
    for crop_mode in ["resize", "overlap-and-resize-c2"]:
        cfg = MultiCropConfig(crop_mode=crop_mode, max_crops=8, overlap_margins=(4, 4),
                              pooling_w=2, pooling_h=2)
        preprocessor, _ = cfg.build_image_preprocessor(
            tokenizer, get_vit_preprocessor(resize="siglip"), image_padding_mask=False)
        out = preprocessor(np.zeros([1024, 768, 3], dtype=np.uint8))
        assert out.images.ndim == 3, "multi-crop keeps its crop axis"
        assert out.vit_patch_grids is None, f"{crop_mode} should not emit vit_patch_grids"
        assert "vit_patch_grids" not in preprocessor.get_output_shapes()
