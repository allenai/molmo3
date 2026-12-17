"""Segmentation under a variable patch grid.

Deriving the grid from `resized_size // 14`, or skipping a hard-coded 196 leading pooled tokens, only
holds for the multi-crop layout with patch 14 and a 14x14 global crop. `segmentation_grid` reads both
off the preprocessor's own output instead, so this covers two things: the multi-crop numbers are
unchanged, and `dynamic` (one crop, no global crop, per-image grid) round-trips at odd and even grids
alike.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.data.data_formatter import DataFormatter
from olmo.model_configs import VISION_BACKBONES
from olmo.message import ImageMsg, InterleavedText, PLACEHOLDER, Segmentation
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.models.molmo3.molmo3_grounding_formatter import (
    Molmo3GroundingPreprocessor, segmentation_grid)
from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
from olmo.models.molmo3.connector import ConnectorConfig
from olmo.nn.llm import LlmConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig

PATCH_LOCATION = 3
POOLING = 2


def config(crop_mode="dynamic", pooling=POOLING, max_area=400):
    """A real-size ViT (378px / patch 14), which is what makes the multi-crop numbers meaningful."""
    dynamic = crop_mode == "dynamic"
    vit = replace(
        VISION_BACKBONES["siglip2_packed" if dynamic else "siglip2"],
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8,
        image_num_layers=2, image_mlp_dim=64, init_path=None,
        max_patches=pooling * pooling * max_area)
    llm = LlmConfig(
        d_model=64, n_heads=4, head_dim=16, n_layers=2, mlp_hidden_size=128,
        max_sequence_length=8192, init_path=None, attention_type="sdpa", rope=True,
        vocab_size=152064, embedding_size=152064, additional_vocab_size=128)
    llm.tokenizer.identifier = "Qwen/Qwen3-4B"
    image = (
        MultiCropConfig(crop_mode="dynamic", min_area=4, max_area=max_area,
                        pooling_w=pooling, pooling_h=pooling, max_images=1)
        if dynamic else
        MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=6,
                        pooling_w=pooling, pooling_h=pooling, max_images=1))
    return Molmo3Config(
        llm=llm, vit=vit, connector=ConnectorConfig(vit_layers=(-1, -2)),
        data_formatter=DataFormatter(max_images=1),
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=image, grounding=Molmo3GroundingPreprocessor()),
        patch_location=PATCH_LOCATION)


def image_metadata(cfg, h, w):
    preprocessor = cfg.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=8192)
    rng = np.random.RandomState(0)
    img = rng.randint(64, 192, (h, w, 3)).astype(np.uint8)
    mm = []
    preprocessor.tokenize_message(
        InterleavedText(PLACEHOLDER, [ImageMsg(img)]), np.random.RandomState(1), mm)
    return preprocessor, mm


SHAPES = [(300, 200), (1200, 400), (600, 600), (37, 500), (64, 64)]


# ---------------------------------------------------------------------------
# segmentation_grid
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("h,w", SHAPES)
def test_multi_crop_grid_matches_the_old_hard_coded_derivation(h, w):
    """It read the grid as `resized_size // 14` and skipped exactly 196 pooled tokens."""
    _, mm = image_metadata(config("overlap-and-resize-c2"), h, w)
    patch_h, patch_w, pooling, n_prefix = segmentation_grid(mm[0])
    w_rs, h_rs = mm[0]["resized_size"]
    assert (patch_h, patch_w) == (h_rs // 14, w_rs // 14)
    assert pooling == POOLING
    assert n_prefix == 196, "the global crop contributes 14x14 pooled tokens"


@pytest.mark.parametrize("h,w", SHAPES)
def test_dynamic_has_no_leading_pooled_block(h, w):
    """One crop and no global crop, so the mask grid starts at pooled token 0."""
    _, mm = image_metadata(config("dynamic"), h, w)
    patch_h, patch_w, pooling, n_prefix = segmentation_grid(mm[0])
    assert n_prefix == 0
    assert (patch_h, patch_w) == mm[0]["vit_patch_mapping"].shape
    # The grid varies with the aspect ratio, which is the whole point of the mode
    assert patch_h > 0 and patch_w > 0


def test_dynamic_grids_actually_differ_between_aspect_ratios():
    grids = set()
    for h, w in SHAPES:
        _, mm = image_metadata(config("dynamic"), h, w)
        grids.add(segmentation_grid(mm[0])[:2])
    assert len(grids) > 1, "a fixed grid would make this test vacuous"


def test_pooled_count_covers_the_padded_grid():
    """The pooled tokens must cover the grid rounded up to whole pooling windows."""
    for h, w in SHAPES:
        _, mm = image_metadata(config("dynamic"), h, w)
        patch_h, patch_w, pooling, n_prefix = segmentation_grid(mm[0])
        expected = -(-patch_h // pooling) * -(-patch_w // pooling)
        assert mm[0]["token_pooling"].shape[0] - n_prefix == expected


def test_non_square_pooling_is_rejected_rather_than_silently_wrong():
    mm = dict(vit_patch_mapping=np.zeros((4, 4)), token_pooling=np.zeros((4, 6)))
    with pytest.raises(AssertionError, match="square pooling"):
        segmentation_grid(mm)


def test_missing_grid_is_rejected():
    mm = dict(vit_patch_mapping=None, token_pooling=np.zeros((4, 4)))
    with pytest.raises(AssertionError, match="2-D patch grid"):
        segmentation_grid(mm)


# ---------------------------------------------------------------------------
# mask -> labels -> decode
# ---------------------------------------------------------------------------

def encode_masks(cfg, h, w, masks):
    preprocessor, mm = image_metadata(cfg, h, w)
    grounding = Segmentation(masks=masks, label="thing")
    tok = preprocessor.grounding_preprocessor(grounding, mm)
    return preprocessor, mm, tok


def decode_masks(preprocessor, mm, tok):
    """Feed the encoded labels back in as if they were perfect predictions."""
    labels = tok.other_data["segmentation_labels"]
    scores = [torch.as_tensor(m, dtype=torch.float32) for m in labels]
    out = preprocessor.grounding_preprocessor.extract_grounding(
        tok.tokens, mm, [0] * len(scores), scores)
    found = [x for x in out.multi_modal if isinstance(x, Segmentation)]
    assert len(found) == 1, f"expected one Segmentation back, got {out.multi_modal}"
    return found[0].masks


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    union = (a | b).sum()
    return 1.0 if union == 0 else (a & b).sum() / union


def block_mask(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


@pytest.mark.parametrize("crop_mode", ["dynamic", "overlap-and-resize-c2"])
@pytest.mark.parametrize("h,w", [(300, 200), (1200, 400), (600, 600), (64, 64)])
def test_mask_round_trip(crop_mode, h, w):
    """A big axis-aligned block survives encode -> decode at every grid.

    The grid quantizes the mask, so this asserts a high IoU rather than equality.
    """
    cfg = config(crop_mode)
    masks = [block_mask(h, w, h // 4, 3 * h // 4, w // 4, 3 * w // 4)]
    preprocessor, mm, tok = encode_masks(cfg, h, w, masks)
    decoded = decode_masks(preprocessor, mm, tok)
    assert decoded.shape[1:] == (h, w)
    assert iou(decoded[0], masks[0]) > 0.9, f"IoU too low: {iou(decoded[0], masks[0])}"


@pytest.mark.parametrize("h,w", [(300, 200), (37, 500)])
def test_multiple_masks_round_trip_in_order(h, w):
    cfg = config("dynamic")
    top = block_mask(h, w, 0, h // 2, 0, w)
    bottom = block_mask(h, w, h // 2, h, 0, w)
    preprocessor, mm, tok = encode_masks(cfg, h, w, [top, bottom])
    decoded = decode_masks(preprocessor, mm, tok)
    assert decoded.shape[0] == 2
    # encode sorts masks by their first active token, so `top` stays first
    assert iou(decoded[0], top) > 0.85
    assert iou(decoded[1], bottom) > 0.85


@pytest.mark.parametrize("segmentation_sort", ["mask", "patch"])
@pytest.mark.parametrize("h,w", [(300, 200), (37, 500)])
def test_multiple_masks_round_trip_under_each_sort(segmentation_sort, h, w):
    """Both orderings put the top block first, and `patch` leaves the anchors sorted."""
    cfg = config("dynamic")
    cfg.mm_preprocessor.grounding.segmentation_sort = segmentation_sort
    top = block_mask(h, w, 0, h // 2, 0, w)
    bottom = block_mask(h, w, h // 2, h, 0, w)
    preprocessor, mm, tok = encode_masks(cfg, h, w, [bottom, top])
    decoded = decode_masks(preprocessor, mm, tok)
    assert decoded.shape[0] == 2
    assert iou(decoded[0], top) > 0.85
    assert iou(decoded[1], bottom) > 0.85
    if segmentation_sort == "patch":
        anchors = tok.other_data["point_labels"][:-1, 0]
        assert np.all(np.diff(anchors) >= 0), anchors


@pytest.mark.parametrize("pooling", [2, 3])
def test_dynamic_grids_always_divide_by_the_pooling_window(pooling):
    """Why dynamic never needs the odd-grid padding: images are sized in multiples of
    `patch_size * pooling`, so the patch grid divides evenly by the pooling window."""
    cfg = config("dynamic", pooling=pooling)
    for h, w in SHAPES + [(500, 37), (101, 997), (213, 131)]:
        _, mm = image_metadata(cfg, h, w)
        patch_h, patch_w, derived, _ = segmentation_grid(mm[0])
        assert derived == pooling
        assert (patch_h % pooling, patch_w % pooling) == (0, 0), \
            f"{h}x{w} gave a {patch_h}x{patch_w} grid, which pooling {pooling} does not divide"


@pytest.mark.parametrize("h,w", [(300, 200), (1200, 400)])  # 27x27, and 84x27 (odd in one axis)
def test_odd_multi_crop_grid_round_trips(h, w):
    """Multi-crop *can* land on an odd grid (e.g. 27x27), which gets padded to a whole pooling
    window on the way in and has to be cropped back on the way out."""
    cfg = config("overlap-and-resize-c2")
    _, mm = image_metadata(cfg, h, w)
    patch_h, patch_w, pooling, _ = segmentation_grid(mm[0])
    assert (patch_h % pooling, patch_w % pooling) != (0, 0), \
        f"grid {patch_h}x{patch_w} is not odd, so this test would be vacuous"
    masks = [block_mask(h, w, h // 4, 3 * h // 4, w // 4, 3 * w // 4)]
    preprocessor, mm, tok = encode_masks(cfg, h, w, masks)
    decoded = decode_masks(preprocessor, mm, tok)
    assert iou(decoded[0], masks[0]) > 0.9


@pytest.mark.parametrize("pooling", [2, 3])
def test_round_trip_at_other_pooling_sizes(pooling):
    """`hp=2, wp=2` was hard-coded in both directions."""
    cfg = config("dynamic", pooling=pooling)
    h, w = 300, 200
    masks = [block_mask(h, w, h // 4, 3 * h // 4, w // 4, 3 * w // 4)]
    preprocessor, mm, tok = encode_masks(cfg, h, w, masks)
    _, _, derived, _ = segmentation_grid(mm[0])
    assert derived == pooling
    decoded = decode_masks(preprocessor, mm, tok)
    assert iou(decoded[0], masks[0]) > 0.9
