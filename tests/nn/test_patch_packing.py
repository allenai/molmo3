"""Tests for `PatchPackingUtils`, which packs a right-padded patch batch for varlen attention."""
import numpy as np
import pytest
import torch

from olmo.nn.image_vit import PatchPackingUtils
from olmo.preprocessing.image_preprocessor import ImagePreprocessor
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.multimodal_collator import _collate
from olmo.tokenizer import TokenizerConfig

DIM = 4
PAD = -99.0


def make_batch(grids, max_patches, dim=DIM):
    """A padded batch whose values encode (row, position), so a mis-gather is visible.

    :param grids: per row, a list of (Hp, Wp); a non-positive grid marks a padding image
    """
    x = torch.full((len(grids), max_patches, dim), PAD)
    for row, images in enumerate(grids):
        n = sum(h * w for h, w in images if h > 0)
        x[row, :n] = torch.arange(n).float()[:, None] + row * 1000
    return x, torch.tensor([[list(g) for g in images] for images in grids])


def segment_lengths(cu_seqlens):
    return (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()


# ---------------------------------------------------------------------------
# to_packed
# ---------------------------------------------------------------------------

def test_one_segment_per_image_with_one_image_per_row():
    x, grids = make_batch([[(6, 8)], [(4, 6)]], max_patches=48)
    packed, cu_seqlens, max_seqlen, _ = PatchPackingUtils.to_packed(x, grids)
    assert packed.shape == (48 + 24, DIM)
    assert cu_seqlens.tolist() == [0, 48, 72]
    assert max_seqlen == 48
    assert cu_seqlens.dtype == torch.int32, "flash-attn wants int32 offsets"


def test_images_packed_into_one_row_stay_separate_segments():
    """The deliberate divergence from the reference implementation.

    ren_molmo sums the patch counts of every image in a batch row into a single segment, so images
    that `dynamic_packer` packed together would attend to each other inside the ViT. The LLM side
    isolates packed examples via `subsegment_ids`, and the multi-crop modes encode each crop
    independently, so the ViT must isolate them too -- otherwise a sample's features depend on what
    it happened to be packed with.
    """
    x, grids = make_batch([[(6, 8), (4, 6)]], max_patches=72)
    _, cu_seqlens, max_seqlen, _ = PatchPackingUtils.to_packed(x, grids)
    assert cu_seqlens.tolist() == [0, 48, 72], "expected per-image segments, not the fused [0, 72]"
    assert max_seqlen == 48, "max_seqlen is the longest image, not the row"


def test_padding_images_are_dropped():
    x, grids = make_batch([[(6, 8), (-1, -1)], [(-1, -1), (-1, -1)]], max_patches=48)
    packed, cu_seqlens, max_seqlen, mask = PatchPackingUtils.to_packed(x, grids)
    assert cu_seqlens.tolist() == [0, 48], "only the one real image contributes a segment"
    assert packed.shape[0] == 48 and int(mask.sum()) == 48
    assert max_seqlen == 48


def test_all_padding_batch_does_not_crash_the_kernel():
    x, grids = make_batch([[(-1, -1)]], max_patches=8)
    packed, cu_seqlens, max_seqlen, mask = PatchPackingUtils.to_packed(x, grids)
    assert packed.shape[0] == 0 and cu_seqlens.tolist() == [0] and int(mask.sum()) == 0
    assert max_seqlen == 1, "flash-attn rejects max_seqlen=0"


def test_two_dimensional_grids_are_accepted():
    # `[B, 2]` is the single-image-per-row shorthand; `[B, n_images, 2]` is what the collator emits
    x = torch.zeros(2, 8, DIM)
    _, cu_seqlens, max_seqlen, _ = PatchPackingUtils.to_packed(x, torch.tensor([[2, 2], [2, 3]]))
    assert cu_seqlens.tolist() == [0, 4, 10] and max_seqlen == 6


def test_non_trailing_padding_is_rejected():
    """Real patches are contiguous from position 0, so a padding image may only come last."""
    x, grids = make_batch([[(-1, -1), (2, 2)]], max_patches=8)
    with pytest.raises(AssertionError, match="after all real images"):
        PatchPackingUtils.to_packed(x, grids)


def test_row_needing_more_patches_than_padded_for_is_rejected():
    x, grids = make_batch([[(6, 8)]], max_patches=48)
    with pytest.raises(AssertionError, match="patches but only"):
        PatchPackingUtils.to_packed(x[:, :10], grids)


# ---------------------------------------------------------------------------
# to_padded
# ---------------------------------------------------------------------------

def test_round_trip_is_exact():
    x, grids = make_batch([[(6, 8)], [(4, 6)], [(2, 2)]], max_patches=48)
    packed, _, _, mask = PatchPackingUtils.to_packed(x, grids)
    assert torch.equal(PatchPackingUtils.to_padded(packed, mask, pad_value=PAD), x)


def test_to_padded_fills_the_invalid_region_with_pad_value():
    x, grids = make_batch([[(2, 2)]], max_patches=8)
    packed, _, _, mask = PatchPackingUtils.to_packed(x, grids)
    out = PatchPackingUtils.to_padded(packed, mask, pad_value=7.0)
    assert (out[0, 4:] == 7.0).all() and torch.equal(out[0, :4], x[0, :4])


def test_to_padded_allows_a_different_feature_dim():
    # Features come back wider than the pixel patches that went in, e.g. concatenated vit_layers
    x, grids = make_batch([[(2, 2)], [(1, 3)]], max_patches=4)
    packed, _, _, mask = PatchPackingUtils.to_packed(x, grids)
    wide = PatchPackingUtils.to_padded(packed.repeat(1, 3), mask)
    assert wide.shape == (2, 4, DIM * 3)


def test_to_padded_rejects_a_length_mismatch():
    x, grids = make_batch([[(2, 2)]], max_patches=8)
    packed, _, _, mask = PatchPackingUtils.to_packed(x, grids)
    with pytest.raises(AssertionError, match="packed rows for"):
        PatchPackingUtils.to_padded(packed[:-1], mask)


# ---------------------------------------------------------------------------
# prepend_per_segment (the per-image CLS token)
# ---------------------------------------------------------------------------

def test_prefix_token_is_inserted_once_per_segment():
    x, grids = make_batch([[(2, 2), (1, 3)]], max_patches=7)
    packed, cu_seqlens, _, _ = PatchPackingUtils.to_packed(x, grids)
    out, cu_out, is_patch = PatchPackingUtils.prepend_per_segment(
        packed, cu_seqlens, torch.full((DIM,), 7.0))

    assert cu_out.tolist() == [0, 5, 9], "every segment grows by exactly one"
    assert (~is_patch).nonzero().ravel().tolist() == [0, 5], "one prefix at each segment start"
    assert (out[~is_patch] == 7.0).all()
    assert segment_lengths(cu_out) == [5, 4]


def test_patches_survive_prefix_insertion_in_order():
    x, grids = make_batch([[(2, 2), (1, 3)]], max_patches=7)
    packed, cu_seqlens, _, mask = PatchPackingUtils.to_packed(x, grids)
    out, _, is_patch = PatchPackingUtils.prepend_per_segment(
        packed, cu_seqlens, torch.full((DIM,), 7.0))
    assert torch.equal(out[is_patch], packed)
    # Stripping the prefix then scattering has to reproduce the input, since `token_pooling` indexes
    # the original patch axis and knows nothing about CLS tokens
    assert torch.equal(PatchPackingUtils.to_padded(out[is_patch], mask, pad_value=PAD), x)


# ---------------------------------------------------------------------------
# Against a real batch from the dynamic preprocessor
# ---------------------------------------------------------------------------

def test_packs_a_real_collated_dynamic_batch():
    tokenizer = TokenizerConfig("Qwen/Qwen3-4B").build(None)
    vit_preprocessor = ImagePreprocessor(
        normalize="siglip", resize="siglip-dynamic", image_patch_size=14,
        base_image_input_size=(378, 378), resize_factor=28)
    preprocessor, _ = MultiCropConfig(
        crop_mode="dynamic", min_area=16, max_area=256, pooling_w=2, pooling_h=2,
    ).build_image_preprocessor(tokenizer, vit_preprocessor, image_padding_mask=False)
    spec = preprocessor.get_output_shapes()

    # Mid-grey noise, not zeros: a black image normalizes to exactly -1.0 under siglip, which is
    # also the collator's pad value, and would make real and padded patches indistinguishable
    rng = np.random.RandomState(0)
    outs = [preprocessor(rng.randint(64, 192, (h, w, 3)).astype(np.uint8))
            for h, w in [(600, 400), (200, 1400), (500, 500)]]

    def collate(key, dtype):
        return _collate([getattr(o, key) for o in outs], spec[key].shape, dtype,
                        pad="to_max", pad_value=-1, allow_truncate=False)

    images, grids = collate("images", np.float32), collate("vit_patch_grids", np.int32)
    packed, cu_seqlens, max_seqlen, mask = PatchPackingUtils.to_packed(images, grids)

    per_image = [int(h * w) for h, w in grids.squeeze(1)]
    assert segment_lengths(cu_seqlens) == per_image
    assert packed.shape[0] == sum(per_image) < images.shape[0] * images.shape[1]
    assert max_seqlen == max(per_image)
    assert not (packed == -1).all(-1).any(), "padding rows leaked into the packed sequence"
    assert torch.equal(PatchPackingUtils.to_padded(packed, mask, pad_value=-1.0), images)
