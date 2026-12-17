"""Tests for `interpolate_position_embedding`, which resamples the ViT position table per image."""
import pytest
import torch
import torch.nn.functional as F

from olmo.nn.image_vit import PatchPackingUtils, interpolate_position_embedding

SIDE = 4
DIM = 3


def make_table(side=SIDE, dim=DIM):
    """A table whose every entry is distinct, so a wrong gather cannot look right by accident."""
    return torch.arange(side * side * dim, dtype=torch.float32).reshape(side * side, dim)


def grids(*per_row):
    """`grids([(2,3),(3,2)], [(4,4)])` -> a (batch, n_images, 2) tensor."""
    width = max(len(row) for row in per_row)
    padded = [list(row) + [(-1, -1)] * (width - len(row)) for row in per_row]
    return torch.tensor([[list(g) for g in row] for row in padded])


def reference(table, height, width, side=SIDE, dim=DIM):
    """One image, via torch's own bilinear resize."""
    out = F.interpolate(
        table.reshape(side, side, dim).permute(2, 0, 1)[None],
        size=(height, width), mode="bilinear", align_corners=True)
    return out[0].permute(1, 2, 0).reshape(-1, dim)


# ---------------------------------------------------------------------------
# Correctness against torch
# ---------------------------------------------------------------------------

def test_native_grid_is_exactly_the_identity():
    """Load-bearing: it is what lets the packed and non-packed ViTs be compared numerically.

    Both paths interpolate, but with different filters, so they only agree where interpolation is a
    no-op. That has to be *bit*-exact, not merely close, or the comparison needs a tolerance that
    would hide real bugs.
    """
    table = make_table()
    out = interpolate_position_embedding(table, grids([(SIDE, SIDE)]))
    assert torch.equal(out, table)


def test_corner_patches_land_on_table_corners():
    table = make_table()
    out = interpolate_position_embedding(table, grids([(2, 2)]))
    expected = torch.stack([
        table[0], table[SIDE - 1], table[(SIDE - 1) * SIDE], table[SIDE * SIDE - 1]])
    assert torch.equal(out, expected), "align_corners=True must hit all four corners"


@pytest.mark.parametrize("height,width", [(3, 5), (7, 2), (8, 8), (2, 2), (5, 5), (1, 4), (4, 1)])
def test_matches_torch_bilinear_align_corners(height, width):
    table = make_table()
    mine = interpolate_position_embedding(table, grids([(height, width)]))
    assert torch.allclose(mine, reference(table, height, width), atol=1e-5)


def test_degenerate_single_patch_grid():
    # A 1x1 grid has no extent to spread over; torch samples the table's first entry
    table = make_table()
    mine = interpolate_position_embedding(table, grids([(1, 1)]))
    assert mine.shape == (1, DIM)
    assert torch.allclose(mine, reference(table, 1, 1), atol=1e-5)


def test_upsampling_beyond_the_table():
    table = make_table()
    mine = interpolate_position_embedding(table, grids([(9, 7)]))
    assert mine.shape == (63, DIM)
    assert torch.allclose(mine, reference(table, 9, 7), atol=1e-5)


# ---------------------------------------------------------------------------
# Ordering: the contract that removes the need for a scatter
# ---------------------------------------------------------------------------

def test_output_order_matches_to_packed():
    """The result is added straight onto the packed patches, so the orders must agree.

    Getting this wrong would silently give patches another image's position embedding, which no
    shape check could catch.
    """
    table = make_table()
    layout = grids([(2, 3), (3, 2)], [(4, 4)])
    packed_positions = interpolate_position_embedding(table, layout)

    _, cu_seqlens, _, _ = PatchPackingUtils.to_packed(torch.zeros(2, 22, DIM), layout)
    assert packed_positions.shape[0] == int(cu_seqlens[-1])

    offset = 0
    for height, width in [(2, 3), (3, 2), (4, 4)]:
        n = height * width
        standalone = interpolate_position_embedding(table, grids([(height, width)]))
        assert torch.equal(packed_positions[offset:offset + n], standalone), (height, width)
        offset += n


def test_two_dimensional_grids_are_accepted():
    table = make_table()
    flat = interpolate_position_embedding(table, torch.tensor([[2, 2], [3, 3]]))
    nested = interpolate_position_embedding(table, grids([(2, 2)], [(3, 3)]))
    assert torch.equal(flat, nested)


# ---------------------------------------------------------------------------
# Padding and validation
# ---------------------------------------------------------------------------

def test_padding_images_contribute_nothing():
    table = make_table()
    with_padding = interpolate_position_embedding(table, grids([(2, 2), (-1, -1)]))
    without = interpolate_position_embedding(table, grids([(2, 2)]))
    assert torch.equal(with_padding, without)


def test_all_padding_returns_empty():
    table = make_table()
    out = interpolate_position_embedding(table, grids([(-1, -1)]))
    assert out.shape == (0, DIM) and out.dtype == table.dtype


def test_non_square_table_is_rejected():
    with pytest.raises(AssertionError, match="not square"):
        interpolate_position_embedding(torch.zeros(15, DIM), grids([(2, 2)]))


def test_preserves_table_dtype():
    table = make_table().to(torch.bfloat16)
    out = interpolate_position_embedding(table, grids([(3, 5)]))
    assert out.dtype == torch.bfloat16
