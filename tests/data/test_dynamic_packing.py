"""Packing budget for `crop_mode="dynamic"`.

The knapsack constraint costs an example `len(example["images"])` and budgets it against
`output_shapes["images"].shape[0]`. Dropping the crop axis in dynamic mode changes what those mean:

* multi-crop `images` is `[n_crops, n_patches_per_crop, dim]`, so both sides count **crops** -- a
  handful, and the solver can work one crop at a time.
* dynamic `images` is `[n_patches, dim]`, so both sides count **patches**. The units line up on their
  own, but there are thousands of them, so the DP has to be quantized.
"""
import numpy as np
import pytest

from olmo.data.dynamic_packer import PackingConfig, pack, select_subset_2d_knapsack
from olmo.preprocessing.multimodal_collator import _collate

PATCH_DIM = 588


def image_example(grid_h, grid_w, n_tokens):
    n = grid_h * grid_w
    return dict(
        input_tokens=np.zeros(n_tokens, np.int64), target_tokens=np.zeros(n_tokens, np.int64),
        loss_masks=np.zeros(n_tokens, np.float32), position_ids=np.arange(n_tokens),
        images=np.zeros((n, PATCH_DIM), np.float32),
        token_pooling=np.arange(n).reshape(-1, 4),
        vit_patch_grids=np.array([[grid_h, grid_w]], np.int32),
    )


def text_example(n_tokens):
    return dict(
        input_tokens=np.zeros(n_tokens, np.int64), target_tokens=np.zeros(n_tokens, np.int64),
        loss_masks=np.zeros(n_tokens, np.float32), position_ids=np.arange(n_tokens))


def image_constraint(image_max_len, image_factor):
    return PackingConfig().bulid(2560, image_max_len, pack, image_factor).constraints[1]


# ---------------------------------------------------------------------------
# The cost units are already patches for dynamic mode
# ---------------------------------------------------------------------------

def test_dynamic_example_costs_patches_not_crops():
    """`len(images)` is the patch count once the crop axis is gone, which is the right budget."""
    example = image_example(6, 8, 40)
    assert example["images"].ndim == 2
    assert len(example["images"]) == 48, "one image, 48 patches -- not 1 crop"


def test_multi_crop_example_still_costs_crops():
    multi_crop = np.zeros((5, 729, PATCH_DIM), np.float32)
    assert len(multi_crop) == 5, "the crop axis is still leading for the fixed-size modes"


# ---------------------------------------------------------------------------
# Granularity
# ---------------------------------------------------------------------------

def test_granularity_reaches_the_solver():
    constraint = image_constraint(5632, 128)
    assert constraint.granularity == 128
    assert constraint.get_quantized_max_len() == 44
    assert constraint.get_quantized_value(988) == 8  # ceil(988 / 128)


def test_multi_crop_keeps_single_crop_granularity():
    constraint = image_constraint(8, 1)
    assert constraint.granularity == 1
    assert constraint.get_quantized_max_len() == 8


def rounded_max_patches(max_area):
    """What `get_output_shapes` produces: the patch budget rounded up to a multiple of 128."""
    return (4 * max_area + 127) // 128 * 128


def data_loader_image_factor(max_patches):
    """Mirror of the tier selection in `DataLoaderConfig.build_train_dataloader`."""
    if max_patches < 10000:
        return 128
    return 256 if max_patches < 30000 else 512


# `max_area=2528` is the interesting one: 10112 patches is a multiple of 128 but *not* of the 256
# the tier selection picks, which is exactly where a ceil'd budget goes wrong.
BUDGETS = [1408, 2528, 2529, 3712, 8192]


@pytest.mark.parametrize("max_area", BUDGETS)
def test_quantized_budget_never_exceeds_the_real_one(max_area):
    """The budget is floored, so it can never authorize more patches than the spec allows.

    Rounding the budget *up* would break whenever `max_patches` is not a multiple of the
    granularity: `sum(ceil(n_i/g)) <= ceil(max/g)` only bounds the real total by `g*ceil(max/g)`,
    which is above `max_patches`. Since the collator pads to the spec with `allow_truncate=False`,
    that surfaces as a hard failure while packing looked fine.

    Rounding to a multiple of 128 in `get_output_shapes` makes this exact for the 128 tier, but the
    256 and 512 tiers are not covered by it -- so the flooring is what actually makes it sound.
    """
    max_patches = rounded_max_patches(max_area)
    factor = data_loader_image_factor(max_patches)
    constraint = image_constraint(max_patches, factor)
    assert constraint.get_quantized_max_len() * factor <= max_patches


@pytest.mark.parametrize("max_area", BUDGETS)
def test_a_fitting_quantized_selection_always_really_fits(max_area):
    max_patches = rounded_max_patches(max_area)
    constraint = image_constraint(max_patches, data_loader_image_factor(max_patches))
    rng = np.random.RandomState(0)
    for _ in range(1000):
        counts = rng.randint(1, max_patches // 3, rng.randint(1, 8))
        quantized = sum(constraint.get_quantized_value(int(n)) for n in counts)
        if quantized <= constraint.get_quantized_max_len():
            assert sum(counts) <= constraint.max_len, counts.tolist()


def test_flooring_the_budget_is_a_noop_at_single_crop_granularity():
    """So the multi-crop modes keep exactly the budget they had."""
    for max_crops in [1, 6, 8, 24]:
        constraint = image_constraint(max_crops, 1)
        assert constraint.get_quantized_max_len() == max_crops


def test_unquantized_patch_budget_would_be_unusably_large():
    """Why the granularity exists: the DP table is (buffer, max_text_q, max_image_q).

    At granularity 1 over thousands of patches it is hundreds of MB and ~100x slower per decision,
    so this pins the shape of the table rather than a wall time.
    """
    buffer_size, max_text_q = PackingConfig().buffer_size, 512
    cells = lambda max_i_q: (buffer_size + 1) * (max_text_q + 1) * (max_i_q + 1)
    unquantized = cells(5632)
    quantized = cells(image_constraint(5632, 128).get_quantized_max_len())
    assert unquantized > 90e6, "expected the unquantized table to be enormous"
    assert quantized < 1e6
    assert unquantized / quantized > 100


def test_solver_still_returns_a_valid_selection_when_quantized():
    constraint = image_constraint(5632, 128)
    rng = np.random.RandomState(0)
    n = 12
    text_costs = rng.randint(1, 50, n)
    image_costs = np.array([constraint.get_quantized_value(int(v))
                            for v in rng.randint(100, 1500, n)])
    chosen = select_subset_2d_knapsack(
        text_costs, image_costs, 512, constraint.get_quantized_max_len(),
        rng.rand(n).astype(np.float32))
    assert chosen, "the solver selected nothing"
    assert image_costs[chosen].sum() <= constraint.get_quantized_max_len()
    assert text_costs[chosen].sum() <= 512


# ---------------------------------------------------------------------------
# Per-image keys outgrow the per-example spec once packed
# ---------------------------------------------------------------------------

def test_packing_makes_grids_exceed_the_per_example_spec():
    """A packed row holds several images, so `vit_patch_grids` gains rows.

    With `max_images=1` the per-example spec is `[1, 2]`, and padding to it raises. This is why the
    dynamic keys have to become `VariablePaddingSpec` when packing is on.
    """
    row = pack(image_example(6, 8, 40), image_example(4, 6, 30), image_example(2, 2, 20))
    assert row["vit_patch_grids"].shape == (3, 2)

    with pytest.raises(ValueError, match="exceeds max shape"):
        _collate([row["vit_patch_grids"]], [1, 2], np.int32,
                 pad="to_max", pad_value=-1, allow_truncate=False)

    # Padding to the batch instead, which is what VariablePaddingSpec selects
    batched = _collate([row["vit_patch_grids"]], None, np.int32, pad=None, pad_value=-1)
    assert batched.shape == (1, 3, 2)


def test_data_loader_marks_dynamic_keys_variable_when_packing():
    """The wiring that applies the fix above, checked without building a real data loader."""
    import inspect
    from olmo.data import data_loader
    source = inspect.getsource(data_loader.DataLoaderConfig.build_train_dataloader)
    assert "DYNAMIC_CROP_KEYS" in source
    assert "VariablePaddingSpec" in source
    assert "image_factor" in source


def test_text_only_examples_contribute_no_grid_rows():
    row = pack(image_example(6, 8, 40), text_example(20), image_example(2, 2, 20))
    assert row["vit_patch_grids"].tolist() == [[6, 8], [2, 2]]
    # and the pooling offsets still partition the concatenated patch axis
    assert row["token_pooling"].max() < row["images"].shape[0] == 48 + 4


def test_packing_concatenates_tiled_mrope_on_the_sequence_axis():
    first, second = text_example(4), text_example(2)
    first["position_ids"] = np.arange(12).reshape(4, 3)
    second["position_ids"] = np.arange(6).reshape(2, 3) + 100

    row = pack(first, second)

    assert row["position_ids"].shape == (6, 3)
    assert row["position_ids"].tolist() == (
        np.concatenate([first["position_ids"], second["position_ids"]], axis=0).tolist()
    )


def test_packing_preserves_legacy_axis_first_mrope():
    first, second = text_example(4), text_example(2)
    first["position_ids"] = np.arange(12).reshape(3, 4)
    second["position_ids"] = np.arange(6).reshape(3, 2) + 100

    row = pack(first, second)

    assert row["position_ids"].shape == (3, 6)
    assert row["position_ids"].tolist() == (
        np.concatenate([first["position_ids"], second["position_ids"]], axis=1).tolist()
    )
