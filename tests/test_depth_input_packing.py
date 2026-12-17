"""RGB and text examples must retain depth/image alignment when packed with RGB-D."""

import numpy as np
import pytest
import torch

from olmo.data.dynamic_packer import pack
from olmo.preprocessing.multimodal_collator import MMCollator
from olmo.preprocessing.preprocessor_utils import TensorSpec
from olmo import tokenizer


def _example(n_images: int, depth: int | None, dynamic: bool) -> dict:
    example = dict(input_tokens=np.array([10]), position_ids=np.array([0]))
    if n_images:
        shape = (n_images, 12) if dynamic else (n_images, 2, 12)
        example["images"] = np.zeros(shape, dtype=np.uint8)
        example["token_pooling"] = np.array([[0]])
        if depth is not None:
            example["depth_patches"] = np.full(shape[:-1] + (4,), depth, dtype=np.uint8)
    return example


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("rgb_first", [False, True])
def test_mixed_pack_preserves_depth_offsets(dynamic: bool, rgb_first: bool) -> None:
    rgb = _example(2, None, dynamic)
    rgbd = _example(1, 123, dynamic)
    text = _example(0, None, dynamic)
    batch = pack(rgb, text, rgbd) if rgb_first else pack(rgbd, text, rgb)
    assert batch["depth_patches"].shape[:-1] == batch["images"].shape[:-1]
    expected = [0, 0, 123] if rgb_first else [123, 0, 0]
    assert np.array_equal(batch["depth_patches"].reshape(3, -1)[:, 0], expected)
    first_crops = 2 if rgb_first else 1
    first_patches = first_crops if dynamic else first_crops * 2
    assert np.array_equal(batch["token_pooling"][:, 0], [0, first_patches])


def test_collator_all_missing_depth_is_invalid_zero() -> None:
    special_tokens = {
        key: i
        for i, key in enumerate(
            [
                tokenizer.IM_END_TOKEN,
                tokenizer.IM_START_TOKEN,
                tokenizer.IM_COL_TOKEN,
                tokenizer.IMAGE_LOW_RES_TOKEN,
                tokenizer.IMAGE_PATCH_TOKEN,
            ]
        )
    }
    shapes = {
        "tokens": TensorSpec((1,), np.int64),
        "depth_patches": TensorSpec((2, 3, 4), np.uint8),
    }
    collator = MMCollator(special_tokens, shapes, include_metadata=False, pad="to_max")
    batch = collator(
        [
            dict(
                input_tokens=np.array([10]),
                target_tokens=np.array([11]),
                position_ids=np.array([0]),
                loss_masks=np.array([1.0]),
            )
        ]
    )
    assert torch.count_nonzero(batch["depth_patches"]) == 0
