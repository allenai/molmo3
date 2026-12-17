"""Depth range codes must follow the RGB crop raster without interpolation."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from olmo.preprocessing.image_preprocessor import ImagePreprocessor
from olmo.preprocessing.multicrop_preprocessor import MultiCropImagePreprocessor


def _preprocessor(crop_mode: str) -> MultiCropImagePreprocessor:
    tokenizer = SimpleNamespace(
        image_patch_token_id=1,
        image_start_token_id=2,
        image_end_token_id=3,
        image_col_token_id=4,
    )
    return MultiCropImagePreprocessor(
        tokenizer=tokenizer,
        image_preprocessor=ImagePreprocessor(
            image_patch_size=2,
            base_image_input_size=(16, 16),
            resize_factor=4,
            use_image_mask=True,
        ),
        crop_mode=crop_mode,
        max_crops=8,
        min_area=1,
        max_area=60,
        overlap_margins=(2, 2),
        depth_input=True,
    )


def _unpatchify(patches: np.ndarray, height: int, width: int) -> np.ndarray:
    return (
        patches.reshape(-1, height // 2, width // 2, 2, 2)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, height, width)
    )


def _nearest(depth: np.ndarray, height: int, width: int) -> np.ndarray:
    y = np.floor((np.arange(height) + 0.5) * depth.shape[0] / height).astype(int)
    x = np.floor((np.arange(width) + 0.5) * depth.shape[1] / width).astype(int)
    return depth[y[:, None], x[None, :]]


@pytest.mark.parametrize("crop_mode", ["resize", "dynamic", "overlap-and-resize-c2"])
def test_depth_preserves_rgb_and_crop_alignment(crop_mode: str) -> None:
    preprocessor = _preprocessor(crop_mode)
    depth = (np.arange(24 * 40).reshape(24, 40) % 256).astype(np.uint8)
    image = np.repeat(depth[..., None], 3, axis=-1)
    baseline = dataclasses.replace(preprocessor, depth_input=False)(image)
    no_depth = preprocessor(image)
    actual = preprocessor(image, depth=depth)

    assert no_depth.depth_patches is None
    assert actual.depth_patches.dtype == np.uint8
    assert actual.depth_patches.shape[:-1] == actual.images.shape[:-1]
    for field in dataclasses.fields(actual):
        if field.name != "depth_patches":
            np.testing.assert_equal(
                getattr(actual, field.name), getattr(baseline, field.name)
            )
            np.testing.assert_equal(
                getattr(no_depth, field.name), getattr(baseline, field.name)
            )

    if crop_mode == "dynamic":
        height, width = actual.vit_patch_grids[0] * 2
        np.testing.assert_array_equal(
            _unpatchify(actual.depth_patches, height, width)[0], depth
        )
    else:
        crops = _unpatchify(actual.depth_patches, 16, 16)
        np.testing.assert_array_equal(crops[0], _nearest(depth, 16, 16))
        if crop_mode == "overlap-and-resize-c2":
            assert crops.shape[0] == 9
            for index, (y, x) in enumerate(
                ((y, x) for y in (0, 8) for x in (0, 8, 16, 24)), start=1
            ):
                np.testing.assert_array_equal(
                    crops[index], depth[y : y + 16, x : x + 16]
                )


@pytest.mark.parametrize("crop_mode", ["resize", "overlap-and-resize-c2"])
def test_depth_keeps_query_plane_and_position_ids(crop_mode: str) -> None:
    preprocessor = dataclasses.replace(_preprocessor(crop_mode), mrope=True)
    image = np.zeros((24, 40, 4), dtype=np.uint8)
    image[8:12, 14:18, 3] = 255
    baseline = preprocessor(image)
    actual = preprocessor(image, depth=np.full((24, 40), 127, dtype=np.uint8))
    for key in (
        "query_masks",
        "patch_pos_ids",
        "position_ids",
        "images",
        "token_pooling",
    ):
        np.testing.assert_array_equal(getattr(actual, key), getattr(baseline, key))
    assert actual.query_masks.max() > 0
    assert np.all(actual.depth_patches == 127)


@pytest.mark.parametrize("resize", ["siglip", "siglip-dynamic", "dino"])
def test_depth_resize_preserves_discontinuities_and_invalid_codes(resize: str) -> None:
    preprocessor = ImagePreprocessor(resize=resize)
    depth = np.array([[0, 1, 255], [255, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(
        preprocessor.resize_depth_code(depth, (7, 11)), _nearest(depth, 7, 11)
    )


def test_depth_padding_matches_rgb_mask() -> None:
    preprocessor = ImagePreprocessor(resize="default", use_image_mask=True)
    image = np.ones((2, 4, 3), dtype=np.uint8)
    _, mask = preprocessor.resize_image(image, (8, 8), False, np.random.RandomState(0))
    depth = preprocessor.resize_depth_code(np.full((2, 4), 255, dtype=np.uint8), (8, 8))
    np.testing.assert_array_equal(depth > 0, mask)


def test_depth_rejects_disabled_or_misaligned_input() -> None:
    preprocessor = _preprocessor("resize")
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="depth_input is False"):
        dataclasses.replace(preprocessor, depth_input=False)(image, depth=image[..., 0])
    with pytest.raises(ValueError, match="does not match"):
        preprocessor(image, depth=np.zeros((15, 16), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        preprocessor(image, depth=np.zeros((16, 16), dtype=np.float32))
