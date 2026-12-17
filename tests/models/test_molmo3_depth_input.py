"""Depth input preserves RGB behavior and adds a trainable path to the language model."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.message import ImageMsg
from olmo.nn.llm import AttentionType

from .test_dynamic_resolution_molmo3 import small_model_config


def _config(enabled: bool = True, crop_mode: str = "overlap-and-resize-c2"):
    config = small_model_config(crop_mode)
    if crop_mode != "dynamic":
        config.vit.attention_type = AttentionType.sdpa
    return replace(config, depth_input=enabled)


def _example(with_depth: bool = True) -> dict:
    image = np.full((84, 84, 3), 128, dtype=np.uint8)
    if with_depth:
        image = ImageMsg(image, depth=np.full((84, 84), 128, dtype=np.uint8))
    return dict(question="What is this?", answer="light", style="vqa2", image=image)


def _batch(config, with_depth: bool = True) -> dict:
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256
    )
    example = preprocessor(_example(with_depth), rng=np.random.RandomState(0))
    collator = config.build_collator(
        preprocessor.get_output_shapes(), pad_mode=None, include_metadata=False
    )
    batch = collator([example])
    batch.pop("n_truncated", None)
    return batch


def test_depth_is_opt_in_and_gets_its_own_connector_parameter() -> None:
    off = _config(False).build_model(device=None)
    on = _config().build_model(device=None)
    assert off.depth_embed is None
    on.reset_parameters()
    patch_pixels = on.config.vit.image_patch_size**2
    feature_dim = on.config.vit.image_emb_dim * len(on.config.connector.vit_layers)
    assert on.depth_embed.weight.shape == (feature_dim, 2 * patch_pixels)
    assert on.depth_embed.bias is None
    assert torch.count_nonzero(on.depth_embed.weight) == 0
    groups = on.get_parameter_groups()
    assert (
        sum(p is on.depth_embed.weight for params in groups.values() for p in params)
        == 1
    )
    assert any(p is on.depth_embed.weight for p in groups["connector"])
    assert on.depth_embed not in list(on.get_pointing_modules())


@pytest.mark.parametrize("crop_mode", ["overlap-and-resize-c2", "dynamic"])
def test_depth_flag_reaches_preprocessor_and_rgb_images_get_aligned_zeros(
    crop_mode: str,
) -> None:
    config = _config(crop_mode=crop_mode)
    assert config.mm_preprocessor.image.depth_input is False
    for has_depth in (False, True):
        batch = _batch(config, has_depth)
        assert batch["depth_patches"].dtype == torch.uint8
        assert batch["depth_patches"].shape[:-1] == batch["images"].shape[:-1]
        expected = 128 if has_depth else 0
        assert torch.all(batch["depth_patches"] == expected)
    assert "depth_patches" not in _batch(_config(False), False)


def test_zero_init_rgb_noop_and_nonzero_depth_gradient() -> None:
    torch.manual_seed(0)
    off = _config(False).build_model(device=None)
    off.reset_parameters()
    on = _config().build_model(device=None)
    on.reset_parameters()
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert missing == ["depth_embed.weight"]
    assert not unexpected
    off.eval()
    on.eval()
    depth_batch = _batch(_config())
    rgb_batch = {k: v for k, v in depth_batch.items() if k != "depth_patches"}
    with torch.no_grad():
        baseline = off(**rgb_batch).logits
        assert torch.equal(baseline, on(**depth_batch).logits)

    on(**depth_batch).logits[..., :16].float().square().mean().backward()
    assert on.depth_embed.weight.grad is not None
    assert torch.isfinite(on.depth_embed.weight.grad).all()
    assert torch.count_nonzero(on.depth_embed.weight.grad) > 0
    with torch.no_grad():
        on.depth_embed.weight.normal_(0, 0.02)
        assert not torch.equal(baseline, on(**depth_batch).logits)
        missing_depth_batch = dict(depth_batch)
        missing_depth_batch["depth_patches"] = torch.zeros_like(
            depth_batch["depth_patches"]
        )
        assert torch.equal(baseline, on(**missing_depth_batch).logits)


def test_depth_forward_rejects_incompatible_shapes_and_disabled_flag() -> None:
    batch = _batch(_config())
    off = _config(False).build_model(device=None)
    with pytest.raises(ValueError, match="depth_input"):
        off(**batch)
    on = _config().build_model(device=None)
    batch["depth_patches"] = batch["depth_patches"][:, :0]
    with pytest.raises(ValueError, match="crop/patch layout"):
        on(**batch)
