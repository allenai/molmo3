"""Model-level wiring for `crop_mode="dynamic"`: config presets, plumbing, and a real forward."""

import pytest
import torch

from olmo.model_configs import VISION_BACKBONES, as_packed
from olmo.nn.flash_attention_api import has_flash_attn_2, has_flash_attn_3, has_flash_attn_4
from olmo.nn.llm import AttentionType

MAX_AREA = 64
POOLING = 2
SIDE = 6  # native grid, so image_num_pos is 36 for siglip

needs_flash = pytest.mark.skipif(
    not (has_flash_attn_2() or has_flash_attn_3() or has_flash_attn_4())
    or not torch.cuda.is_available(),
    reason="packed ViTs are flash-attn only, which needs a GPU")


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

PACKED_PRESETS = ["siglip2_packed", "siglip_packed", "openai_packed", "dinov2_large_336_packed"]


@pytest.mark.parametrize("name", PACKED_PRESETS)
def test_packed_presets_are_consistent(name):
    config = VISION_BACKBONES[name]
    assert config.is_packed
    assert config.attention_type == AttentionType.flash, "packed ViTs are flash-only"
    assert config.resize_mode.endswith("-dynamic")
    assert config.max_patches == POOLING * POOLING * 1408


@pytest.mark.parametrize("packed,base", [
    ("siglip2_packed", "siglip2"), ("siglip_packed", "siglip"),
    ("openai_packed", "openai"), ("dinov2_large_336_packed", "dinov2_large_336")])
def test_packed_presets_reuse_the_base_checkpoint(packed, base):
    """Constraint (i): no repacked `.pt`, so the base backbone's weights stay usable."""
    assert VISION_BACKBONES[packed].init_path == VISION_BACKBONES[base].init_path


def test_non_packed_presets_are_untouched():
    config = VISION_BACKBONES["siglip2"]
    assert not config.is_packed
    assert config.attention_type == AttentionType.sdpa
    assert config.resize_mode == "siglip"


def test_as_packed_tracks_the_pooling_budget():
    # max_patches is the per-image patch budget, which for NxN pooling is N^2 * max_area
    assert as_packed(VISION_BACKBONES["siglip2"], max_area=256, pooling_size=2).max_patches == 1024
    assert as_packed(VISION_BACKBONES["siglip2"], max_area=256, pooling_size=3).max_patches == 2304


# ---------------------------------------------------------------------------
# as_pooling_config: the connector's pooler is not a ViT
# ---------------------------------------------------------------------------

def test_pooling_config_drops_the_packed_requirements():
    """The pooler attends over the patches of one visual token, never over an image.

    It must not inherit the packed backbone's flash-only requirement, since it deliberately runs
    sdpa in fp32. Building a model with a packed ViT fails outright if this is wrong.
    """
    packed = VISION_BACKBONES["siglip2_packed"]
    pooler = packed.as_pooling_config()
    assert not pooler.is_packed
    assert pooler.image_model_type == "siglip"
    assert pooler.attention_type == AttentionType.sdpa
    assert pooler.float32_attention
    # everything else is carried over
    assert pooler.image_emb_dim == packed.image_emb_dim
    assert pooler.image_head_dim == packed.image_head_dim


def test_pooling_config_is_a_noop_for_non_packed_types():
    pooler = VISION_BACKBONES["siglip2"].as_pooling_config()
    assert pooler.image_model_type == "siglip"
    assert pooler.attention_type == AttentionType.sdpa
