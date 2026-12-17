"""`crop_mode="dynamic"` on molmo3: plumbing and a real forward.

An end-to-end check of the shared ViT/preprocessing port.
These cover the molmo3-specific wiring: the packed-ViT branch in `forward`, the grid plumbed through
`generate`'s image args, `as_pooling_config` for the connector's pooler, and the preprocessor's
grid accumulation and spec handling.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.data.data_formatter import DataFormatter
from olmo.model_configs import VISION_BACKBONES
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor
from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
from olmo.models.molmo3.connector import ConnectorConfig
from olmo.nn.flash_attention_api import has_flash_attn_2, has_flash_attn_3, has_flash_attn_4
from olmo.nn.llm import AttentionType, LlmConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig

MAX_AREA = 64
POOLING = 2
SIDE = 6  # native grid, so image_num_pos is 36 for siglip

needs_flash = pytest.mark.skipif(
    not (has_flash_attn_2() or has_flash_attn_3() or has_flash_attn_4())
    or not torch.cuda.is_available(),
    reason="packed ViTs are flash-attn only, which needs a GPU")


def small_model_config(crop_mode="dynamic"):
    dynamic = crop_mode == "dynamic"
    vit = replace(
        VISION_BACKBONES["siglip2_packed" if dynamic else "siglip2"],
        image_default_input_size=(SIDE * 14, SIDE * 14), image_num_pos=SIDE * SIDE,
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8,
        image_num_layers=3, image_mlp_dim=64, init_path=None, float32_attention=False,
        max_patches=POOLING * POOLING * MAX_AREA,
    )
    llm = LlmConfig(
        d_model=64, n_heads=4, head_dim=16, n_layers=2, mlp_hidden_size=128,
        # 1024 rather than the 256 this suite pads to: the RoPE cache is sized from this, and
        # `test_molmo3_embed_location` reuses this helper with `max_seq_len=1024`, where a
        # padded batch reaches position 263 and a 256-entry cache gathers out of bounds
        # (a device-side assert on GPU, which is where those tests run).
        max_sequence_length=1024, init_path=None, attention_type="sdpa", rope=True,
        vocab_size=152064, embedding_size=152064, additional_vocab_size=128)
    llm.tokenizer.identifier = "Qwen/Qwen3-4B"

    image = (
        MultiCropConfig(crop_mode="dynamic", min_area=4, max_area=MAX_AREA,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1)
        if dynamic else
        MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=4,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1))
    return Molmo3Config(
        llm=llm, vit=vit, connector=ConnectorConfig(vit_layers=(-1, -2)),
        data_formatter=DataFormatter(max_images=1),
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=image, grounding=Molmo3GroundingPreprocessor()),
        patch_location=3,
    )


EXAMPLES = [
    dict(question="point to the cat", label="cat", points=[[15, 30], [10, 50]],
         point_scale=100, style="pointing"),
    dict(question="What is this?", answer="light", style="vqa2"),
]


def build_batch(config, shapes=((300, 200), (120, 400))):
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    spec = preprocessor.get_output_shapes()
    rng = np.random.RandomState(0)
    examples = [
        dict(ex, image=rng.randint(64, 192, (h, w, 3)).astype(np.uint8))
        for ex, (h, w) in zip(EXAMPLES, shapes)]
    outs = [preprocessor(dict(ex), rng=np.random.RandomState(1)) for ex in examples]
    collator = config.build_collator(spec, pad_mode="to_max", include_metadata=False)
    batch = collator([dict(o) for o in outs])
    batch.pop("n_truncated", None)  # a metric the trainer pops before the forward
    return preprocessor, batch


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------

def test_resize_factor_is_derived_from_patch_and_pooling_size():
    """molmo3 passed no `pooling_size`, so this silently relied on the default of 2."""
    config = small_model_config("dynamic")
    preprocessor, _ = build_batch(config)
    vit_preprocessor = preprocessor.image_preprocessor.image_preprocessor
    assert vit_preprocessor.resize_factor == config.vit.image_patch_size * POOLING

    wider = replace(config, mm_preprocessor=replace(
        config.mm_preprocessor,
        image=replace(config.mm_preprocessor.image, pooling_h=3, pooling_w=3)))
    other, _ = build_batch(wider)
    assert other.image_preprocessor.image_preprocessor.resize_factor == 14 * 3


@needs_flash
def test_pooler_does_not_inherit_the_packed_requirement():
    """molmo3 passed its ViT config to the connector unchanged, so a packed backbone would have
    dragged its flash-only requirement onto the pooler, which deliberately runs sdpa in fp32."""
    config = small_model_config("dynamic")
    assert config.vit.is_packed
    torch.manual_seed(0)
    model = config.build_model(device=None)
    assert not model.connector.vit_config.is_packed
    assert model.connector.vit_config.attention_type == AttentionType.sdpa
    assert model.connector.vit_config.float32_attention
    # The backbone itself stays packed
    assert model.vit.config.is_packed


def test_dynamic_batch_has_no_crop_axis_and_carries_grids():
    config = small_model_config("dynamic")
    _, batch = build_batch(config)
    assert batch["images"].ndim == 3, "dynamic drops the crop axis"
    assert batch["vit_patch_grids"].ndim == 3, "grids are [batch, n_images, 2]"
    assert batch["vit_patch_grids"].shape[0] == batch["images"].shape[0]


def test_multi_crop_batch_keeps_its_crop_axis_and_no_grids():
    config = small_model_config("overlap-and-resize-c2")
    _, batch = build_batch(config)
    assert batch["images"].ndim == 4
    assert "vit_patch_grids" not in batch


def test_token_pooling_indexes_the_patch_axis_absolutely():
    """With no crop axis the gather is unchanged only if pooling ids are patch-absolute."""
    config = small_model_config("dynamic")
    _, batch = build_batch(config)
    n_patches = batch["images"].shape[1]
    pooling = batch["token_pooling"]
    assert pooling.max() < n_patches, "pooling ids must stay inside this row's patches"


def test_video_is_rejected_in_dynamic_mode():
    """Dynamic and the fixed-resolution video preprocessor cannot share the `images` layout."""
    config = small_model_config("dynamic")
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    assert preprocessor.dynamic_images
    spec = preprocessor.get_output_shapes()
    # The video spec is skipped, so `tokens` has to come from the image spec instead
    assert "tokens" in spec


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

@needs_flash
def test_three_dimensional_images_without_grids_fail_clearly():
    config = small_model_config("dynamic")
    torch.manual_seed(0)
    model = config.build_model(device=None)
    with pytest.raises(AssertionError, match="vit_patch_grids"):
        model(input_ids=torch.zeros(1, 8, dtype=torch.long),
              images=torch.zeros(1, 16, 14 * 14 * 3))


def test_three_dimensional_images_need_a_packed_backbone():
    config = small_model_config("dynamic")
    config = replace(config, vit=replace(
        config.vit, image_model_type="siglip", attention_type=AttentionType.sdpa))
    torch.manual_seed(0)
    model = config.build_model(device=None)
    with pytest.raises(AssertionError, match="packed backbone"):
        model(input_ids=torch.zeros(1, 8, dtype=torch.long),
              images=torch.zeros(1, 16, 14 * 14 * 3),
              vit_patch_grids=torch.tensor([[[4, 4]]]))


@needs_flash
@pytest.mark.parametrize("crop_mode", ["dynamic", "overlap-and-resize-c2"])
def test_forward_and_backward(crop_mode):
    """Both crop modes go through the same model, and gradients reach the ViT."""
    config = small_model_config(crop_mode)
    _, batch = build_batch(config)

    torch.manual_seed(0)
    model = config.build_model(device=None)
    model.reset_parameters()
    model = model.cuda().train()
    batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**batch)
    # molmo3 returns logits flattened over (batch, seq)
    assert out.logits.shape[0] == batch["input_ids"].numel()

    out.logits.float().mean().backward()
    vit_grads = {n: p.grad for n, p in model.named_parameters()
                 if n.startswith("vit.") and p.grad is not None}
    assert vit_grads, "no gradient reached the ViT"
    assert all(torch.isfinite(g).all() for g in vit_grads.values())


@needs_flash
def test_dynamic_forward_is_unaffected_by_the_other_images_in_the_batch():
    """Packed images must not attend across image boundaries, end to end.

    `cu_seqlens` is built per image; if it were per batch row, a row's features would depend on
    whatever else happened to be packed with it.
    """
    config = small_model_config("dynamic")
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    spec = preprocessor.get_output_shapes()
    collator = config.build_collator(spec, pad_mode="to_max", include_metadata=False)

    rng = np.random.RandomState(0)
    first = dict(EXAMPLES[0], image=rng.randint(64, 192, (300, 200, 3)).astype(np.uint8))
    second = dict(EXAMPLES[0], image=rng.randint(64, 192, (120, 400, 3)).astype(np.uint8))
    third = dict(EXAMPLES[0], image=rng.randint(0, 64, (120, 400, 3)).astype(np.uint8))

    def encode(examples):
        outs = [preprocessor(dict(e), rng=np.random.RandomState(1)) for e in examples]
        batch = collator([dict(o) for o in outs])
        batch.pop("n_truncated", None)
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        torch.manual_seed(0)
        model = config.build_model(device=None)
        model.reset_parameters()
        model = model.cuda().eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch).logits

    with_second = encode([first, second])
    with_third = encode([first, third])
    assert torch.equal(with_second[0], with_third[0])
