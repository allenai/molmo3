"""`crop_mode="dynamic"` on molmo2.

The shared `MolmoVisionBackbone` already had the packed path; what was missing was molmo2 handing it
the grids. That gap was invisible rather than loud: `Molmo2.forward` ends in `**kwargs`, so a batch
carrying `vit_patch_grids` was silently dropped and the fixed-crop code ran on dynamic data. Several
tests here exist specifically to keep that failure mode impossible.

molmo2 also brings machinery the other models do not -- a low-res global crop, an image padding embed,
and video -- none of which has a dynamic counterpart, so each must refuse rather than mis-broadcast.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.data.data_formatter import DataFormatter
from olmo.message import ImageMsg, InterleavedText, PLACEHOLDER, VideoMsg
from olmo.model_configs import DYNAMIC_CAPABLE_MODELS, LLMS, VISION_BACKBONES, as_packed
from olmo.models.molmo2.example_preprocessor import Molmo2PreprocessorConfig
from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.models.molmo2.molmo2 import Molmo2Config
from olmo.nn.flash_attention_api import has_flash_attn_2, has_flash_attn_3, has_flash_attn_4
from olmo.nn.vision_backbone import ImagePaddingEmbed, MolmoVisionBackboneConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig

MAX_AREA = 64
POOLING = 2
SIDE = 6  # native grid, so image_num_pos is 36 for siglip

needs_flash = pytest.mark.skipif(
    not (has_flash_attn_2() or has_flash_attn_3() or has_flash_attn_4())
    or not torch.cuda.is_available(),
    reason="packed ViTs are flash-attn only, which needs a GPU")


def small_model_config(crop_mode="dynamic", padding_embed=None):
    dynamic = crop_mode == "dynamic"
    vit = replace(
        VISION_BACKBONES["siglip2_packed" if dynamic else "siglip2"],
        image_default_input_size=(SIDE * 14, SIDE * 14), image_num_pos=SIDE * SIDE,
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8,
        image_num_layers=3, image_mlp_dim=64, init_path=None, float32_attention=False,
        max_patches=POOLING * POOLING * MAX_AREA)
    llm = replace(
        LLMS["qwen3_1.7b"], additional_vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2,
        head_dim=16, n_layers=2, mlp_hidden_size=128, init_path=None,
        attention_type="sdpa", max_sequence_length=256)
    image = (
        MultiCropConfig(crop_mode="dynamic", min_area=4, max_area=MAX_AREA,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1)
        if dynamic else
        MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=4,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1))
    return Molmo2Config(
        llm=llm,
        vision_backbone=MolmoVisionBackboneConfig(
            vit=vit, vit_layers=[-1, -2], image_padding_embed=padding_embed),
        data_formatter=DataFormatter(max_images=1, system_prompt="style_and_length_v2"),
        mm_preprocessor=Molmo2PreprocessorConfig(
            message_format="qwen3", image=image, video=VideoPreprocessorConfig(),
            grounding=GroundingPreprocessor.build(pointing_format="html-v2")))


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
    outs = [preprocessor(dict(ex, image=rng.randint(64, 192, (h, w, 3)).astype(np.uint8)),
                         rng=np.random.RandomState(1))
            for ex, (h, w) in zip(EXAMPLES, shapes)]
    collator = config.build_collator(spec, pad_mode="to_max", include_metadata=False)
    batch = collator([dict(o) for o in outs])
    batch.pop("n_truncated", None)  # a metric the trainer pops before the forward
    return preprocessor, batch


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

def test_molmo2_is_dynamic_capable():
    """The launch scripts gate on this; molmo2's flag value is `molmo`, not `molmo2`."""
    assert "molmo" in DYNAMIC_CAPABLE_MODELS


def test_resize_factor_is_derived_from_patch_and_pooling_size():
    """molmo2 called `build_preprocessor()` bare, so this silently relied on the default of 2."""
    config = small_model_config("dynamic")
    preprocessor, _ = build_batch(config)
    vit_preprocessor = preprocessor.image_preprocessor.image_preprocessor
    assert vit_preprocessor.resize_factor == config.vision_backbone.vit.image_patch_size * POOLING

    wider = replace(config, mm_preprocessor=replace(
        config.mm_preprocessor,
        image=replace(config.mm_preprocessor.image, pooling_h=3, pooling_w=3)))
    other, _ = build_batch(wider)
    assert other.image_preprocessor.image_preprocessor.resize_factor == 14 * 3


def test_dynamic_batch_has_no_crop_axis_and_carries_grids():
    _, batch = build_batch(small_model_config("dynamic"))
    assert batch["images"].ndim == 3, "dynamic drops the crop axis"
    assert batch["vit_patch_grids"].ndim == 3, "grids are [batch, n_images, 2]"
    assert batch["vit_patch_grids"].shape[0] == batch["images"].shape[0]


def test_multi_crop_batch_keeps_its_crop_axis_and_no_grids():
    _, batch = build_batch(small_model_config("overlap-and-resize-c2"))
    assert batch["images"].ndim == 4
    assert "vit_patch_grids" not in batch


def test_grids_are_an_explicit_forward_parameter():
    """`forward` ends in `**kwargs`, which would swallow them: the batch key gets dropped with no
    error and the fixed-crop path runs on dynamic data. Pin that the parameter is named."""
    import inspect

    from olmo.models.molmo2.molmo2 import Molmo2
    assert "vit_patch_grids" in inspect.signature(Molmo2.forward).parameters


def test_dynamic_grids_track_the_source_aspect_ratio():
    config = small_model_config("dynamic")
    grids = {}
    for shape in [(300, 200), (120, 400), (256, 256)]:
        _, batch = build_batch(config, shapes=(shape, shape))
        grids[shape] = tuple(int(x) for x in batch["vit_patch_grids"][0][0])
    assert len(set(grids.values())) > 1, f"a fixed grid would make this vacuous: {grids}"
    tall, wide = grids[(300, 200)], grids[(120, 400)]
    assert tall[1] / tall[0] < wide[1] / wide[0]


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
    config = replace(config, vision_backbone=replace(
        config.vision_backbone, vit=replace(
            config.vision_backbone.vit, image_model_type="siglip", attention_type="sdpa")))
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
    out.logits.float().pow(2).mean().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert grads
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert any(n.startswith("vision_backbone.") for n in grads), "gradients must reach the ViT"


@needs_flash
def test_dynamic_forward_is_unaffected_by_the_other_images_in_the_batch():
    """`cu_seqlens` is built per image; were it per batch row, a row's features would depend on
    whatever else happened to be packed with it."""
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

    assert torch.equal(encode([first, second])[0], encode([first, third])[0])


# ---------------------------------------------------------------------------
# The molmo2-only features that have no dynamic counterpart
# ---------------------------------------------------------------------------

@needs_flash
def test_low_res_pooling_is_refused_under_dynamic():
    """The second pooling is the low-res GLOBAL crop, which dynamic does not produce."""
    config = small_model_config("dynamic")
    torch.manual_seed(0)
    model = config.build_model(device=None)
    with pytest.raises(AssertionError, match="global-crop feature"):
        model(input_ids=torch.zeros(1, 8, dtype=torch.long),
              images=torch.zeros(1, 16, 14 * 14 * 3),
              vit_patch_grids=torch.tensor([[[4, 4]]]),
              token_pooling=torch.zeros(1, 4, 4, dtype=torch.long),
              low_res_token_pooling=torch.zeros(1, 4, 4, dtype=torch.long))


@needs_flash
def test_image_padding_embed_is_refused_under_dynamic():
    """`add_image_padding_embed` broadcasts over the crop axis, which dynamic drops -- without a
    guard the pad embedding is added to the wrong axis, silently."""
    config = small_model_config("dynamic", padding_embed=ImagePaddingEmbed.pad_and_partial_pad)
    _, batch = build_batch(config)
    torch.manual_seed(0)
    model = config.build_model(device=None).cuda()
    batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
    with pytest.raises(AssertionError, match="image_padding_embed needs the crop axis"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**batch)


def test_video_is_refused_under_dynamic():
    config = small_model_config("dynamic")
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    assert preprocessor.dynamic_images
    message = InterleavedText(PLACEHOLDER, [VideoMsg("no-such-video.mp4")])
    with pytest.raises(NotImplementedError, match="does not support video"):
        preprocessor.tokenize_message(message, np.random.RandomState(0), [])


def test_dynamic_spec_skips_video_and_still_bounds_tokens():
    """Dynamic and the fixed-resolution video preprocessor cannot share the `images` layout, so the
    video spec is dropped -- `tokens` then has to come from the image spec instead."""
    config = small_model_config("dynamic")
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    spec = preprocessor.get_output_shapes()
    assert "tokens" in spec
    assert "vit_patch_grids" in spec
    assert len(spec["images"].shape) == 2, "dynamic image spec has no crop axis"


def test_multi_crop_spec_is_unchanged():
    config = small_model_config("overlap-and-resize-c2")
    preprocessor = config.build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=256)
    spec = preprocessor.get_output_shapes()
    assert "vit_patch_grids" not in spec
    assert len(spec["images"].shape) == 3, "multi-crop keeps its crop axis"
