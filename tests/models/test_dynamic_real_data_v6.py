"""Real v6 depth data through `crop_mode="dynamic"` (molmo3, plus a molmo2 check).

The other dynamic tests use synthetic images at hand-picked aspect ratios. This one runs the actual
v6 3d_pointing / point_to_depth arrow through the real preprocessor, which is where the two things
this work added meet: a per-image patch grid, and depth groundings whose points have to keep pointing
at the right patch once that grid stops being fixed.

Skipped when the v6 arrow cache is absent.
"""
from dataclasses import replace

import numpy as np
import pytest

from olmo.data.data_formatter import DataFormatter
from olmo.model_configs import VISION_BACKBONES
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor
from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
from olmo.models.molmo3.connector import ConnectorConfig
from olmo.nn.llm import LlmConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig

MAX_AREA = 256
POOLING = 2
# An image is bounded at `2 + max_area * 2` tokens (the degenerate one-block-wide column, doubled by
# column tokens), which the launch scripts require to fit inside the sequence. Leave the same room
# again for the prompt and answer, so truncation never has to cut into the image.
SEQ_LEN = 2 * (2 + MAX_AREA * 2)
# The fixed-crop comparison needs far more room: 6 tiles plus a global crop is ~400 visual tokens
# before any text, and its bound is not a function of MAX_AREA at all.
FIXED_SEQ_LEN = 4096

DATASETS = [
    "academic_3dpoints_nyu_depth_v2_v6",
    "academic_point_to_depth_nyu_depth_v2_v6",
]


def load(name, split="train"):
    from olmo.data.get_dataset import get_dataset_by_name
    try:
        return get_dataset_by_name(name, split)
    except Exception as e:  # missing arrow cache, missing images on disk, ...
        pytest.skip(f"{name} unavailable: {type(e).__name__}: {e}")


def molmo2_config(max_area=MAX_AREA):
    """The same dynamic setup for molmo2, whose vision path goes through MolmoVisionBackbone."""
    from dataclasses import replace as _replace
    from olmo.model_configs import LLMS, as_packed
    from olmo.models.molmo2.example_preprocessor import Molmo2PreprocessorConfig
    from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
    from olmo.models.molmo2.molmo2 import Molmo2Config
    from olmo.nn.vision_backbone import MolmoVisionBackboneConfig
    vit = as_packed(VISION_BACKBONES["siglip2"], max_area=max_area, pooling_size=POOLING)
    vit = _replace(vit, image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4,
                   image_head_dim=8, image_num_layers=12, image_mlp_dim=64, init_path=None,
                   max_patches=POOLING * POOLING * max_area)
    llm = _replace(LLMS["qwen3_1.7b"], additional_vocab_size=128, d_model=64, n_heads=4,
                   n_kv_heads=2, head_dim=16, n_layers=2, mlp_hidden_size=128, init_path=None,
                   attention_type="sdpa", max_sequence_length=SEQ_LEN)
    return Molmo2Config(
        llm=llm,
        vision_backbone=MolmoVisionBackboneConfig(vit=vit, vit_layers=[-3, -9]),
        data_formatter=DataFormatter(max_images=1, system_prompt="style_and_length_v2"),
        mm_preprocessor=Molmo2PreprocessorConfig(
            message_format="qwen3", video=VideoPreprocessorConfig(),
            grounding=GroundingPreprocessor.build(pointing_format="html-v2"),
            image=MultiCropConfig(crop_mode="dynamic", min_area=4, max_area=max_area,
                                  pooling_w=POOLING, pooling_h=POOLING, max_images=1)))


@pytest.mark.parametrize("name", DATASETS)
def test_v6_examples_preprocess_under_dynamic_molmo2(name):
    """molmo2 reaches the packed ViT through MolmoVisionBackbone rather than inline, so its own
    grid plumbing needs the same real-data check."""
    dataset = load(name)
    preprocessor = molmo2_config().build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=SEQ_LEN)
    for i in range(min(8, len(dataset))):
        out = preprocessor(dataset.get(i, np.random.RandomState(i)), rng=np.random.RandomState(i))
        assert out["images"].ndim == 2, "dynamic drops the crop axis"
        grid_h, grid_w = out["vit_patch_grids"][0]
        assert grid_h * grid_w == out["images"].shape[0]
        assert out["token_pooling"].max() < out["images"].shape[0]


def config(crop_mode="dynamic", max_area=MAX_AREA):
    dynamic = crop_mode == "dynamic"
    seq_len = SEQ_LEN if dynamic else FIXED_SEQ_LEN
    vit = replace(
        VISION_BACKBONES["siglip2_packed" if dynamic else "siglip2"],
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8,
        image_num_layers=2, image_mlp_dim=64, init_path=None,
        max_patches=POOLING * POOLING * max_area)
    llm = LlmConfig(
        d_model=64, n_heads=4, head_dim=16, n_layers=2, mlp_hidden_size=128,
        max_sequence_length=seq_len, init_path=None, attention_type="sdpa", rope=True,
        vocab_size=152064, embedding_size=152064, additional_vocab_size=128)
    llm.tokenizer.identifier = "Qwen/Qwen3-4B"
    image = (
        MultiCropConfig(crop_mode="dynamic", min_area=4, max_area=max_area,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1)
        if dynamic else
        MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=6,
                        pooling_w=POOLING, pooling_h=POOLING, max_images=1))
    return Molmo3Config(
        llm=llm, vit=vit, connector=ConnectorConfig(vit_layers=(-1, -2)),
        data_formatter=DataFormatter(max_images=1),
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=image, grounding=Molmo3GroundingPreprocessor()),
        patch_location=3)


def run(name, n=8, crop_mode="dynamic"):
    """Preprocess the first `n` examples, returning the preprocessor and the outputs."""
    dataset = load(name)
    cfg = config(crop_mode)
    preprocessor = cfg.build_preprocessor(
        for_inference=False, is_training=True,
        max_seq_len=SEQ_LEN if crop_mode == "dynamic" else FIXED_SEQ_LEN)
    outs = []
    for i in range(min(n, len(dataset))):
        example = dataset.get(i, np.random.RandomState(i))
        outs.append(preprocessor(example, rng=np.random.RandomState(i)))
    return preprocessor, cfg, outs


@pytest.mark.parametrize("name", DATASETS)
def test_v6_examples_preprocess_under_dynamic(name):
    preprocessor, cfg, outs = run(name)
    assert outs, "no examples preprocessed"
    for out in outs:
        assert out["images"].ndim == 2, "dynamic drops the crop axis: [n_patches, patch_dim]"
        grids = out["vit_patch_grids"]
        assert grids.shape == (1, 2), f"one grid per image, got {grids.shape}"
        grid_h, grid_w = grids[0]
        assert grid_h * grid_w == out["images"].shape[0], \
            "the grid must account for every patch row"
        assert out["position_ids"].ndim == 1, "mRoPE is off here"
        assert len(out["input_tokens"]) == len(out["target_tokens"]) == len(out["loss_masks"])
        assert out["loss_masks"].sum() > 0, "nothing to learn from"


# Each v6 dataset is internally one resolution, but they differ a lot from each other, which is
# where a per-image grid earns its keep. (width, height) as stored on disk.
MIXED = [
    ("academic_3dpoints_nyu_depth_v2_v6", "train", (561, 427)),
    ("academic_3dpoints_diode_v6", "train", (1024, 768)),
    ("academic_3dpoints_stereo4d_v6", "train", (512, 512)),
    ("academic_3dpoints_egoexo4d_exo_v6", "train", (796, 448)),
    ("academic_3dpoints_eth3d_v6", "validation", (6048, 4032)),
]


def test_v6_grids_track_each_datasets_native_aspect_ratio():
    """The point of the mode: a square source gets a square grid, a wide one a wide grid, instead of
    every image being forced through the same crop layout."""
    grids = {}
    for name, split, (img_w, img_h) in MIXED:
        dataset = load(name, split)
        cfg = config("dynamic")
        # The eval-only splits carry a prompt but no answer, so they have to be built for inference
        inference = split != "train"
        preprocessor = cfg.build_preprocessor(
            for_inference=inference, is_training=not inference, max_seq_len=SEQ_LEN)
        out = preprocessor(dataset.get(0, np.random.RandomState(0)), rng=np.random.RandomState(0))
        grid_h, grid_w = (int(x) for x in out["vit_patch_grids"][0])
        grids[name] = (grid_h, grid_w)
        # The crop preserves the aspect ratio up to the rounding needed to land on whole pooling
        # windows, which is coarse for small grids -- hence the loose tolerance.
        assert abs((grid_w / grid_h) - (img_w / img_h)) < 0.35, \
            f"{name}: {img_w}x{img_h} became a {grid_h}x{grid_w} grid"

    if len(grids) < 2:
        pytest.skip("not enough v6 datasets available to compare")
    assert len(set(grids.values())) > 1, \
        f"every dataset produced the same grid, so dynamic is behaving like a fixed crop: {grids}"
    # A square source must not come out wider than a 16:9 one
    if "academic_3dpoints_stereo4d_v6" in grids and "academic_3dpoints_egoexo4d_exo_v6" in grids:
        square_h, square_w = grids["academic_3dpoints_stereo4d_v6"]
        wide_h, wide_w = grids["academic_3dpoints_egoexo4d_exo_v6"]
        assert square_w / square_h < wide_w / wide_h


@pytest.mark.parametrize("name", DATASETS)
def test_v6_grid_shape_matches_the_patch_count(name):
    _, _, outs = run(name, n=16)
    for out in outs:
        grid_h, grid_w = out["vit_patch_grids"][0]
        assert grid_h * grid_w == out["images"].shape[0]


@pytest.mark.parametrize("name", DATASETS)
def test_v6_token_budget_is_respected(name):
    _, cfg, outs = run(name, n=16)
    budget = cfg.mm_preprocessor.image.max_area
    for out in outs:
        grid_h, grid_w = out["vit_patch_grids"][0]
        pooled = (grid_h // POOLING) * (grid_w // POOLING)
        assert pooled <= budget, f"{pooled} pooled tokens exceeds --max_area {budget}"
        assert out["images"].shape[0] <= cfg.vit.max_patches, \
            "patch count must stay inside the ViT's max_patches"


@pytest.mark.parametrize("name", DATASETS)
def test_v6_pooling_indices_stay_inside_this_image(name):
    """With no crop axis, `token_pooling` indexes the patch axis absolutely, so an off-by-one here
    would silently read another image's patches once examples are packed."""
    _, _, outs = run(name, n=16)
    for out in outs:
        pooling = out["token_pooling"]
        assert pooling.max() < out["images"].shape[0]
        assert (pooling >= -1).all(), "padding is -1"


@pytest.mark.parametrize("name", DATASETS)
def test_v6_structured_points_land_on_real_patches(name):
    """These datasets always emit a grounding, which the point-token models render as patch tokens,
    so their ids must address the per-image grid rather than a fixed one."""
    _, _, outs = run(name, n=16)
    seen_labels = 0
    for out in outs:
        if "point_labels" not in out or len(out["point_labels"]) == 0:
            continue
        seen_labels += 1
        labels = out["point_labels"]
        assert labels.shape[1] == 6, f"expected 6 columns, got {labels.shape}"
        n_pooled_tokens = out["token_pooling"].shape[0]
        patch_ids = labels[:, 0]
        real = patch_ids >= 0
        assert (patch_ids[real] < n_pooled_tokens).all(), \
            f"patch id {patch_ids[real].max()} outside this image's {n_pooled_tokens} visual tokens"
    if seen_labels == 0:
        pytest.skip("no example in this sample carried point labels")


@pytest.mark.parametrize("name", DATASETS)
def test_v6_also_preprocesses_under_the_fixed_crop_mode(name):
    """The regression guard: the multi-crop path must keep working on the same data."""
    _, _, outs = run(name, n=4, crop_mode="overlap-and-resize-c2")
    for out in outs:
        assert out["images"].ndim == 3, "multi-crop keeps its crop axis"
        assert "vit_patch_grids" not in out
