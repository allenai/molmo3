"""A `<seg>` answer in an earlier turn with response_weight=0 gets no grounding loss, even with
`segmentation_stop_unweighted` and an unweighted region loss"""
from dataclasses import replace

import numpy as np
import pytest
import torch
from pycocotools import mask as mask_utils

from olmo.message import PLACEHOLDER, InterleavedText, Segmentation

from .test_dynamic_segmentation import config as seg_model_config

H, W = 300, 200


def _seg_answer(n_masks):
    masks = []
    for i in range(n_masks):
        m = np.zeros((H, W), dtype=np.uint8)
        m[40 + 100 * i:100 + 100 * i, 30:120] = 1
        masks.append(mask_utils.encode(np.asfortranarray(m)))
    return InterleavedText(text=PLACEHOLDER, multi_modal=[Segmentation(masks=masks, label="cat")])


def _forward(response_weight, n_masks, weighted_region_loss, stop_unweighted):
    config = seg_model_config("overlap-and-resize-c2")
    grounding = replace(config.mm_preprocessor.grounding, segmentation_stop_unweighted=stop_unweighted,
                        zero_entities_as_empty_list=True)
    config = replace(config, weighted_region_loss=weighted_region_loss,
                     mm_preprocessor=replace(config.mm_preprocessor, grounding=grounding))
    preprocessor = config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=4096)
    image = np.random.RandomState(0).randint(64, 192, (H, W, 3)).astype(np.uint8)
    prior = dict(label="cat", style="segmentation", question="Segment the cat", point_scale=100,
                 points=np.zeros([0, 2], dtype=np.float32), response=_seg_answer(n_masks),
                 response_weight=response_weight)
    ex = dict(question="What is this?", answer="light", style="vqa2", image=image, prior_turns=[prior])
    out = preprocessor(ex, rng=np.random.RandomState(1))
    collator = config.build_collator(preprocessor.get_output_shapes(), pad_mode=None,
                                     include_metadata=False)
    batch = collator([dict(out)])
    batch.pop("n_truncated", None)
    torch.manual_seed(0)
    model = config.build_model(device=None)
    model.reset_parameters()
    model = model.cuda().train()
    model.warmup_cache(torch.device("cuda"))
    batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**batch).metrics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA autocast")
@pytest.mark.parametrize("weighted_region_loss,stop_unweighted", [(False, True), (True, False)])
@pytest.mark.parametrize("n_masks", [0, 2])
def test_zero_weight_seg_turn_has_no_grounding_loss(weighted_region_loss, stop_unweighted, n_masks):
    metrics = _forward(0, n_masks, weighted_region_loss, stop_unweighted)
    assert metrics["patch_loss"][0].item() == 0
    assert metrics["patch_loss"][1].item() == 0
    assert metrics["region_patch_loss"][0].item() == 0

    metrics = _forward(1, n_masks, weighted_region_loss, stop_unweighted)
    assert metrics["patch_loss"][0].item() > 0
    if n_masks:
        assert metrics["region_patch_loss"][0].item() > 0
