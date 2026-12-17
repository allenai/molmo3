"""Molmo3 forward with `any_numeric_filler_loss`: the masked normal components are trained as any
numeric token, inside the CE loss."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.tokenizer import ANY_NUMERIC_TOKEN

from .test_dynamic_resolution_molmo3 import small_model_config

EXAMPLE = dict(label="cat", points=[[15, 30], [40, 70]], point_scale=100, clip_points=True,
               normals=[(0.1, -0.2, -0.97), (-0.5, 0.0, -0.87)], supervise_normal=False,
               style="surface_normal")


def _forward(any_numeric):
    config = small_model_config("overlap-and-resize-c2")
    config = replace(config, mm_preprocessor=replace(config.mm_preprocessor,
                                                     any_numeric_filler_loss=any_numeric))
    preprocessor = config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=256)
    image = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
    out = preprocessor(dict(EXAMPLE, image=image), rng=np.random.RandomState(1))
    collator = config.build_collator(preprocessor.get_output_shapes(), pad_mode="to_max",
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
        model_out = model(**batch)
    return model, batch, model_out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA autocast")
def test_forward_trains_the_masked_components():
    _, off_batch, off = _forward(False)
    model, batch, on = _forward(True)
    sentinel = batch["labels"] == ANY_NUMERIC_TOKEN
    # two normals of three components, each 7 tokens (`Ġ-`/`Ġ`, `0`, `.`, 4 digits)
    assert sentinel.sum() == 2 * 3 * 7
    assert sentinel.any() and not (off_batch["labels"] == ANY_NUMERIC_TOKEN).any()
    assert torch.isfinite(on.loss)

    off_ce, off_w = off.metrics["CrossEntropyLoss"]
    on_ce, on_w = on.metrics["CrossEntropyLoss"]
    # the sentinel positions are added to the CE loss and its weight, nothing else changes
    torch.testing.assert_close(on_w - off_w, batch["loss_masks"][sentinel].sum())
    assert on_ce > off_ce

    mask = model._numerics_mask(torch.device("cuda"))
    assert mask.shape[0] == on.logits.shape[-1]
    on.loss.backward()
