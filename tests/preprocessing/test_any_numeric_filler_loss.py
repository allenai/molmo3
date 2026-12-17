"""`any_numeric_filler_loss`: masked numeric filler tokens get the `ANY_NUMERIC_TOKEN` target and are
trained with the summed probability of the numeric tokens."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from olmo.nn.cross_entropy_loss import CrossEntropyLossConfig
from olmo.tokenizer import ANY_NUMERIC_TOKEN, build_tokenizer, numeric_token_ids


@pytest.fixture(scope="module")
def tok():
    return build_tokenizer("Qwen/Qwen3-4B")


def test_group_covers_formatted_numbers(tok):
    ids = set(numeric_token_ids(tok).tolist())
    for text in [" -0.4512 0.0080 -0.9999", " 1 2.50", "1 ", " 12.30", "0 45.00 30.00"]:
        assert set(tok.encode(text)) <= ids, text
    for text in [" hfov=", " ; ", "<box3d coords=\"", "cat", "1st"]:
        assert not set(tok.encode(text)) <= ids, text


def _preprocessor(any_numeric):
    from olmo.data.data_formatter import DataFormatter
    from olmo.model_configs import LLMS, VISION_BACKBONES
    from olmo.models.molmo3.molmo3 import Molmo3Config
    from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor
    from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
    from olmo.models.molmo3.connector import ConnectorConfig
    from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
    from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig
    vit = replace(VISION_BACKBONES["siglip2"], image_emb_dim=64, image_num_heads=4,
                  image_num_key_value_heads=4, image_head_dim=16, image_num_layers=12,
                  image_mlp_dim=128, init_path=None)
    llm = replace(LLMS["qwen3_1.7b"], additional_vocab_size=128, d_model=256, n_heads=2,
                  head_dim=128, n_layers=2, mlp_hidden_size=256, init_path=None)
    cfg = Molmo3Config(
        llm=llm, vit=vit, connector=ConnectorConfig(vit_layers=(-3, -9)),
        data_formatter=DataFormatter(max_images=1, system_prompt="demo_or_style_v3",
                                     prompt_templates="uber_model_v2"),
        patch_location=4,
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=4, max_images=1),
            video=VideoPreprocessorConfig(),
            grounding=Molmo3GroundingPreprocessor(
                include_point_number="no_space_id_last", patch_location=4, box3d_format="flag"),
            any_numeric_filler_loss=any_numeric))
    return cfg.build_preprocessor(for_inference=False, is_training=True, max_seq_len=1536)


IMAGE = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
POINTS = np.array([[15.0, 30.0], [40.0, 70.0], [80.0, 20.0]])
EXAMPLES = {
    "normals": dict(style="surface_normal", normals=[(0.1, -0.2, -0.97), None, (-0.5, 0.0, -0.87)],
                    supervise_normal=False),
    "depth": dict(style="3d_pointing", dists=[2.5, -1.0, 11.3], supervise_depth=False),
    "box3d": dict(style="points_as_3d_det", measurable=None),
}


def _run(any_numeric, name):
    example = dict(label="cat", points=POINTS, point_scale=100, clip_points=True, image=IMAGE,
                   **EXAMPLES[name])
    np.random.seed(0)
    return _preprocessor(any_numeric)(example, rng=np.random.RandomState(1))


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_only_masked_numeric_targets_change(name, tok):
    off, on = _run(False, name), _run(True, name)
    assert not (off["target_tokens"] == ANY_NUMERIC_TOKEN).any()
    assert np.array_equal(off["input_tokens"], on["input_tokens"])

    numeric = set(numeric_token_ids(tok).tolist())
    sentinel = on["target_tokens"] == ANY_NUMERIC_TOKEN
    assert sentinel.any()
    # the rest of the example is untouched
    assert np.array_equal(off["target_tokens"][~sentinel], on["target_tokens"][~sentinel])
    assert np.array_equal(off["loss_masks"][~sentinel], on["loss_masks"][~sentinel])
    # sentinels replace exactly the masked tokens that are numeric, which now carry loss
    was_masked = (off["loss_masks"] == 0) & (off["target_tokens"] >= 0)
    in_group = np.isin(off["target_tokens"], list(numeric))
    answer = np.zeros_like(sentinel)
    answer[np.argmax(off["loss_masks"] > 0):] = True  # masked prompt tokens are not fillers
    assert np.array_equal(sentinel, was_masked & in_group & answer)
    assert (on["loss_masks"][sentinel] > 0).all()


def test_masked_text_is_the_filler_values(tok):
    on = _run(True, "normals")
    sentinel = on["target_tokens"] == ANY_NUMERIC_TOKEN
    text = tok.decode(on["input_tokens"][1:][sentinel[:-1]].tolist())
    # points are sorted, so the normals may be reordered
    assert sorted(text.split()) == sorted("0.1000 -0.2000 -0.9700 -0.5000 0.0000 -0.8700".split())


def _loss(any_numeric, response_logits_only, seed=0):
    torch.manual_seed(seed)
    n, voc = 12, 50
    logits = torch.randn(1, n, voc, requires_grad=True)
    labels = torch.randint(0, voc, (1, n))
    labels[0, -1] = -1
    if any_numeric:
        labels[0, 3:6] = ANY_NUMERIC_TOKEN
    loss_masks = torch.ones(1, n)
    loss_masks[0, -1] = 0
    loss_masks[0, 0] = 0.5
    numeric_mask = torch.zeros(voc, dtype=torch.bool)
    numeric_mask[[2, 7, 11, 40]] = True
    fn = CrossEntropyLossConfig(compile=False).build()
    x = logits.view(-1, voc)[(loss_masks > 0).view(-1)] if response_logits_only else logits
    loss, metrics = fn(x, labels, loss_masks, response_logits_only,
                       numeric_mask=numeric_mask if any_numeric else None)
    return loss, metrics, logits, labels, loss_masks, numeric_mask


@pytest.mark.parametrize("response_logits_only", [False, True])
def test_group_loss_is_the_summed_probability(response_logits_only):
    loss, metrics, logits, labels, loss_masks, numeric_mask = _loss(True, response_logits_only)
    lp = logits[0].float().log_softmax(-1)
    expected = 0
    for i in range(labels.shape[1]):
        if loss_masks[0, i] == 0:
            continue
        if labels[0, i] == ANY_NUMERIC_TOKEN:
            term = -lp[i][numeric_mask].logsumexp(-1)
        else:
            term = -lp[i, labels[0, i]]
        expected = expected + loss_masks[0, i] * term
    torch.testing.assert_close(metrics["CrossEntropyLoss"][0], expected)
    loss.backward()
    assert logits.grad[0, 3:6].abs().sum() > 0


@pytest.mark.parametrize("response_logits_only", [False, True])
def test_mask_without_sentinels_is_a_no_op(response_logits_only):
    loss, metrics, logits, labels, loss_masks, numeric_mask = _loss(False, response_logits_only)
    fn = CrossEntropyLossConfig(compile=False).build()
    x = logits.view(-1, 50)[(loss_masks > 0).view(-1)] if response_logits_only else logits
    with_mask, with_metrics = fn(x, labels, loss_masks, response_logits_only, numeric_mask=numeric_mask)
    torch.testing.assert_close(with_mask, loss)
    torch.testing.assert_close(with_metrics["Accuracy"][0], metrics["Accuracy"][0])
