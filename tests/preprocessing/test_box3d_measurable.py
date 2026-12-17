"""molmo3 `box3d_format="flag"`: points-as-3d-boxes carry a measurability flag after the anchor, and
an unmeasurable object emits no center or box."""
import numpy as np
import pytest

from olmo.message import BoundingBoxes3D, Box3D, Points
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor, PointLabel
from olmo.preprocessing.preprocessor_utils import MaskedText

NH = NW = 3
N = NH * NW
SIZE = 300
# sub-cell centres, so they round-trip exactly
P0 = (62.5, 62.5)
P1 = (237.5, 212.5)
P2 = (162.5, 112.5)
PB = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
CB = "<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
K = [[200.0, 0, 150.0], [0, 200.0, 150.0], [0, 0, 1.0]]


def _mm():
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW), token_pooling=np.arange(N).reshape(N, 1),
                 image_size=(SIZE, SIZE), K=K)]


def _fmt(box3d_format="flag", **kwargs):
    return Molmo3GroundingPreprocessor(include_point_number="no_space_id_last", patch_location=4,
                                       box3d_format=box3d_format, **kwargs)


def _fake(points, measurable):
    return Points([(0, *p) for p in points], "cat", None, format_as="box3d", measurable=measurable)


def _text(out):
    return out.tokens.text if isinstance(out.tokens, MaskedText) else out.tokens


def _decode(fmt, out):
    rows = out.other_data["point_labels"]
    return fmt.extract_grounding(_text(out), _mm(), [[r[0], r[1], r[2]] for r in rows[:-1]], []).multi_modal


def test_plain_ignores_measurable():
    np.random.seed(0)
    a = _fmt("plain")(_fake([P0, P1], [True, False]), _mm())
    np.random.seed(0)
    b = _fmt("plain")(_fake([P0, P1], None), _mm())
    assert a.tokens == b.tokens
    assert np.array_equal(a.other_data["point_labels"], b.other_data["point_labels"])


def test_unmeasurable_box_has_no_center():
    out = _fmt()(_fake([P0, P1], [True, False]), _mm())
    text = _text(out)
    assert text.count(CB) == 1
    assert f"{PB}1 {CB}" in text and f"{PB}0 " in text
    rows = out.other_data["point_labels"]
    assert text.count("<|POINT_LOC|>") == len(rows) - 1
    assert list(rows[:, -1]) == [PointLabel.patch, PointLabel.center_patch, PointLabel.patch,
                                 PointLabel.stop_pointing]


def test_flag_is_supervised_and_box_is_masked():
    segments = _fmt()(_fake([P0, P1], [True, False]), _mm()).tokens.segments
    flags = [(t, m) for t, m in segments if t in ("1 ", "0 ")]
    assert flags == [("1 ", False), ("0 ", False)]
    assert sum(m for _, m in segments) == 1  # only the measurable box's params


def test_unknown_measurability_masks_the_flag():
    segments = _fmt()(_fake([P0, P1], None), _mm()).tokens.segments
    assert [(t, m) for t, m in segments if t in ("1 ", "0 ")] == [("1 ", True), ("1 ", True)]


def test_flag_follows_its_point_through_the_sort():
    # P1 sorts after P2, so the flags must reorder with the points
    out = _fmt()(_fake([P1, P2], [False, True]), _mm())
    grounding = _decode(_fmt(), out)[0]
    assert len(grounding.coordinates) == 1
    assert grounding.unmeasurable == [(0, None, *P1)]
    assert grounding.coordinates[0].reference_point_2d == P2


@pytest.mark.parametrize("measurable", [[True, True, True], [False, True, False], [False, False, False]])
def test_round_trip(measurable):
    out = _fmt()(_fake([P0, P1, P2], measurable), _mm())
    grounding = _decode(_fmt(), out)[0]
    assert len(grounding.coordinates) == sum(measurable)
    assert len(grounding.unmeasurable or []) == len(measurable) - sum(measurable)
    assert all(b.center is not None for b in grounding.coordinates)


def test_real_boxes_supervise_a_measurable_flag():
    box = Box3D(mm_ix=0, center=(0.5, 0.2, 3.0), size=(1.0, 1.0, 2.0),
                rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bbox_2d=(150, 150, 220, 200))
    boxes = BoundingBoxes3D([box], label="cat", K=K, format_as="from_jitter")
    segments = _fmt()(boxes, _mm()).tokens.segments
    assert ("1 ", False) in segments
    assert _fmt("plain")(boxes, _mm()).tokens.text.count("1 <|CENTER") == 0


def test_plain_decode_of_flag_text_is_unchanged_behaviour():
    """A plain checkpoint never emits a flag, so the old parser stays the one it uses."""
    text = f'<box3d coords="{PB}{CB}1.10 1.00 2.00 3.00 1 0 0 0 1 0 <|POINT_PATCH|>">cat</box3d>'
    ids = [[0, 0, 10], [4, 0, 10]]
    plain = _fmt("plain").extract_grounding(text, _mm(), ids, []).multi_modal[0]
    flag = _fmt().extract_grounding(text, _mm(), ids, []).multi_modal
    assert len(plain.coordinates) == 1 and plain.unmeasurable is None
    assert flag == []  # no flag after the anchor -> unreadable, dropped



def _preprocessor():
    from dataclasses import replace
    from olmo.data.data_formatter import DataFormatter
    from olmo.model_configs import LLMS, VISION_BACKBONES
    from olmo.models.molmo3.molmo3 import Molmo3Config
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
        data_formatter=DataFormatter(max_images=1, system_prompt="demo_or_style_v3", prompt_templates="uber_model_v2"),
        patch_location=4,
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=4, max_images=1),
            video=VideoPreprocessorConfig(),
            grounding=_fmt()))
    return cfg.build_preprocessor(for_inference=False, is_training=True, max_seq_len=1536)


@pytest.mark.parametrize("measurable", [[True, False], [False, False], None])
def test_points_as_3d_det_preprocesses(measurable):
    """End to end through the data formatter and the real tokenizer: no word piece crosses a
    flag/box boundary, and unmeasurable boxes emit no center."""
    preprocessor = _preprocessor()
    image = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
    example = dict(label="cat", points=np.array([[15.0, 30.0], [40.0, 70.0]]), point_scale=100,
                   clip_points=True, style="points_as_3d_det", image=image, measurable=measurable)
    np.random.seed(0)
    out = preprocessor(example, rng=np.random.RandomState(1))
    n_centers = 2 if measurable is None else sum(measurable)
    assert (out["point_labels"][:, -1] == PointLabel.center_patch).sum() == n_centers
