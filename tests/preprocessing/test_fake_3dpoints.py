"""2d pointing rendered in the 3d_pointing format with an unsupervised distance.

The point and its measurability flag are supervised; only the distance VALUE is masked. So an
unmeasurable point, which renders as the flag alone, has nothing masked at all and its example is
byte-for-byte a normal one.

All three models return `MaskedText` for their preprocessor to encode, but they render the point
differently, so each is checked separately against the plain render it must reproduce.
"""
from dataclasses import replace

import numpy as np
import pytest

from olmo.data.data_formatter import DataFormatter
from olmo.message import Points3D
from olmo.model_configs import LLMS, VISION_BACKBONES
from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.preprocessor_utils import MaskedText, encode_masked_text
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig
from olmo.tokenizer import build_tokenizer

PLACEMENTS = ["no_space", "no_space_id_last", "space_id_last", "with_space"]
SCALES = ["m", "log", "cm"]

# (name, distances): a negative distance is unmeasurable, so it renders as the flag with no value
CASES = {
    "all_measurable": [5.2, 3.0],
    "mixed": [5.2, -1.0],
    "all_unmeasurable": [-1.0, -1.0],
}


@pytest.fixture(scope="module")
def tok():
    return build_tokenizer("Qwen/Qwen3-4B")


def expected_masked_text(fmt, dists):
    """The distance values, in render order, as they appear in the masked spans.

    molmo2 scales and formats in two steps; the point-token models fold both into `_encode_dist`.
    """
    if hasattr(fmt, "_encode_dist"):
        encode = fmt._encode_dist
    else:
        encode = lambda d: fmt._dist_format() % fmt._scale_dist(d)
    return "".join(f" {encode(d)}" for d in dists if d >= 0)


# ---------------------------------------------------------------------------
# molmo2 (plain text coordinates)
# ---------------------------------------------------------------------------

def _molmo2_mm(n=2):
    return [dict(image_size=(100, 100)) for _ in range(n)]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("case", list(CASES))
def test_molmo2_masked_render_matches_the_supervised_one(scale, case, tok):
    fmt = GroundingPreprocessor.build("html-v2", dist_scale=scale)
    coords = [(0, 50.0, 40.0, CASES[case][0]), (0, 60.0, 30.0, CASES[case][1])]
    supervised = fmt(Points3D(coords, "chair", 100.0), _molmo2_mm())
    out = fmt(Points3D(coords, "chair", 100.0, supervise_depth=False), _molmo2_mm())

    if case == "all_unmeasurable":
        # Nothing to mask, so the plain string is returned unchanged
        assert out == supervised
        return
    assert isinstance(out, MaskedText)
    assert out.text == supervised, "the masked render must reproduce the supervised text exactly"
    enc = encode_masked_text(out, tok)
    assert np.array_equal(enc.tokens, np.asarray(tok.encode(supervised), dtype=np.int64))
    masked = enc.other_data["null_labels"]
    assert tok.decode(enc.tokens[masked].tolist()) == expected_masked_text(fmt, CASES[case])


def test_molmo2_multi_image_masks_only_the_values(tok):
    fmt = GroundingPreprocessor.build("html-v2", dist_scale="m")
    coords = [(0, 50.0, 40.0, 5.2), (1, 10.0, 10.0, -1.0)]
    out = fmt(Points3D(coords, "chair", 100.0, supervise_depth=False), _molmo2_mm())
    enc = encode_masked_text(out, tok)
    assert tok.decode(enc.tokens[enc.other_data["null_labels"]].tolist()) == " 5.20"


def test_molmo2_empty_points_stay_plain():
    fmt = GroundingPreprocessor.build("html-v2", dist_scale="m")
    out = fmt(Points3D([], "chair", 100.0, supervise_depth=False), _molmo2_mm())
    assert out == fmt(Points3D([], "chair", 100.0), _molmo2_mm())


# ---------------------------------------------------------------------------
# molmo3 (placeholder triple + text distance)
# ---------------------------------------------------------------------------

_N = 12


def _molmo3_mm():
    return [dict(image_size=(300, 300),
                 vit_patch_mapping=np.arange(_N * _N).reshape(_N, _N),
                 token_pooling=np.arange(_N * _N).reshape(_N * _N // 4, 4))]


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("case", list(CASES))
def test_molmo3_masked_tokens_match_the_supervised_render(placement, case, tok):
    fmt = Molmo3GroundingPreprocessor(include_point_number=placement, patch_location=3,
                                     dist_scale="m")
    dists = CASES[case]
    coords = [(0, 30.0, 40.0, dists[0]), (0, 60.0, 70.0, dists[1])]
    supervised = fmt(Points3D(coords, "chair", 100.0), _molmo3_mm())
    out = fmt(Points3D(coords, "chair", 100.0, supervise_depth=False), _molmo3_mm())

    if case == "all_unmeasurable":
        # Nothing to mask, so it renders as the plain string
        assert out.tokens == supervised.tokens
        return
    assert isinstance(out.tokens, MaskedText)
    assert out.tokens.text == supervised.tokens, \
        "the masked render must reproduce the supervised text exactly"
    assert np.array_equal(out.other_data["point_labels"], supervised.other_data["point_labels"])
    enc = encode_masked_text(out.tokens, tok)
    assert np.array_equal(enc.tokens, np.asarray(tok.encode(supervised.tokens), dtype=np.int64))
    masked = enc.other_data["null_labels"]
    assert tok.decode(enc.tokens[masked].tolist()) == expected_masked_text(fmt, dists)


def test_molmo3_coord_segments_join_to_the_plain_string():
    fmt = Molmo3GroundingPreprocessor(include_point_number="no_space_id_last", dist_scale="m")
    points = np.array([[3, 1, 5, 1, 1], [7, 2, 9, 1, 1]])
    dists = [5.2, -1.0]
    segments = fmt.coord_segments_3d(points, dists)
    assert "".join(t for t, _ in segments) == fmt.get_coord_string_3d(points, dists)


# ---------------------------------------------------------------------------
# The loss actually reaches zero, in each model's preprocessor
# ---------------------------------------------------------------------------

def _model_config(model):
    vit = replace(VISION_BACKBONES["siglip2"], image_emb_dim=64, image_num_heads=4,
                  image_num_key_value_heads=4, image_head_dim=16, image_num_layers=12,
                  image_mlp_dim=128, init_path=None)
    llm = replace(LLMS["qwen3_1.7b"], additional_vocab_size=128, d_model=256, n_heads=2,
                  head_dim=128, n_layers=2, mlp_hidden_size=256, init_path=None)
    image = MultiCropConfig(crop_mode="overlap-and-resize-c2", max_crops=4, max_images=1)
    formatter = DataFormatter(max_images=1, system_prompt="style_and_length_v2")
    if model == "molmo2":
        from olmo.models.molmo2.example_preprocessor import Molmo2PreprocessorConfig
        from olmo.models.molmo2.molmo2 import Molmo2Config
        from olmo.nn.vision_backbone import MolmoVisionBackboneConfig
        return Molmo2Config(
            llm=llm, vision_backbone=MolmoVisionBackboneConfig(vit=vit, vit_layers=[-3, -9]),
            data_formatter=formatter,
            mm_preprocessor=Molmo2PreprocessorConfig(
                message_format="qwen3", image=image, video=VideoPreprocessorConfig(),
                grounding=GroundingPreprocessor.build(pointing_format="html-v2", dist_scale="m")))
    from olmo.models.molmo3.connector import ConnectorConfig
    from olmo.models.molmo3.molmo3 import Molmo3Config
    from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
    return Molmo3Config(
        llm=llm, vit=vit, connector=ConnectorConfig(vit_layers=(-3, -9)),
        data_formatter=formatter, patch_location=4,
        mm_preprocessor=Molmo3PreprocessorConfig(
            image=image, video=VideoPreprocessorConfig(),
            grounding=Molmo3GroundingPreprocessor(
                include_point_number="no_space_id_last", dist_scale="m")))


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("model", ["molmo2", "molmo3"])
def test_only_the_distance_positions_lose_their_loss(model, case, tok):
    """The end-to-end check: flipping supervise_depth must zero the loss on exactly the positions
    that predict a distance value, and change nothing else -- not the tokens, not the flag.

    Runs the MIXED case too, which is where the flag/value split has to be decided per point rather
    than per example: an unmeasurable point has no value to mask, so the number of masked spans is the
    number of MEASURABLE points, not the number of points.

    These two points render in input order for all three models (molmo2 sorts on x, the point-token
    models on patch id, and y is increasing here too), so `expected_masked_text` -- which assumes
    render order -- can take the distances as given.
    """
    dists = CASES[case]
    preprocessor = _model_config(model).build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=1536)
    image = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
    example = dict(label="cat", points=np.array([[15.0, 30.0], [40.0, 70.0]]), point_scale=100,
                   clip_points=True, style="3d_pointing", dists=np.array(dists), image=image)

    supervised = preprocessor(dict(example), rng=np.random.RandomState(1))
    masked = preprocessor(dict(example, supervise_depth=False), rng=np.random.RandomState(1))

    assert np.array_equal(supervised["input_tokens"], masked["input_tokens"]), \
        "masking must not change what the model reads"
    changed = np.where(supervised["loss_masks"] != masked["loss_masks"])[0]
    expected = expected_masked_text(_model_config(model).mm_preprocessor.grounding, dists)
    if not expected:  # all unmeasurable: nothing to mask, so the example is untouched
        assert len(changed) == 0
        return
    assert len(changed) > 0
    assert (masked["loss_masks"][changed] == 0).all()
    assert (supervised["loss_masks"][changed] > 0).all()
    # The loss mask is shifted, so position j scores target_tokens[j]
    predicted = tok.decode([int(t) for t in masked["target_tokens"][changed]])
    assert predicted == expected, f"expected only the distances to lose loss, got {predicted!r}"
    # Every other position keeps its weight, so the flag and the coordinates stay supervised
    others = np.setdiff1d(np.arange(len(supervised["loss_masks"])), changed)
    assert np.array_equal(supervised["loss_masks"][others], masked["loss_masks"][others])


@pytest.mark.parametrize("model", ["molmo2", "molmo3"])
def test_unmeasurable_points_are_fully_supervised(model, tok):
    """A `0` flag ends the point, so a filler example made only of unmeasurable points is identical
    to a real one -- including its loss."""
    preprocessor = _model_config(model).build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=1536)
    image = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
    example = dict(label="cat", points=np.array([[15.0, 30.0], [40.0, 70.0]]), point_scale=100,
                   clip_points=True, style="3d_pointing", dists=np.array([-1.0, -1.0]), image=image)

    supervised = preprocessor(dict(example), rng=np.random.RandomState(1))
    masked = preprocessor(dict(example, supervise_depth=False), rng=np.random.RandomState(1))
    assert np.array_equal(supervised["input_tokens"], masked["input_tokens"])
    assert np.array_equal(supervised["loss_masks"], masked["loss_masks"])


# ---------------------------------------------------------------------------
# The aux_ style
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["molmo2", "molmo3"])
def test_aux_3d_pointing_only_changes_the_style_token(model, tok):
    """`aux_` separates audit-failed from clean supervision through the system prompt alone; the
    answer and its flag/value loss split must be identical."""
    preprocessor = _model_config(model).build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=1536)
    image = np.random.RandomState(0).randint(64, 192, (300, 200, 3)).astype(np.uint8)
    example = dict(label="cat", points=np.array([[15.0, 30.0], [40.0, 70.0]]), point_scale=100,
                   clip_points=True, dists=np.array([5.2, -1.0]), supervise_depth=False, image=image)

    clean = preprocessor(dict(example, style="3d_pointing"), rng=np.random.RandomState(1))
    aux = preprocessor(dict(example, style="aux_3d_pointing"), rng=np.random.RandomState(1))

    assert not np.array_equal(clean["input_tokens"], aux["input_tokens"]), \
        "the style token must actually reach the prompt, else aux is a no-op"
    assert "aux_3d_pointing:" in tok.decode([int(t) for t in aux["input_tokens"]])
    # Same answer: the supervised positions and what they predict are unchanged
    answer = lambda out: tok.decode([int(t) for t in out["target_tokens"][out["loss_masks"] > 0]])
    assert answer(clean) == answer(aux)
    assert int((clean["loss_masks"] > 0).sum()) == int((aux["loss_masks"] > 0).sum())
