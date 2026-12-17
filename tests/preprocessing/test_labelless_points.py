"""Label-less `points`: MVP-struct and surface-normal `_ps` answers carry no label.

Rendering `{label}` when the label is None printed a literal `None` into the trained text, so those
answers taught the model to emit `">None</points>`. The tag now drops both the label and the closing
tag, which means the decoder has to accept that form too -- these pin both halves together, since
emitting a form the decoder drops is the worse failure of the two.
"""
import pytest

from olmo.models.molmo3.molmo3_grounding_formatter import (
    GROUNDING_TAG_RE, POINTS3D_TAG_RE, POINTS_TAG_RE, POINTSN_TAG_RE, SEG_TAG_RE,
    Molmo3GroundingPreprocessor)

COORDS = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>"


@pytest.fixture
def formatter():
    return Molmo3GroundingPreprocessor()


def test_labelless_points_render_bare(formatter):
    assert formatter.get_point_string(COORDS, None, "points") == f'<points coords="{COORDS}">'


def test_labelled_points_unchanged(formatter):
    assert (formatter.get_point_string(COORDS, "the mug", "points")
            == f'<points coords="{COORDS}">the mug</points>')


@pytest.mark.parametrize("prefix", ["points3d", "pointsn"])
def test_other_labelless_prefixes_unchanged(formatter, prefix):
    assert formatter.get_point_string(COORDS, None, prefix) == f'<{prefix} coords="{COORDS}">'


def test_labelless_seg_renders_bare(formatter):
    assert formatter.get_point_string(COORDS, None, "seg") == f'<seg coords="{COORDS}">'


@pytest.mark.parametrize("text,label", [
    (f'<points coords="{COORDS}">', None),               # new label-less form
    (f'<points coords="{COORDS}">the mug</points>', "the mug"),
    (f'<points coords="{COORDS}">None</points>', "None"),  # pre-fix checkpoints still decode
    (f'<points coords="{COORDS}">the mug</point>', "the mug"),  # singular closing tag
])
def test_points_decode_round_trip(text, label):
    m = POINTS_TAG_RE.search(text)
    assert m is not None
    assert m.group(2) == COORDS
    assert m.group(3) == label


def test_grounding_tag_re_no_longer_matches_points():
    # `points` moved to its own regex; a second matcher would double-match labelled text and the
    # decoder merges streams by match offset, so the winner would be arbitrary.
    assert GROUNDING_TAG_RE.search(f'<points coords="{COORDS}">the mug</points>') is None
    assert GROUNDING_TAG_RE.search(f'<seg coords="{COORDS}">None</seg>') is None


@pytest.mark.parametrize("label,expected", [
    ("the mug", f'<seg coords="{COORDS}">the mug</seg>'),
    (None, f'<seg coords="{COORDS}">'),
])
def test_seg_label_flag(label, expected):
    from olmo.message import Segmentation
    formatter = Molmo3GroundingPreprocessor(use_segmentation_label=True)
    seg = Segmentation(masks=[], label=label)
    assert formatter.get_point_string(COORDS, formatter._seg_label(seg), "seg") == expected


def test_seg_label_flag_off_keeps_old_format():
    from olmo.message import Segmentation
    formatter = Molmo3GroundingPreprocessor(use_segmentation_label=False)
    seg = Segmentation(masks=[], label="the mug")
    text = formatter.get_point_string(COORDS, formatter._seg_label(seg), "seg")
    assert text == f'<seg coords="{COORDS}">None</seg>'


@pytest.mark.parametrize("text,label", [
    (f'<seg coords="{COORDS}">', None),
    (f'<seg coords="{COORDS}">the mug</seg>', "the mug"),
    (f'<seg coords="{COORDS}">None</seg>', "None"),  # legacy checkpoints still decode
])
def test_seg_decode_round_trip(text, label):
    m = SEG_TAG_RE.search(text)
    assert m is not None
    assert m.group(2) == COORDS
    assert m.group(3) == label


def test_seg_label_legacy_config_off():
    from omegaconf import OmegaConf
    config = Molmo3GroundingPreprocessor.update_legacy_settings(OmegaConf.create({}))
    assert config.use_segmentation_label is False
    config = Molmo3GroundingPreprocessor.update_legacy_settings(
        OmegaConf.create({"use_segmentation_label": True}))
    assert config.use_segmentation_label is True


TAG_RES = {"points": POINTS_TAG_RE, "points3d": POINTS3D_TAG_RE, "pointsn": POINTSN_TAG_RE,
           "seg": SEG_TAG_RE}


@pytest.mark.parametrize("prefix", list(TAG_RES))
def test_self_closing_tags(prefix):
    formatter = Molmo3GroundingPreprocessor(self_closing_tags=True)
    text = formatter.get_point_string(COORDS, None, prefix)
    assert text == f'<{prefix} coords="{COORDS}"/>'
    assert (formatter.get_point_string(COORDS, "the mug", prefix)
            == f'<{prefix} coords="{COORDS}">the mug</{prefix}>')
    m = TAG_RES[prefix].search(text)
    assert m.group(2) == COORDS and m.group(3) is None and m.end() == len(text)


def test_self_closing_tag_does_not_swallow_the_next_tag():
    text = f'<points coords="{COORDS}"/> and <points coords="{COORDS}">the mug</points>'
    matches = list(POINTS_TAG_RE.finditer(text))
    assert [m.group(3) for m in matches] == [None, "the mug"]
