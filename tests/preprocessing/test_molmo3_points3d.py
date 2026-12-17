"""molmo3's 3d point encoding: `Points3D` output + GIVEN input points.

molmo3 renders every point as the same placeholder triple and carries the patch identity in the
separate `point_labels` tensor, so a distance can only be plain text and an INPUT point has to be
written out as coordinates (delegated to the molmo2 renderer). These tests pin both, plus the
invariants the preprocessor asserts on `point_labels`.
"""
import re

import numpy as np
import pytest

from olmo.message import Points, Points3D, PointsNormal
from olmo.models.molmo3.molmo3_grounding_formatter import (
    Molmo3GroundingPreprocessor, PointLabel)

NH = NW = 3
N = NH * NW
SIZE = 300
PATCH_LOCATION = 4
# a patch is 100px and splits into 4x4 sub-cells, so sub-cell centres land on x.5 and round-trip exactly
P0 = (62.5, 62.5)
P1 = (237.5, 212.5)
P2 = (162.5, 112.5)

GROUNDING_TOKENS = ["<|POINT_PATCH|>", "<|POINT_SUBPATCH|>", "<|POINT_LOC|>",
                    "<|SEG_MASK|>", "<|CENTER_PATCH|>", "<|CORRESPONDING_PATCH|>"]
POINT_BLOCK = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"


def _mm():
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW),
                 token_pooling=np.arange(N).reshape(N, 1), image_size=(SIZE, SIZE))]


def _fmt(**kwargs):
    kwargs.setdefault("include_point_number", "no_space_id_last")
    kwargs.setdefault("patch_location", PATCH_LOCATION)
    return Molmo3GroundingPreprocessor(**kwargs)


def _round_trip(fmt, points, label="cat"):
    """Render, then decode the way `post_process` does (generation hands back the patch ids)."""
    out = fmt(Points3D(points, label=label), _mm())
    point_labels = out.other_data["point_labels"]
    target_ids = [[r[0], r[1], r[2]] for r in point_labels[:-1]]  # drop the EoP row
    decoded = fmt.extract_grounding(out.tokens, _mm(), target_ids, [])
    return out, decoded


@pytest.mark.parametrize("include_point_number",
                         ["no_space", "no_space_id_last", "space_id_last", "with_space"])
@pytest.mark.parametrize("dists", [[5.0, 3.0], [5.0, -1.0], [-1.0, -1.0]])
def test_points3d_round_trip(include_point_number, dists):
    """Coordinates and distances survive render -> decode for every id placement, and an unmeasurable
    point round-trips as the negative sentinel."""
    fmt = _fmt(include_point_number=include_point_number)
    _, decoded = _round_trip(fmt, [(0, *P0, dists[0]), (0, *P1, dists[1])])
    grounding = [o for o in decoded.multi_modal if isinstance(o, Points3D)][0]
    assert [(x, y, d) for _, x, y, d in grounding.coordinates] == [
        (*P0, dists[0]), (*P1, dists[1])]


def test_points3d_distance_follows_its_own_point_through_the_sort():
    """Points are emitted in patch order; each distance must be reordered with its own point."""
    fmt = _fmt()
    # pass the far point FIRST so the sort has to swap them
    _, decoded = _round_trip(fmt, [(0, *P1, 3.0), (0, *P0, 5.0)])
    grounding = [o for o in decoded.multi_modal if isinstance(o, Points3D)][0]
    assert [(x, y, d) for _, x, y, d in grounding.coordinates] == [(*P0, 5.0), (*P1, 3.0)]


def test_points3d_label_less_form_drops_the_closing_tag():
    """point_to_depth passes label=None: the answer is the same but without label or closing tag,
    which is the only difference from a 3d_pointing answer."""
    fmt = _fmt()
    labelled = fmt(Points3D([(0, *P0, 5.0)], label="cat"), _mm()).tokens
    label_less = fmt(Points3D([(0, *P0, 5.0)], label=None), _mm()).tokens
    assert labelled == label_less + "cat</points3d>"
    # ...and it still decodes
    _, decoded = _round_trip(fmt, [(0, *P0, 5.0)], label=None)
    assert len([o for o in decoded.multi_modal if isinstance(o, Points3D)]) == 1


@pytest.mark.parametrize("dists", [[5.0, 3.0], [5.0, -1.0]])
def test_points3d_self_closing_round_trip(dists):
    fmt = _fmt(self_closing_tags=True)
    out, decoded = _round_trip(fmt, [(0, *P0, dists[0]), (0, *P1, dists[1])], label=None)
    assert out.tokens.endswith('<|POINT_PATCH|>"/>')
    grounding = [o for o in decoded.multi_modal if isinstance(o, Points3D)][0]
    assert [(x, y, d) for _, x, y, d in grounding.coordinates] == [
        (*P0, dists[0]), (*P1, dists[1])]
    assert not "".join(o for o in decoded.multi_modal if isinstance(o, str)).strip()


def test_points3d_unmeasurable_emits_the_flag_and_no_distance():
    fmt = _fmt()
    text = fmt(Points3D([(0, *P0, -1.0)], label="the sky"), _mm()).tokens
    assert text == f'<points3d coords="{POINT_BLOCK}1 0<|POINT_PATCH|>">the sky</points3d>'


@pytest.mark.parametrize("zero_entities_as_empty_list", [False, True])
def test_points3d_empty_point_list(zero_entities_as_empty_list):
    """An absent GRES reaches the formatter (molmo3 sets data_formatter.zero_points_as_empty_list),
    so it has to be handled here. Either form must decode to zero points, which is what earns credit
    on absent ground truth."""
    fmt = _fmt(zero_entities_as_empty_list=zero_entities_as_empty_list)
    out = fmt(Points3D([], label="cat"), _mm())
    if not zero_entities_as_empty_list:
        assert out == "There are none."
        return
    assert out.tokens == '<points3d coords="<|POINT_PATCH|>">cat</points3d>'
    labels = out.other_data["point_labels"]
    assert len(labels) == 1 and labels[0, -1] == PointLabel.stop_pointing
    decoded = fmt.extract_grounding(out.tokens, _mm(), [], [])
    assert [o for o in decoded.multi_modal if isinstance(o, Points3D)] == []


def test_points3d_is_compatible_with_mask_after_eop():
    """`mask_after_eop` restricts the token AFTER a patch token to the grounding vocabulary, so every
    non-final <|POINT_PATCH|> must be followed by <|POINT_SUBPATCH|>, and the trailing EoP patch must
    NOT be followed by a grounding token (the distances sit after <|POINT_LOC|>, where nothing is
    masked)."""
    fmt = _fmt()
    text = fmt(Points3D([(0, *P0, 5.0), (0, *P1, -1.0)], label="cat"), _mm()).tokens
    n_patches = text.count("<|POINT_PATCH|>")
    assert text.count(POINT_BLOCK) == n_patches - 1  # every patch but the EoP starts a full triple
    eop = text.rindex("<|POINT_PATCH|>") + len("<|POINT_PATCH|>")
    assert not any(text[eop:].startswith(t) for t in GROUNDING_TOKENS)


def test_points3d_point_labels_satisfy_the_preprocessor_invariants():
    """One row per patch token, subpatch/loc set only on the real points, all patch ids >= 0 --
    the checks in Molmo3Preprocessor._maybe_truncate_example."""
    fmt = _fmt()
    out = fmt(Points3D([(0, *P0, 5.0), (0, *P1, -1.0)], label="cat"), _mm())
    text, labels = out.tokens, out.other_data["point_labels"]
    assert labels.shape[1] == 6
    n_patch_tok = text.count("<|POINT_PATCH|>") + text.count("<|CENTER_PATCH|>")
    assert len(labels) == n_patch_tok
    assert (labels[:, 1] >= 0).sum() == text.count("<|POINT_SUBPATCH|>")
    assert (labels[:, 2] >= 0).sum() == text.count("<|POINT_LOC|>")
    assert np.all(labels[:, 0] >= 0)
    assert labels[-1, -1] == PointLabel.stop_pointing  # the EoP row


def test_given_input_points_render_as_plain_text():
    """The LEGACY question form, for checkpoints trained before points-as-patches: the question's
    points are delegated to the molmo2 text renderer instead of getting grounding tokens."""
    fmt = _fmt(input_points_as_patches=False)
    given = Points(coordinates=[(0, 78.0, 133.5)], label=None, clip_points=True)
    text = fmt(given, _mm(), False)
    assert isinstance(text, str)
    assert text == '<points coords="1 1 260 445">'
    assert not any(t in text for t in GROUNDING_TOKENS)


def _emitted_order(coord_str, points):
    """Which of `points` each rendered coordinate is, in the order they came out."""
    toks = coord_str.split()[1:]  # drop the image index
    out = []
    for i in range(0, len(toks), 3):
        x, y = float(toks[i + 1]) / 1000 * SIZE, float(toks[i + 2]) / 1000 * SIZE
        out.append(min(range(len(points)),
                       key=lambda j: (points[j][0] - x) ** 2 + (points[j][1] - y) ** 2))
    return out


# Two points whose xy order and patch order disagree: P1 is further right (so first by x) but lower
# down (so second by row), and the patch address sorts row-major.
ORDER_PTS = [(62.5, 212.5), (237.5, 62.5)]


@pytest.mark.parametrize("mode,expect_same", [("xy", False), ("patch", True)])
def test_sort_input_points_can_match_the_answer_order(mode, expect_same):
    """`point_to_depth` asks about GIVEN points and answers by echoing them, but the question is text
    (sorted by xy) while the answer is patch tokens (sorted by patch address), so the model has to
    permute them. `sort_input_points="patch"` orders the question the way the answer comes out.

    The default stays "xy", so an existing arm's prompt is byte-identical.
    """
    fmt = _fmt(sort_input_points=mode, input_points_as_patches=False)
    # Pixel coordinates, as `_round_trip` and `_mm()` expect (scale=None -> normalized by image_size)
    px = [(0, x, y) for x, y in ORDER_PTS]

    question = fmt(Points(px, None, None), _mm(), False)
    given_order = _emitted_order(re.search(r'coords="([^"]+)"', question).group(1), ORDER_PTS)

    # The answer's order is whatever `point_labels` came out as, so decode it back to coordinates
    _, decoded = _round_trip(fmt, [(0, x, y, 5.0) for (_, x, y) in px], label=None)
    grounding = [o for o in decoded.multi_modal if isinstance(o, Points3D)][0]
    answer_order = [min(range(len(ORDER_PTS)),
                        key=lambda j: (ORDER_PTS[j][0] - x) ** 2 + (ORDER_PTS[j][1] - y) ** 2)
                    for _, x, y, _ in grounding.coordinates]

    assert sorted(given_order) == sorted(answer_order) == [0, 1], "both must emit both points"
    assert (given_order == answer_order) is expect_same


def test_sort_input_points_rejects_an_unknown_mode():
    with pytest.raises(NotImplementedError):
        _fmt(sort_input_points="nearest", input_points_as_patches=False)(
            Points([(0, 10.0, 20.0), (0, 30.0, 40.0)], None, None), _mm(), False)


def test_sort_input_points_falls_back_when_there_is_no_patch_grid():
    """A caller with no patch grid (a text-only mm_data) has no patch order to sort on, so the renderer's
    own sort has to stand in rather than raising."""
    fmt = _fmt(sort_input_points="patch", input_points_as_patches=False)
    px = [(0, x, y) for x, y in ORDER_PTS]
    plain = [dict(image_size=(SIZE, SIZE))]
    assert fmt(Points(px, None, None), plain, False) == \
        _fmt(sort_input_points="xy", input_points_as_patches=False)(
            Points(px, None, None), plain, False)


def test_2d_points_render_is_unchanged():
    """The 3d path added a `suffixes` argument to join_coordinates; without suffixes the 2D rendering
    must stay byte-identical."""
    fmt = _fmt()
    text = fmt(Points(coordinates=[(0, *P0), (0, *P1)], label="cat"), _mm()).tokens
    assert text == f'<points coords="{POINT_BLOCK}1{POINT_BLOCK}2<|POINT_PATCH|>">cat</points>'


# ---------------------------------------------------------------------------
# box3d decode: a skipped point must not shift another box's anchor or params
# ---------------------------------------------------------------------------

_PB = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
_CB = "<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"


def _box3d_text():
    """Two boxes in the 2-block (anchor + center) layout, with a distinct logZ per box."""
    def params(log_z):
        return f" {log_z:.2f} 1.00 2.00 3.00 1 0 0 0 1 0 "
    coord = f"1{_PB}{_CB}{params(0.5)}2{_PB}{_CB}{params(1.5)}<|POINT_PATCH|>"
    return f'<box3d coords="{coord}">obj</box3d>'


def _box3d_mm():
    mm = _mm()
    mm[0]["K"] = [[200.0, 0, 150.0], [0, 200.0, 150.0], [0, 0, 1.0]]
    return mm


@pytest.mark.parametrize("name,target_ids,expected", [
    # emitted order is [anchor0, center0, anchor1, center1]; z = exp(logZ)
    ("all_valid", [[0, 0, 10], [1, 0, 10], [4, 0, 10], [5, 0, 10]],
     [(1.649, 62.5), (4.482, 162.5)]),
    # a skipped CENTER drops its own box, and the other box keeps its own params + anchor
    ("center_of_first_box_skipped", [[0, 0, 10], [999, 0, 10], [4, 0, 10], [5, 0, 10]],
     [(4.482, 162.5)]),
    ("center_of_second_box_skipped", [[0, 0, 10], [1, 0, 10], [4, 0, 10], [999, 0, 10]],
     [(1.649, 62.5)]),
    # a skipped ANCHOR only costs that box its reference point
    ("anchor_of_first_box_skipped", [[999, 0, 10], [1, 0, 10], [4, 0, 10], [5, 0, 10]],
     [(1.649, None), (4.482, 162.5)]),
])
def test_box3d_decode_keeps_each_box_with_its_own_points(name, target_ids, expected):
    fmt = _fmt()
    grounding = fmt.extract_grounding(_box3d_text(), _box3d_mm(), target_ids, []).multi_modal
    boxes = grounding[0].coordinates if grounding else []
    got = [(round(b.center[2], 3),
            None if b.reference_point_2d is None else round(b.reference_point_2d[0], 1))
           for b in boxes]
    assert got == expected


# ---------------------------------------------------------------------------
# GIVEN points as patch tokens (`input_points_as_patches`)
# ---------------------------------------------------------------------------

def test_the_input_point_flags_default_on():
    """Both default ON, so a question and an answer render the same way. A config saved before either
    flag existed does not carry it, so `update_legacy_settings` has to put the old value back --
    otherwise loading a checkpoint would silently change the prompt it was trained on."""
    from omegaconf import OmegaConf

    assert _fmt().input_points_as_patches is True
    assert _fmt().input_points_eop is True
    legacy = Molmo3GroundingPreprocessor.update_legacy_settings(
        OmegaConf.create({"include_point_number": "no_space_id_last"}))
    assert legacy.input_points_as_patches is False and legacy.input_points_eop is False
    # and a config that DOES carry them is left alone
    kept = Molmo3GroundingPreprocessor.update_legacy_settings(
        OmegaConf.create({"input_points_as_patches": True, "input_points_eop": True}))
    assert kept.input_points_as_patches is True and kept.input_points_eop is True


def test_input_points_as_patches_emits_the_same_triple_the_answer_uses():
    """The whole point: the query stops being digits the LLM must locate and becomes the token triple
    whose embedding carries the image feature at that pixel."""
    fmt = _fmt(input_points_as_patches=True, input_points_eop=False)
    given = Points([(0, *P0), (0, *P1)], None, None)
    out = fmt(given, _mm(), False)
    assert out.tokens == f'<points coords="{POINT_BLOCK}1{POINT_BLOCK}2">'
    assert "point_labels" in out.other_data


def test_input_points_as_patches_carries_no_loss_and_no_end_of_points():
    """A question is not a target. The weight column is 0 (the second guard, after `loss_masks`), and
    there is no trailing end-of-points patch -- nothing is being asked to stop pointing."""
    fmt = _fmt(input_points_as_patches=True, input_points_eop=False)
    given = Points([(0, *P0), (0, *P1)], None, None)
    labels = fmt(given, _mm(), False).other_data["point_labels"]

    assert len(labels) == 2, "one row per given point, with no end-of-points row"
    assert (labels[:, 3] == 0).all()
    assert (labels[:, -1] == PointLabel.patch).all()
    # ...unlike the answer, which does end with one
    answer = fmt(Points3D([(0, *P0, 5.0), (0, *P1, 3.0)], label=None), _mm())
    assert answer.other_data["point_labels"][-1, -1] == PointLabel.stop_pointing
    assert (answer.other_data["point_labels"][:-1, 3] == 1).all()


def test_input_points_as_patches_addresses_the_same_cells_as_the_answer():
    """The question and the answer must name each pixel identically, or the model is being asked to
    translate between two addresses of the same point. This also makes the two orders agree, since both
    sort on the patch address."""
    fmt = _fmt(input_points_as_patches=True, input_points_eop=False)
    pts = [(0, *P1), (0, *P0)]  # reversed, so the sort has to do something
    question = fmt(Points(pts, None, None), _mm(), False)
    answer = fmt(Points3D([(i, x, y, 5.0) for i, x, y in pts], label=None), _mm())
    q, a = question.other_data["point_labels"], answer.other_data["point_labels"]
    assert np.array_equal(q[:, :3], a[:-1, :3]), "same (patch, subpatch, loc) in the same order"


@pytest.mark.parametrize("given", [
    Points3D([(0, *P0, 5.0)], None, None),                  # a distance has no patch encoding
    PointsNormal([(0, *P0, 0.0, 0.0, -1.0)], None, None),   # nor does a normal
    Points([(0, *P0)], None, None, format_as="box3d"),      # renders through the 3d-box codec
    Points([], None, None),                                 # nothing to address
])
def test_input_points_as_patches_refuses_what_it_cannot_render(given):
    """The flag says a question's points ARE patch tokens, so a grounding it cannot put through that
    encoding is refused. Falling back to text would leave the arm training on a question format it did
    not ask for, and silently -- no dataset builds these, and the assert is what keeps it that way."""
    with pytest.raises(AssertionError, match="non-empty plain 2d point list"):
        _fmt(input_points_as_patches=True, input_points_eop=False)(given, _mm(), False)


def test_input_points_as_patches_leaves_an_answer_alone():
    """The flag only governs the question side."""
    answer = Points3D([(0, *P0, 5.0)], label=None)
    assert _fmt(input_points_as_patches=True)(answer, _mm()).tokens == \
        _fmt()(answer, _mm()).tokens


def test_input_points_as_patches_needs_a_patch_grid():
    """No grid means no patch id to emit. It fails rather than quietly rendering text; both the image
    and the video branch of the preprocessor set `vit_patch_mapping`, so reaching this means the
    question has no visual input at all."""
    fmt = _fmt(input_points_as_patches=True)
    with pytest.raises((KeyError, AssertionError, IndexError)):
        fmt(Points([(0, *P0), (0, *P1)], None, None), [dict(image_size=(SIZE, SIZE))], False)


def _given(fmt, pts):
    return fmt(Points(pts, None, None), _mm(), False)


# ---------------------------------------------------------------------------
# `input_points_eop`: an input list ends the way an answer list does
# ---------------------------------------------------------------------------

def test_input_points_eop_changes_the_prompt():
    """It changes the prompt, so a checkpoint trained without it must decode without it -- which is
    what the legacy catch in `test_the_input_point_flags_default_on` protects."""
    pts = [(0, *P0)]
    with_eop = _fmt(input_points_as_patches=True, input_points_eop=True)
    without = _fmt(input_points_as_patches=True, input_points_eop=False)
    assert _given(with_eop, pts).tokens != _given(without, pts).tokens


def test_input_points_eop_matches_the_answer_format():
    fmt = _fmt(input_points_as_patches=True, input_points_eop=True)
    q = _given(fmt, [(0, *P0), (0, *P1)])
    assert q.tokens.endswith('<|POINT_PATCH|>">'), "the input list ends the way an answer does"
    rows = q.other_data["point_labels"]
    assert rows[-1, -1] == PointLabel.stop_pointing
    assert rows[-1, 3] == 0, "weight 0: no loss, and no image feature is gathered for it"


# ---------------------------------------------------------------------------
# <pointsn>: the surface-normal answer form
# ---------------------------------------------------------------------------

def test_pointsn_encodes_normals_and_a_discrete_abstention():
    """Payload is three floats behind a `1`, or a bare `0` -- never a numeric sentinel.

    A normal spans [-1, 1] on every component, so unlike depth there is no spare region to encode
    "unmeasurable" as a magnitude; it has to be a token the model emits.
    """
    from olmo.models.molmo3.molmo3_grounding_formatter import POINT_SN_FLAG_RE, POINT_SN_RE

    fmt = Molmo3GroundingPreprocessor()
    pts = [[3, 0, 0, 1, 0], [7, 1, 2, 1, 0]]
    s = fmt.get_coord_string_normal(pts, [(-0.1293, 0.5185, -0.8453), None])
    assert "1 -0.1293 0.5185 -0.8453" in s
    assert s.rstrip().endswith(" 0"), "the unattainable point ends at its flag"
    assert "not_attainable" not in s, "the keyword form is no longer rendered"

    m = POINT_SN_FLAG_RE.match(" 1 -0.1293 0.5185 -0.8453")
    assert tuple(float(m.group(i)) for i in (3, 4, 5)) == (-0.1293, 0.5185, -0.8453)
    assert POINT_SN_FLAG_RE.match(" 0").group(1) == "0"
    # a truncated payload must not decode to a number, in either shape
    assert POINT_SN_FLAG_RE.match(" 1 -0.12 0.51") is None
    assert POINT_SN_RE.match(" -0.12 0.51") is None


def test_pointsn_answer_drops_the_closing_tag_when_label_less():
    """Without this the answer renders `">None</pointsn>`, which still PARSES under the frozen
    scorer (the floats sit inside the quotes) while training the model to emit a literal
    `None</pointsn>` tail -- scoreable-looking and wrong."""
    from olmo.models.molmo3.molmo3_grounding_formatter import POINTSN_TAG_RE

    fmt = Molmo3GroundingPreprocessor()
    tag = fmt.get_point_string(fmt.get_coord_string_normal([[3, 0, 0, 1, 0]], [(0.0, 0.0, -1.0)]),
                               None, "pointsn")
    assert not tag.endswith("None</pointsn>")
    assert POINTSN_TAG_RE.search(tag).group(1) == "pointsn", "the tag regex must match its own encoder"


# ---------------------------------------------------------------------------
# `normal_format`: the payload shape for <pointsn>. `flag` is the only form
# rendered; `keyword` is the pre-flag shape, kept for decode only.
# ---------------------------------------------------------------------------

_NORMAL_PTS = np.array([[10, 0, 0, 1, PointLabel.patch],
                        [42, 0, 0, 1, PointLabel.patch],
                        [77, 0, 0, 1, PointLabel.patch]])
_NORMALS = [(-0.1652, -0.9209, -0.3531), None, (0.0, -1.0, 0.0)]


def test_flag_is_the_default():
    """A filler-normal leg is only safe under the flag, so it must not need opting in."""
    assert _fmt().normal_format == "flag"


def test_flag_form_splits_attainability_into_its_own_token():
    segs = _fmt().coord_segments_normal(_NORMAL_PTS, _NORMALS)
    texts = [t for t, _ in segs]
    assert texts[0].endswith(" 1"), "attainable point commits with a 1 before its values"
    assert texts[1] == " -0.1652 -0.9209 -0.3531"
    assert texts[2].endswith(" 0"), "unattainable point ends at the flag"
    assert "not_attainable" not in "".join(texts), "the keyword is replaced, not kept alongside"


def test_only_the_components_are_maskable():
    fl = _fmt().coord_segments_normal(_NORMAL_PTS, _NORMALS)
    masked = [t for t, m in fl if m]
    assert masked == [" -0.1652 -0.9209 -0.3531", " 0.0000 -1.0000 0.0000"]
    # the unattainable point contributes NO masked piece, exactly like an unmeasurable distance
    assert all(not m for t, m in fl if t.endswith(" 0")), "the `0` flag is never masked"
    assert len(masked) == 2, "one masked span per ATTAINABLE point, not per point"


def test_segments_and_joined_string_cannot_drift():
    """`get_coord_string_normal` is defined as the join, so a future edit to one moves both."""
    f = _fmt()
    assert "".join(t for t, _ in f.coord_segments_normal(_NORMAL_PTS, _NORMALS)) == \
        f.get_coord_string_normal(_NORMAL_PTS, _NORMALS)


@pytest.mark.parametrize("mode", ["keyword", "bogus"])
def test_only_the_flag_form_renders(mode):
    """`keyword` decodes but must never be emitted: rendering it would put attainability back in
    the value's slot, where a filler leg's mask would delete the abstention target."""
    with pytest.raises(ValueError, match="normal_format"):
        _fmt(normal_format=mode).coord_segments_normal(_NORMAL_PTS, _NORMALS)


def test_keyword_still_decodes_for_pre_flag_checkpoints():
    """Removing the writer must not strand checkpoints that emit the old shape."""
    from olmo.models.molmo3.molmo3_grounding_formatter import POINT_SN_RE

    assert POINT_SN_RE.match(" -0.1652 -0.9209 -0.3531").group(2) == "-0.1652"
    assert POINT_SN_RE.match(" not_attainable").group(1) == "not_attainable"


def test_flag_payload_is_read_with_its_own_pattern():
    """A flag-form payload read by the keyword pattern parses CLEANLY and scores garbage: the `1`
    becomes nx and every component shifts by one. That silence is the reason the two patterns are
    separate and the decode branches on `normal_format`."""
    from olmo.models.molmo3.molmo3_grounding_formatter import POINT_SN_FLAG_RE, POINT_SN_RE

    payload = " 1 -0.1652 -0.9209 -0.3531"
    ok = POINT_SN_FLAG_RE.match(payload)
    assert ok.groups()[2:] == ("-0.1652", "-0.9209", "-0.3531"), "flag is not part of the vector"
    assert ok.group(1) is None, "this point IS attainable"

    wrong = POINT_SN_RE.match(payload)
    assert wrong.groups()[1:] == ("1", "-0.1652", "-0.9209"), \
        "documents the mis-parse the split patterns exist to prevent"


def test_flag_form_zero_decodes_as_unattainable():
    from olmo.models.molmo3.molmo3_grounding_formatter import POINT_SN_FLAG_RE

    m = POINT_SN_FLAG_RE.match(" 0")
    assert m is not None and m.group(1) == "0"
    # a 0 must not swallow a following number, or "0" and "0 ..." would be confused
    assert POINT_SN_FLAG_RE.match(" 0 1.0 2.0 3.0").group(1) == "0"


def test_encode_then_decode_round_trips_in_flag_mode():
    """The pair that matters end to end: what the formatter emits, the decode must read back."""
    from olmo.models.molmo3.molmo3_grounding_formatter import POINT_SN_FLAG_RE

    f = _fmt(normal_format="flag")
    coord_str = f.get_coord_string_normal(_NORMAL_PTS, _NORMALS)
    block = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
    got = []
    for group in coord_str.split(block)[1:]:
        rest = re.sub(r"^\s*\d+", "", group)
        m = POINT_SN_FLAG_RE.match(rest)
        got.append(None if m.group(1) == "0" else tuple(round(float(g), 4) for g in m.groups()[2:]))
    assert got == [(-0.1652, -0.9209, -0.3531), None, (0.0, -1.0, 0.0)]
