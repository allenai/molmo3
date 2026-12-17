"""molmo3's point and track render paths.

`VideoTracks` renders exactly like `Points`/`VideoPoints` apart from the tag and the object ids it
carries per point, so these pin both shapes against the same expectations -- the sort, the
trailing `<|POINT_PATCH|>` and the stop row -- and in particular that an
object id follows its own point through the patch-order sort.
"""
import numpy as np
import pytest

from olmo.message import BoundingBoxes3D, Points, VideoPoints, VideoTracks
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor

NH = NW = 3
N = NH * NW
F = 3
SIZE = 300
PATCH_LOCATION = 4

# a patch is 100px and splits into 4x4 sub-cells, so sub-cell centres round-trip exactly
P0 = (62.5, 62.5)
P1 = (237.5, 212.5)
P2 = (162.5, 112.5)

BLOCK = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"


def mm_video():
    return [dict(vit_patch_mapping=np.arange(F * N).reshape(F, NH, NW),
                 token_pooling=np.arange(F * N).reshape(F * N, 1),
                 timestamps=np.array([0.0, 1.0, 2.0]),
                 image_size=(SIZE, SIZE))]


def mm_image():
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW),
                 token_pooling=np.arange(N).reshape(N, 1),
                 image_size=(SIZE, SIZE))]


def fmt(**kw):
    kw.setdefault("include_point_number", "no_space_id_last")
    kw.setdefault("patch_location", PATCH_LOCATION)
    return Molmo3GroundingPreprocessor(**kw)


def labels(out):
    return out.other_data["point_labels"].tolist()


def test_points_render():
    out = fmt()(Points([(0, *P0), (0, *P1)], label="cat"), mm_image())
    assert out.tokens == f'<points coords="{BLOCK}1{BLOCK}2<|POINT_PATCH|>">cat</points>'
    assert labels(out) == [[0, 0, 10, 1, 0, 1], [8, 0, 4, 1, 0, 1], [0, -1, -1, 1, 8, 0]]


def test_video_points_render():
    out = fmt()(VideoPoints([(0, 0.0, *P0), (0, 1.0, *P1)], label="cat"), mm_video())
    assert out.tokens == f'<points coords="{BLOCK}1{BLOCK}2<|POINT_PATCH|>">cat</points>'
    assert labels(out) == [[0, 0, 10, 1, 0, 1], [17, 0, 4, 1, 0, 1], [0, -1, -1, 1, 17, 0]]


def test_video_tracks_render_matches_points_but_for_tag_and_ids():
    """Same targets as the VideoPoints case; only the tag and the emitted ids differ."""
    out = fmt()(VideoTracks([(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat"), mm_video())
    assert out.tokens == f'<tracks coords="{BLOCK}5{BLOCK}7<|POINT_PATCH|>">cat</tracks>'
    assert labels(out) == [[0, 0, 10, 1, 0, 1], [17, 0, 4, 1, 0, 1], [0, -1, -1, 1, 17, 0]]


def test_track_ids_follow_their_point_through_the_sort():
    """Points are emitted in patch order; each id must be reordered with its own point.

    Ids 9/2/4 sit on P1/P0/P2, which sort to P0, P2, P1 -- so the ids must come out 2, 4, 9.
    """
    out = fmt()(VideoTracks([(0, 9, 0.0, *P1), (0, 2, 0.0, *P0), (0, 4, 0.0, *P2)], label="cat"),
                mm_video())
    assert out.tokens == (f'<tracks coords="{BLOCK}2{BLOCK}4{BLOCK}9<|POINT_PATCH|>">'
                          f'cat</tracks>')
    assert labels(out) == [[0, 0, 10, 1, 0, 1], [4, 0, 8, 1, 0, 1],
                           [8, 0, 4, 1, 4, 1], [0, -1, -1, 1, 8, 0]]


def test_track_input_order_does_not_change_the_render():
    a = fmt()(VideoTracks([(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat"), mm_video())
    b = fmt()(VideoTracks([(0, 7, 1.0, *P1), (0, 5, 0.0, *P0)], label="cat"), mm_video())
    assert a.tokens == b.tokens
    assert labels(a) == labels(b)


def test_tracks_render():
    out = fmt()(VideoTracks([(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat"), mm_video())
    assert out.tokens == f'<tracks coords="{BLOCK}5{BLOCK}7<|POINT_PATCH|>">cat</tracks>'


@pytest.mark.parametrize("grounding,tag", [
    (VideoTracks([], label="cat"), "tracks"),
    (VideoPoints([], label="cat"), "points"),
    (Points([], label="cat"), "points"),
])
def test_empty_renders_as_an_empty_list(grounding, tag):
    mm = mm_image() if isinstance(grounding, Points) else mm_video()
    out = fmt(zero_entities_as_empty_list=True)(grounding, mm)
    assert out.tokens == f'<{tag} coords="<|POINT_PATCH|>">cat</{tag}>'
    assert labels(out) == [[0, -1, -1, 1, 0, 0]]


@pytest.mark.parametrize("grounding", [VideoTracks([], label="cat"), VideoPoints([], label="cat")])
def test_empty_without_the_empty_list_flag_is_plain_text(grounding):
    assert fmt()(grounding, mm_video()) == "There are none."


# --------------------------------------------------------------------------- #
# format_as="box3d": a track whose per-entity payload is a whole box
# --------------------------------------------------------------------------- #
def render_box3d(monkeypatch, grounding):
    import olmo.models.molmo3.molmo3_grounding_formatter as G
    monkeypatch.setattr(G, "random_box3d_text", lambda: "B")
    np.random.seed(0)
    out = fmt()(grounding, mm_video())
    return out.tokens.text, out


def supervised_rows(out):
    """Only the real-point rows; the pseudo centres come from a jittered copy."""
    return [r for r in out.other_data["point_labels"].tolist() if r[3] == 1]


BOX = f"{BLOCK}<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>B "


def test_video_points_box3d_is_unchanged(monkeypatch):
    txt, _ = render_box3d(monkeypatch, VideoPoints(
        [(0, 0.0, *P0), (0, 1.0, *P1)], label="cat", format_as="box3d"))
    assert txt == f'<box3d coords="{BOX}{BOX}<|POINT_PATCH|>">cat</box3d>'


def test_video_tracks_box3d_renders_like_a_track_with_boxes(monkeypatch):
    """Same tag, ids and stop token as a plain track; each point block becomes a whole box."""
    txt, out = render_box3d(monkeypatch, VideoTracks(
        [(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat", format_as="box3d"))
    assert txt == f'<tracks coords="{BOX}5{BOX}7<|POINT_PATCH|>">cat</tracks>'
    assert supervised_rows(out) == [[0, 0, 10, 1, 0, 1], [17, 0, 4, 1, 0, 1],
                                    [0, -1, -1, 1, 17, 0]]


def test_track_box3d_ids_follow_their_box_through_the_sort(monkeypatch):
    a, _ = render_box3d(monkeypatch, VideoTracks(
        [(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat", format_as="box3d"))
    b, _ = render_box3d(monkeypatch, VideoTracks(
        [(0, 7, 1.0, *P1), (0, 5, 0.0, *P0)], label="cat", format_as="box3d"))
    assert a == b


def test_track_box3d_empty(monkeypatch):
    import olmo.models.molmo3.molmo3_grounding_formatter as G
    monkeypatch.setattr(G, "random_box3d_text", lambda: "B")
    g = VideoTracks([], label="cat", format_as="box3d")
    assert fmt()(g, mm_video()) == "There are none."
    out = fmt(zero_entities_as_empty_list=True)(g, mm_video())
    assert out.tokens.text == '<tracks coords="<|POINT_PATCH|>">cat</tracks>'


# --------------------------------------------------------------------------- #
# the DataFormatter picks `format_as` off the example
# --------------------------------------------------------------------------- #
def track_example(style="video_point_track_per_frame", initial_points=None):
    """The message a video-track dataset hands the formatter, with a decoded video's timestamps."""
    ex = dict(
        style=style,
        label="cat",
        sampling_fps=1,
        width=SIZE, height=SIZE,
        points=[{"frame": 0, "time": 0.0, "points": {0: {"point": P0, "occluded": False}}},
                {"frame": 1, "time": 1.0, "points": {0: {"point": P1, "occluded": False}}}],
        video={"timestamps": np.array([0.0, 1.0, 2.0]), "target_fps": 1},
    )
    return ex


@pytest.mark.parametrize("style,format_as", [
    ("video_point_track_per_frame", None), ("video_box3d_track_per_frame", "box3d")])
def test_data_formatter_sets_format_as_from_the_style(style, format_as):
    from olmo.data.data_formatter import DataFormatter
    _, answer = DataFormatter().format_video_object_track_points(
        track_example(style), True, np.random.RandomState(0))
    tracks = [o for o in answer.multi_modal if isinstance(o, VideoTracks)]
    assert len(tracks) == 1
    assert tracks[0].format_as == format_as


# --------------------------------------------------------------------------- #
# a box3d track decodes back into 3D boxes, not points
# --------------------------------------------------------------------------- #
def box3d_round_trip(f, tracks, edit=None):
    """Render a box3d track, then decode it the way `post_process` does."""
    np.random.seed(0)
    out = f(tracks, mm_video())
    target_ids = [[r[0], r[1], r[2]] for r in out.other_data["point_labels"][:-1]]
    text = out.tokens.text if hasattr(out.tokens, "text") else out.tokens
    if edit is not None:
        text = edit(text)
    return f.extract_grounding(text, mm_video(), target_ids, [])


@pytest.mark.parametrize("box3d_format", ["plain", "flag"])
@pytest.mark.parametrize("include_point_number",
                         ["no_space", "no_space_id_last", "space_id_last", "with_space"])
def test_box3d_track_decodes_to_boxes_carrying_their_track_id(include_point_number, box3d_format):
    """Each box keeps its own track id, not the leading digit of its depth."""
    f = fmt(include_point_number=include_point_number, box3d_format=box3d_format)
    decoded = box3d_round_trip(f, VideoTracks(
        [(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat", format_as="box3d"))
    boxes3d = [o for o in decoded.multi_modal if isinstance(o, BoundingBoxes3D)]
    assert len(boxes3d) == 1 and boxes3d[0].label == "cat"
    assert not [o for o in decoded.multi_modal if isinstance(o, VideoTracks)]
    coords = boxes3d[0].coordinates
    assert [b.object_id for b in coords] == [5, 7]
    assert [b.time for b in coords] == [0.0, 1.0]
    assert [b.reference_point_2d for b in coords] == [P0, P1]
    assert all(b.depth > 0 and len(b.size) == 3 for b in coords)


def test_box3d_track_box_without_numbers_is_dropped_and_ids_stay_aligned():
    center = "<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"

    def strip_first_box(text):
        head, rest = text.split(center, 1)
        # keep only the id, which sits right before the next `<|POINT_PATCH|>`
        return head + center + rest[rest.index("<|POINT_PATCH|>") - 1:]

    decoded = box3d_round_trip(fmt(), VideoTracks(
        [(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat", format_as="box3d"), strip_first_box)
    (boxes3d,) = [o for o in decoded.multi_modal if isinstance(o, BoundingBoxes3D)]
    assert [(b.object_id, b.time) for b in boxes3d.coordinates] == [(7, 1.0)]


def test_a_plain_track_still_decodes_as_points():
    decoded = box3d_round_trip(fmt(), VideoTracks(
        [(0, 5, 0.0, *P0), (0, 7, 1.0, *P1)], label="cat"))
    (tracks,) = [o for o in decoded.multi_modal if isinstance(o, VideoTracks)]
    assert [(oid, t) for _, oid, t, _, _ in tracks.coordinates] == [(5, 0.0), (7, 1.0)]
    assert not [o for o in decoded.multi_modal if isinstance(o, BoundingBoxes3D)]
