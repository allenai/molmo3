import numpy as np
import pytest

from olmo.models.molmo3.molmo3_grounding_formatter import token_ids_to_coordinates
from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.message import Points, Points3D, VideoPoints, VideoTracks


# Use image sizes that give exact round-trips: coordinates in [0, size] that are
# multiples of size/1000 survive the scale-to-1000-and-round step without error.
W, H = 1000, 1000


def _fmt():
    return GroundingPreprocessor()


def _mm(n=1, with_timestamps=False, timestamps=None):
    """Build mm_metadata for n images (or 1 video if with_timestamps)."""
    if with_timestamps:
        ts = timestamps if timestamps is not None else [0.0, 1.0, 2.0]
        return [{"image_size": (W, H), "timestamps": ts}]
    return [{"image_size": (W, H)} for _ in range(n)]


def _sorted_coords(extracted):
    return sorted(extracted.coordinates)


# ---------------------------------------------------------------------------
# Points round-trip
# ---------------------------------------------------------------------------

def test_points_single_image_round_trip():
    coords = [(0, 300.0, 400.0), (0, 100.0, 200.0)]
    grounding = Points(coordinates=coords, label="cat")
    mm = _mm(1)

    text = _fmt()(grounding, mm)
    assert "<points" in text and 'coords="' in text and ">cat<" in text

    result = _fmt().extract_grounding(text + "extra text", mm)
    assert len(result.multi_modal) == 1
    extracted = result.multi_modal[0]
    assert isinstance(extracted, Points)

    got = _sorted_coords(extracted)
    expected = sorted(coords)
    for (gi, gx, gy), (ei, ex, ey) in zip(got, expected):
        assert gi == ei
        assert abs(gx - ex) < 1.0
        assert abs(gy - ey) < 1.0


def test_points_single_image_empty():
    grounding = Points(coordinates=[], label="cat")
    text = _fmt()(grounding, _mm(1))
    assert text == ""


def test_points_multi_image_round_trip():
    coords = [(0, 300.0, 400.0), (1, 100.0, 200.0), (1, 500.0, 600.0)]
    grounding = Points(coordinates=coords, label="dog")
    mm = _mm(2)

    text = _fmt()(grounding, mm)
    result = _fmt().extract_grounding(text, mm)
    extracted = result.multi_modal[0]
    assert isinstance(extracted, Points)

    got = _sorted_coords(extracted)
    expected = sorted(coords)
    for (gi, gx, gy), (ei, ex, ey) in zip(got, expected):
        assert gi == ei
        assert abs(gx - ex) < 1.0
        assert abs(gy - ey) < 1.0


# ---------------------------------------------------------------------------
# VideoPoints round-trip
# ---------------------------------------------------------------------------

def test_video_points_round_trip():
    ts = [0.0, 1.5, 3.0]
    coords = [(0, 0.0, 300.0, 400.0), (0, 1.5, 100.0, 200.0)]
    grounding = VideoPoints(coordinates=coords, label="bird")
    mm = _mm(with_timestamps=True, timestamps=ts)

    text = _fmt()(grounding, mm)
    assert "<points" in text and ">bird<" in text

    result = _fmt().extract_grounding(text, mm)
    extracted = result.multi_modal[0]
    assert isinstance(extracted, VideoPoints)

    got = _sorted_coords(extracted)
    expected = sorted(coords)
    for (gi, gt, gx, gy), (ei, et, ex, ey) in zip(got, expected):
        assert gi == ei
        assert abs(gt - et) < 0.1
        assert abs(gx - ex) < 1.0
        assert abs(gy - ey) < 1.0


def test_video_points_same_timestamp_multiple_points():
    coords = [(0, 0.0, 200.0, 300.0), (0, 0.0, 400.0, 500.0)]
    grounding = VideoPoints(coordinates=coords, label="fish")
    mm = _mm(with_timestamps=True, timestamps=[0.0, 1.0])

    text = _fmt()(grounding, mm)
    result = _fmt().extract_grounding(text, mm)
    extracted = result.multi_modal[0]
    assert isinstance(extracted, VideoPoints)
    assert len(extracted.coordinates) == 2


# ---------------------------------------------------------------------------
# VideoTracks round-trip
# ---------------------------------------------------------------------------

def test_video_tracks_round_trip():
    coords = [
        (0, "a", 0.0, 300.0, 400.0),
        (0, "a", 1.0, 310.0, 410.0),
        (0, "b", 0.0, 100.0, 200.0),
        (0, "b", 1.0, 110.0, 210.0),
    ]
    grounding = VideoTracks(coordinates=coords, label="car")
    mm = _mm(with_timestamps=True, timestamps=[0.0, 1.0, 2.0])

    text = _fmt()(grounding, mm)
    assert "<tracks" in text and ">car<" in text

    result = _fmt().extract_grounding(text, mm)
    extracted = result.multi_modal[0]
    assert isinstance(extracted, VideoTracks)
    assert len(extracted.coordinates) == len(coords)

    got_by_ts = {}
    for _, obj, ts_val, x, y in extracted.coordinates:
        got_by_ts.setdefault(round(ts_val, 1), []).append((x, y))
    orig_by_ts = {}
    for _, _, ts_val, x, y in coords:
        orig_by_ts.setdefault(ts_val, []).append((x, y))
    for ts_val, orig_pts in orig_by_ts.items():
        got_pts = got_by_ts[round(ts_val, 1)]
        for (gx, gy), (ex, ey) in zip(sorted(got_pts), sorted(orig_pts)):
            assert abs(gx - ex) < 1.0
            assert abs(gy - ey) < 1.0


def test_video_tracks_object_identity_preserved_across_frames():
    """Same obj_id across timestamps should get the same remapped index."""
    coords = [
        (0, "x", 0.0, 100.0, 100.0),
        (0, "y", 0.0, 500.0, 500.0),
        (0, "x", 1.0, 110.0, 110.0),
        (0, "y", 1.0, 510.0, 510.0),
    ]
    grounding = VideoTracks(coordinates=coords, label="obj")
    mm = _mm(with_timestamps=True, timestamps=[0.0, 1.0])

    text = _fmt()(grounding, mm)
    result = _fmt().extract_grounding(text, mm)
    extracted = result.multi_modal[0]

    by_obj = {}
    for _, obj, ts_val, x, y in extracted.coordinates:
        by_obj.setdefault(obj, []).append((ts_val, x, y))

    assert len(by_obj) == 2
    for frames in by_obj.values():
        assert len(frames) == 2


# ---------------------------------------------------------------------------
# Text structure
# ---------------------------------------------------------------------------

def test_extract_grounding_preserves_surrounding_text():
    grounding = Points(coordinates=[(0, 300.0, 400.0)], label="cat")
    mm = _mm(1)
    point_str = _fmt()(grounding, mm)
    full_text = f"Look here: {point_str} done."

    result = _fmt().extract_grounding(full_text, mm)
    assert "Look here: " in result.text
    assert " done." in result.text
    assert len(result.multi_modal) == 1


def test_extract_grounding_multiple_groundings_in_text():
    fmt = _fmt()
    mm = _mm(1)
    g1 = Points(coordinates=[(0, 100.0, 200.0)], label="cat")
    g2 = Points(coordinates=[(0, 500.0, 600.0)], label="dog")
    text = fmt(g1, mm) + " and " + fmt(g2, mm)

    result = fmt.extract_grounding(text, mm)
    assert len(result.multi_modal) == 2
    assert all(isinstance(g, Points) for g in result.multi_modal)


# Synthetic 300x300 image with a 3x3 patch grid
_MP_W, _MP_H = 300, 300
_MP_NH, _MP_NW = 3, 3
_MP_N = _MP_NH * _MP_NW  # 9 patches


# --- single image ---

# --- include_point_number variants ---

# --- video points ---

# --- video tracks ---

# --- bounding boxes ---

# --- surrounding text preserved ---

# ---------------------------------------------------------------------------
# Multi-image target-id offset (guards the cumsum fix)
# ---------------------------------------------------------------------------
#
# build_pointing_targets_multi_image offsets each image's token ids by the CUMULATIVE
# token count of the PRIOR images. The old bug summed the current image's token count t
# times instead, so it was only correct for single-image (t=0) or equal-sized views. The
# test below uses two DIFFERENT-sized images so the two formulas diverge -- equal-sized
# views hide the bug.

def _grid_image(nh, nw, size):
    """One image entry: nh×nw patch grid, size×size px, token_pooling (nh*nw, 1)."""
    n = nh * nw
    vpm = np.arange(n).reshape(nh, nw)
    tp = np.arange(n).reshape(n, 1)
    return {"vit_patch_mapping": vpm, "token_pooling": tp, "image_size": (size, size)}


def test_molmo_point_multi_image_heterogeneous_target_offset():
    from olmo.models.molmo3.molmo3_grounding_formatter import (
        build_pointing_targets_multi_image, token_ids_to_coordinates,
    )

    img0 = _grid_image(3, 3, 300)   # 9 tokens
    img1 = _grid_image(2, 2, 200)   # 4 tokens
    mm_data = [img0, img1]

    # normalized (0..1) patch-centre points, one per image:
    #   img0 patch (1,1) centre -> (1.5/3, 1.5/3);  img1 patch (1,0) centre -> (0.5/2, 1.5/2)
    points = [(0, 1.5 / 3, 1.5 / 3), (1, 0.5 / 2, 1.5 / 2)]
    targets = build_pointing_targets_multi_image(points, mm_data, location=None)

    # img1's token id must carry img0's 9 tokens as the offset (cumsum), NOT 1*4 (the bug).
    assert targets[1][0] == 2 + 9

    recovered = token_ids_to_coordinates(targets, mm_data, patch_location=None)
    # image indices preserved through encode->decode
    assert recovered[0][0] == 0
    assert recovered[1][0] == 1
    # pixel coords: img0 patch(1,1) centre in 300px = (150,150); img1 patch(1,0) in 200px = (50,150)
    assert abs(recovered[0][1] - 150.0) < 1.0 and abs(recovered[0][2] - 150.0) < 1.0
    assert abs(recovered[1][1] - 50.0) < 1.0 and abs(recovered[1][2] - 150.0) < 1.0


# ---------------------------------------------------------------------------
# molmo2 _build_point_str byte-parity (guards must-fix #1: shared text path)
# ---------------------------------------------------------------------------

def test_build_point_str_molmo2_byte_parity():
    """Stays byte-identical to main for a real label and for "" (both keep the closing tag);
    only label=None uses the label-less form (main emitted a literal 'None' inside the tag)."""
    fmt = _fmt()
    assert fmt._build_point_str("dog", "1 2 3", "points") == '<points coords="1 2 3">dog</points>'
    assert fmt._build_point_str("", "1 2 3", "points") == '<points coords="1 2 3"></points>'
    assert fmt._build_point_str(None, "1 2 3", "points3d") == '<points3d coords="1 2 3">'
    assert fmt._build_point_str("dog", "", "points") == ""


# ---------------------------------------------------------------------------
# 3d point measurability flag: `X Y 1 DIST` measurable / `X Y 0` unmeasurable
# ---------------------------------------------------------------------------

def test_molmo2_points3d_measurability_flag_round_trip():
    """Each point renders its flag, and a `0` point carries no distance; parsing recovers the
    negative sentinel. A label-less grounding (merged point_to_depth) differs from a labelled one
    (3d_pointing) only by the label and closing tag."""
    fmt = GroundingPreprocessor.build("html-v2")  # dist_scale defaults to raw metres
    mm = _mm(1)
    pts = [(0, 500.0, 400.0, 5.2), (0, 600.0, 300.0, -1.0)]

    labelled = fmt(Points3D(pts, label="chair"), mm)
    assert labelled == '<points3d coords="1 1 500 400 1 5.20 2 600 300 0">chair</points3d>'
    assert fmt(Points3D(pts, label=None), mm) == '<points3d coords="1 1 500 400 1 5.20 2 600 300 0">'

    for text in [labelled, fmt(Points3D(pts, label=None), mm)]:
        parsed = fmt.extract_grounding(text, mm).multi_modal[0]
        assert [(round(x, 1), round(y, 1), round(d, 2)) for _, x, y, d in parsed.coordinates] == \
            [(500.0, 400.0, 5.2), (600.0, 300.0, -1.0)]


def test_molmo2_points3d_flag_multi_image():
    """The flag survives the image_sep join, including a `0` immediately before the separator."""
    fmt = GroundingPreprocessor.build("html-v2")
    mm = _mm(2)
    pts = [(0, 500.0, 400.0, 5.2), (0, 600.0, 300.0, -1.0),
           (1, 100.0, 100.0, 3.0), (1, 700.0, 800.0, -1.0)]
    text = fmt(Points3D(pts, label=None), mm)
    assert text == '<points3d coords="1 1 500 400 1 5.20 2 600 300 0;2 3 100 100 1 3.00 4 700 800 0">'
    parsed = fmt.extract_grounding(text, mm).multi_modal[0]
    assert [(int(i), round(d, 2)) for i, _, _, d in parsed.coordinates] == \
        [(0, 5.2), (0, -1.0), (1, 3.0), (1, -1.0)]


# ---------------------------------------------------------------------------
# Generated token ids the image has no room for: skip the point, don't raise,
# and don't shift its payload onto the next point.
# ---------------------------------------------------------------------------

def _mp_mm(n_sub=1):
    """Single 300x300 image with a 3x3 patch grid and `n_sub` pooled patches per token."""
    n = _MP_N
    return [{"vit_patch_mapping": np.arange(n * n_sub).reshape(_MP_NH * n_sub, _MP_NW),
             "token_pooling": np.arange(n * n_sub).reshape(n, n_sub),
             "image_size": (_MP_W, _MP_H)}]


@pytest.mark.parametrize("name,targets,patch_location", [
    ("patch_out_of_range", [[50, 0]], None),
    ("subpatch_out_of_range", [[0, 7]], None),
    ("location_out_of_range", [[0, 0, 99]], 3),
])
def test_token_ids_to_coordinates_skips_out_of_range_ids(name, targets, patch_location):
    """Out-of-range ids must be skipped: raising IndexError (patch/subpatch) or returning a point
    outside the image (location) kills or corrupts a whole eval run."""
    points, kept = token_ids_to_coordinates(
        targets, _mp_mm(n_sub=2), patch_location, return_indices=True)
    assert points == []
    assert kept == []


def test_token_ids_to_coordinates_reports_kept_indices():
    """`kept` identifies the surviving targets so a caller can subset its parallel payload."""
    mm = _mp_mm()
    points, kept = token_ids_to_coordinates([[50, 0], [8, 0]], mm, None, return_indices=True)
    assert len(points) == 1 and kept == [1]
    # the default (no return_indices) shape is unchanged for every other caller
    assert token_ids_to_coordinates([[50, 0], [8, 0]], mm, None) == points
