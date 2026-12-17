import math

import numpy as np
import pytest

from olmo.models.molmo2.grounding_formatter import Boxes2d3dCodec, Boxes3dCodec, PointsBoxes3dCodec

CODECS = [Boxes2d3dCodec, Boxes3dCodec, PointsBoxes3dCodec]
_ids = [c.TAG for c in CODECS]


def _anno(center, dims, R, bbox2d=(100.0, 100.0, 200.0, 200.0)):
    # ``bbox2D`` is only consumed by Boxes2d3dCodec; the 3D-only codecs ignore it. One anno
    # carrying every field therefore works as input to every codec's ``encode``.
    return {"center_cam": center, "dimensions": dims, "R_cam": np.asarray(R, dtype=np.float64),
            "bbox2D": bbox2d}


def _wrap(codec, coords, label="o"):
    """encode() now returns only the coord string; the tag + label are added by the caller
    (the GroundingPreprocessor in production). decode() still parses the full tag."""
    return f'<{codec.TAG} coords="{coords}">{label}</{codec.TAG}>'


def _rt(codec, annos, w, h, K):
    """encode -> wrap -> decode; returns the decoded boxes (all codecs share this interface)."""
    return codec.decode(_wrap(codec, codec.encode(annos, w, h, K)), w, h, K)[0]["boxes"]


# ---------------------------------------------------------------------------
# roundtrip: encode -> decode recovers geometry (within quantization) — all codecs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("codec", CODECS, ids=_ids)
def test_roundtrip_recovers_geometry(codec):
    w, h = 640, 480
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    center = (0.3, -0.1, 3.0)
    dec = _rt(codec, [_anno(center, (1.0, 1.0, 2.0), np.eye(3))], w, h, K)[0]
    assert np.allclose(dec["center"], center, atol=1e-2)
    assert dec["dims_whl"] == [1.0, 1.0, 2.0]
    assert np.allclose(dec["R"], np.eye(3), atol=1e-6)
    # only <boxes2d3d> carries a 2D box; the 3D-only formats decode bbox2d as None
    assert (dec["bbox2d"] is not None) == (codec is Boxes2d3dCodec)


@pytest.mark.parametrize("codec", CODECS, ids=_ids)
def test_roundtrip_offcenter_principal_point(codec):
    # K-dependent codecs must use the real cx/cy; boxes3d ignores K but still round-trips.
    w, h = 640, 480
    K = np.array([[500.0, 0, 400.0], [0, 510.0, 200.0], [0, 0, 1]])   # off-center
    center = (0.42, 0.17, 4.5)
    dec = _rt(codec, [_anno(center, (1.0, 1.0, 1.0), np.eye(3), (250., 150., 330., 250.))], w, h, K)[0]
    assert np.allclose(dec["center"], center, atol=1e-2)


@pytest.mark.parametrize("codec", CODECS, ids=_ids)
def test_roundtrip_log_z(codec):
    w, h = 640, 480
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    for z in (0.5, 1.0, 7.3, 25.0):
        dec = _rt(codec, [_anno((0.0, 0.0, z), (1, 1, 1), np.eye(3), (300, 200, 340, 260))], w, h, K)[0]
        assert abs(dec["center"][2] - z) < 1e-2


@pytest.mark.parametrize("codec", CODECS, ids=_ids)
def test_roundtrip_canonicalizes_w_gt_l(codec):
    # W > L is swapped (Ry90) by the shared canonicalization; decode recovers dims + rotation.
    w = h = 1000
    K = ((1000.0, 0.0, 500.0), (0.0, 1000.0, 500.0), (0.0, 0.0, 1.0))
    dec = _rt(codec, [_anno((0.5, 0.5, 2.0), (2.0, 1.0, 1.0), np.eye(3), (100, 100, 300, 300))], w, h, K)[0]
    assert dec["dims_whl"] == [1.0, 1.0, 2.0]                       # swapped to W<=L
    # identity + Ry90 -> columns: x'=-z, z'=x
    assert np.allclose(dec["R"], np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), atol=1e-6)


@pytest.mark.parametrize("codec", CODECS, ids=_ids)
def test_roundtrip_sorts_near_to_far_and_indexes(codec):
    w = h = 1000
    K = ((1000.0, 0.0, 500.0), (0.0, 1000.0, 500.0), (0.0, 0.0, 1.0))
    boxes = [_anno((0, 0, 5.0), (1, 1, 1), np.eye(3), (400, 400, 600, 600)),
             _anno((0, 0, 2.0), (1, 1, 1), np.eye(3), (300, 300, 700, 700))]   # given far-first
    dec = _rt(codec, boxes, w, h, K)
    assert [round(b["center"][2], 2) for b in dec] == [2.0, 5.0]   # emitted near->far
    assert [b["idx"] for b in dec] == [1, 2]


# ---------------------------------------------------------------------------
# encode: exact token layout (locks each format; the layouts differ per codec)
# ---------------------------------------------------------------------------

def test_boxes2d3d_encode_exact_tokens():
    # 1000x1000 image + centered K makes every quantized value exact.
    w = h = 1000
    K = ((1000.0, 0.0, 500.0), (0.0, 1000.0, 500.0), (0.0, 0.0, 1.0))
    # idx x1 y1 x2 y2  Δu Δv  logZ  W H L  r1..r6
    #  projected center = (750, 750); bbox center = (200, 300); Δ = (550, 450); logZ = ln(2)
    out = Boxes2d3dCodec.encode([_anno((0.5, 0.5, 2.0), (1.0, 1.0, 2.0), np.eye(3),
                                       (100.0, 200.0, 300.0, 400.0))], w, h, K)
    assert out == (
        '1 100 200 300 400 550 450 0.693 '
        '1.00 1.00 2.00 1.00 0.00 0.00 0.00 1.00 0.00'
    )
    assert Boxes2d3dCodec.TOKENS_PER_BOX == 17 and Boxes2d3dCodec.NEEDS_K is True


def test_boxes3d_encode_exact_tokens():
    # idx X Y logZ W H L r1..r6  (13 tokens); X, Y raw meters, no bbox, no delta.
    out = Boxes3dCodec.encode([_anno((0.30, -0.10, 2.0), (1.0, 1.0, 2.0), np.eye(3))],
                              None, None, None)
    assert out == (
        '1 0.30 -0.10 0.693 '
        '1.00 1.00 2.00 1.00 0.00 0.00 0.00 1.00 0.00'
    )
    assert Boxes3dCodec.TOKENS_PER_BOX == 13 and Boxes3dCodec.NEEDS_K is False


def test_pointsboxes3d_encode_projects_center_to_point():
    # idx x y logZ W H L r1..r6 (13 tokens); x, y = [0,1000] image-plane projection of center.
    w = h = 1000
    K = ((1000.0, 0.0, 500.0), (0.0, 1000.0, 500.0), (0.0, 0.0, 1.0))
    # center (0.5, 0.5, 2.0): u = 1000*0.5/2 + 500 = 750 -> token 750; logZ = ln(2)
    out = PointsBoxes3dCodec.encode([_anno((0.5, 0.5, 2.0), (1.0, 1.0, 2.0), np.eye(3))],
                                    w, h, K)
    assert out == (
        '1 750 750 0.693 '
        '1.00 1.00 2.00 1.00 0.00 0.00 0.00 1.00 0.00'
    )
    assert PointsBoxes3dCodec.TOKENS_PER_BOX == 13 and PointsBoxes3dCodec.NEEDS_K is True


def test_boxes2d3d_recovers_2d_bbox():
    # The 2D-box channel is unique to <boxes2d3d>: check it round-trips (normalized [0,1000]).
    w, h = 640, 480
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    dec = _rt(Boxes2d3dCodec, [_anno((0.3, -0.1, 3.0), (1, 1, 2), np.eye(3),
                                     (100.0, 100.0, 200.0, 200.0))], w, h, K)[0]
    assert dec["bbox2d"] == [156, 208, 312, 417]  # (100/640, 100/480, ...) * 1000


def test_boxes3d_decodes_without_K():
    # boxes3d is the only format whose decode needs no intrinsics at all.
    text = _wrap(Boxes3dCodec,
                 Boxes3dCodec.encode([_anno((0.42, -0.17, 4.5), (1, 1, 1), np.eye(3))], None, None, None))
    dec = Boxes3dCodec.decode(text, None, None, None)[0]["boxes"][0]
    assert np.allclose(dec["center"], (0.42, -0.17, 4.5), atol=1e-2)


# ---------------------------------------------------------------------------
# decode: structure, multiple tags, partial tokens, tag isolation
# ---------------------------------------------------------------------------

def test_decode_multiple_tags_labels_and_spans():
    w = h = 640
    K = ((500.0, 0.0, 320.0), (0.0, 500.0, 240.0), (0.0, 0.0, 1.0))
    t1 = _wrap(Boxes2d3dCodec,
               Boxes2d3dCodec.encode([_anno((0.1, 0.0, 3.0), (1, 1, 1), np.eye(3), (100, 100, 200, 200))],
                                     w, h, K), "chair")
    t2 = _wrap(Boxes2d3dCodec,
               Boxes2d3dCodec.encode([_anno((0.0, 0.1, 4.0), (1, 1, 1), np.eye(3), (300, 300, 400, 400))],
                                     w, h, K), "table")
    text = f"here {t1} and {t2} done"
    parsed = Boxes2d3dCodec.decode(text, w, h, K)
    assert [p["label"] for p in parsed] == ["chair", "table"]
    assert all(len(p["boxes"]) == 1 for p in parsed)
    for p in parsed:
        s, e = p["span"]
        assert text[s:e].startswith("<boxes2d3d") and text[s:e].endswith("</boxes2d3d>")


def test_decode_no_tags_returns_empty():
    assert Boxes2d3dCodec.decode("no boxes here", 640, 480, np.eye(3)) == []


def test_decode_ignores_trailing_partial_box():
    w = h = 640
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    full = _wrap(Boxes2d3dCodec,
                 Boxes2d3dCodec.encode([_anno((0.1, 0.0, 3.0), (1, 1, 1), np.eye(3), (100, 100, 200, 200))],
                                       w, h, K), "x")
    # append 3 stray tokens inside the coords -> incomplete second box, must be dropped
    tampered = full.replace('">x', ' 9 9 9">x')
    assert len(Boxes2d3dCodec.decode(tampered, w, h, K)[0]["boxes"]) == 1


def test_tags_do_not_cross_match():
    # Each codec's regex must match only its own tag.
    K = ((500., 0, 320), (0, 500., 240), (0, 0, 1))
    anno = _anno((0.0, 0.0, 2.0), (1, 1, 1), np.eye(3), (10, 10, 40, 40))
    texts = {c: _wrap(c, c.encode([anno], 640, 480, K)) for c in CODECS}
    for codec in CODECS:
        for other, text in texts.items():
            if other is not codec:
                assert codec.decode(text, 640, 480, K) == [], f"{codec.TAG} matched {other.TAG}"


# ---------------------------------------------------------------------------
# rotation: 6d <-> matrix (shared static methods)
# ---------------------------------------------------------------------------

def test_rotation_6d_matrix_roundtrip_is_so3():
    theta = 0.7
    Rz = np.array([[math.cos(theta), -math.sin(theta), 0],
                   [math.sin(theta),  math.cos(theta), 0],
                   [0, 0, 1.0]])
    R = Boxes2d3dCodec._rotation_6d_to_matrix(Boxes2d3dCodec._matrix_to_rotation_6d(Rz))
    assert np.allclose(R, Rz, atol=1e-9)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9


def test_decoded_rotation_always_orthonormal():
    # Even from noisy tokens the Gram-Schmidt decode yields a valid rotation.
    R = Boxes2d3dCodec._rotation_6d_to_matrix([0.9, 0.1, 0.0, 0.05, 0.8, 0.2])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
