import numpy as np

from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.message import Box3D, BoundingBoxes3D, Points

W, H = 640, 480
K = ((500.0, 0.0, 320.0), (0.0, 500.0, 240.0), (0.0, 0.0, 1.0))


def _bboxes3d(coords):
    return [m for m in coords if isinstance(m, BoundingBoxes3D)]


def test_extract_grounding_3d_roundtrip():
    box = Box3D(mm_ix=0, center=(0.3, -0.1, 3.0), size=(1.0, 1.0, 2.0),
                rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bbox_2d=(100.0, 100.0, 200.0, 200.0))
    g = BoundingBoxes3D([box], label="chair", K=K)
    gp = GroundingPreprocessor()
    text = gp(g, [{"image_size": (W, H)}])                     # encode
    il = gp.extract_grounding(text, [{"image_size": (W, H), "K": K}])   # decode

    b3d = _bboxes3d(il.multi_modal)
    assert b3d and b3d[0].label == "chair" and len(b3d[0].coordinates) == 1
    d = b3d[0].coordinates[0]
    assert np.allclose(d.center, (0.3, -0.1, 3.0), atol=3e-3)
    assert tuple(d.size) == (1.0, 1.0, 2.0)
    assert np.allclose(np.array(d.rotation), np.eye(3), atol=1e-6)
    assert np.allclose(d.bbox_2d, (100 / W, 100 / H, 200 / W, 200 / H), atol=1e-3)


def test_extract_grounding_3d_no_K_skips():
    box = Box3D(mm_ix=0, center=(0.3, -0.1, 3.0), size=(1.0, 1.0, 2.0),
                rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bbox_2d=(100.0, 100.0, 200.0, 200.0))
    g = BoundingBoxes3D([box], label="chair", K=K)
    gp = GroundingPreprocessor()
    text = gp(g, [{"image_size": (W, H)}])
    il = gp.extract_grounding(text, [{"image_size": (W, H)}])   # no K -> can't recover 3D
    assert not _bboxes3d(il.multi_modal)                        # tag left as text


def test_extract_grounding_3d_multibox_near_to_far():
    boxes = [
        Box3D(mm_ix=0, center=(0.2, 0.0, 5.0), size=(1.0, 1.0, 1.0),
              rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bbox_2d=(300.0, 200.0, 360.0, 260.0)),
        Box3D(mm_ix=0, center=(0.1, 0.0, 2.0), size=(0.5, 1.0, 0.5),
              rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bbox_2d=(310.0, 210.0, 350.0, 250.0)),
    ]
    g = BoundingBoxes3D(boxes, label="obj", K=K)
    gp = GroundingPreprocessor()
    il = gp.extract_grounding(gp(g, [{"image_size": (W, H)}]), [{"image_size": (W, H), "K": K}])
    coords = _bboxes3d(il.multi_modal)[0].coordinates
    assert [round(c.center[2], 2) for c in coords] == [2.0, 5.0]   # near-to-far


def test_extract_grounding_boxes3d_no_2d_box_no_K():
    # box3d_format="boxes3d" -> <boxes3d>: emitted directly, decodes with NO K in metadata.
    box = Box3D(mm_ix=0, center=(0.3, -0.1, 3.0), size=(1.0, 1.0, 2.0),
                rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)))          # no bbox_2d
    g = BoundingBoxes3D([box], label="chair", K=K)
    gp = GroundingPreprocessor(box3d_format="boxes3d")
    text = gp(g, [{"image_size": (W, H)}])
    assert "<boxes3d " in text and "<boxes2d3d" not in text
    il = gp.extract_grounding(text, [{"image_size": (W, H)}])        # NO K -> still recovers 3D
    b3d = _bboxes3d(il.multi_modal)
    assert b3d
    d = b3d[0].coordinates[0]
    assert d.bbox_2d is None
    assert np.allclose(d.center, (0.3, -0.1, 3.0), atol=1e-2)
    assert tuple(d.size) == (1.0, 1.0, 2.0)


def test_extract_grounding_pointsboxes3d():
    # box3d_format="pointsboxes3d" -> <pointsboxes3d>: 2D-point projection + logZ, needs K.
    box = Box3D(mm_ix=0, center=(0.42, -0.17, 4.5), size=(1.0, 1.0, 2.0),
                rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    g = BoundingBoxes3D([box], label="chair", K=K)
    gp = GroundingPreprocessor(box3d_format="pointsboxes3d")
    text = gp(g, [{"image_size": (W, H)}])
    assert "<pointsboxes3d " in text
    # needs K to decode: no K -> tag left as text
    assert not _bboxes3d(gp.extract_grounding(text, [{"image_size": (W, H)}]).multi_modal)
    il = gp.extract_grounding(text, [{"image_size": (W, H), "K": K}])
    b3d = _bboxes3d(il.multi_modal)
    assert b3d
    d = b3d[0].coordinates[0]
    assert d.bbox_2d is None
    assert np.allclose(d.center, (0.42, -0.17, 4.5), atol=1e-2)


def test_extract_grounding_points_still_works():
    gp = GroundingPreprocessor()
    mm = [{"image_size": (W, H)}]
    text = gp(Points([(0, 320.0, 240.0)], label="cat"), mm)
    il = gp.extract_grounding(text, mm)
    pts = [m for m in il.multi_modal if isinstance(m, Points)]
    assert pts
    ix, x, y = pts[0].coordinates[0]
    assert ix == 0 and abs(x - 320) < 1 and abs(y - 240) < 1
