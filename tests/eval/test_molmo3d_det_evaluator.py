import numpy as np
import torch

from olmo.eval.omni3d_eval import box3d_overlap
from olmo.eval.molmo3d_det_evaluator import (
    build_8_corners_omni3d, Molmo3DDetEvaluator, Molmo3DDetF1Evaluator, Molmo3DDetEasyEvaluator,
    classify_let_matches, let_longitudinal_ratio, omni3d_overall,
)
from olmo.message import Box3D, BoundingBoxes3D, InterleavedText

W, H = 640, 480
K = ((500.0, 0.0, 320.0), (0.0, 500.0, 240.0), (0.0, 0.0, 1.0))
I = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


# ---------------------------------------------------------------------------
# build_8_corners_omni3d — convention self-consistency with box3d_overlap
# ---------------------------------------------------------------------------

def test_build_8_corners_shape_and_iou():
    c = build_8_corners_omni3d((0, 0, 0), (1, 1, 1), np.eye(3))
    assert c.shape == (8, 3)

    def iou(a, b):
        return float(box3d_overlap(torch.as_tensor(a[None], dtype=torch.float32),
                                   torch.as_tensor(b[None], dtype=torch.float32))[0, 0])
    same = build_8_corners_omni3d((0, 0, 0), (1, 1, 1), np.eye(3))
    off = build_8_corners_omni3d((0.5, 0, 0), (1, 1, 1), np.eye(3))
    assert abs(iou(c, same) - 1.0) < 1e-3
    assert abs(iou(c, off) - 1.0 / 3.0) < 1e-3


# ---------------------------------------------------------------------------
# shared builders
# ---------------------------------------------------------------------------

def _gt(center, dims=(1.0, 1.0, 2.0), bbox=(100.0, 100.0, 200.0, 200.0)):
    return {"center_cam": list(center), "dimensions": list(dims),
            "R_cam": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "bbox2D": list(bbox)}


def _pred_box(center, dims=(1.0, 1.0, 2.0), bbox_px=(100.0, 100.0, 200.0, 200.0)):
    x1, y1, x2, y2 = bbox_px
    return Box3D(mm_ix=0, center=tuple(center), size=tuple(dims), rotation=I,
                 bbox_2d=(x1 / W, y1 / H, x2 / W, y2 / H))


def _msg(boxes):
    if not boxes:                                             # no grounding -> no placeholder
        return InterleavedText("<no_object>chair</no_object>", multi_modal=[])
    return InterleavedText(
        "<|PLACEHOLDER|>", multi_modal=[BoundingBoxes3D(boxes, label="chair", K=K)])


def _meta(gt_boxes, ignore_boxes=()):
    return {"image_id": 1, "width": W, "height": H, "K": K, "category": "chair",
            "gt_boxes": gt_boxes, "ignore_boxes": list(ignore_boxes)}


# ---------------------------------------------------------------------------
# Molmo3DDetEvaluator (AP)
# ---------------------------------------------------------------------------

def test_ap_message_based_perfect():
    m = Molmo3DDetEvaluator()([_meta([_gt((0.3, -0.1, 3.0))])],
                              {"messages": [_msg([_pred_box((0.3, -0.1, 3.0))])]}, None)
    assert m["omni3d/AP2D"] > 0.99 and m["omni3d/AP3D"] > 0.9


def test_ap_empty_prediction():
    m = Molmo3DDetEvaluator()([_meta([_gt((0.3, -0.1, 3.0))])], {"messages": [_msg([])]}, None)
    assert m["omni3d/AP2D"] == 0.0 and m["omni3d/AP3D"] == 0.0


def _cat_meta(category, image_id=1):
    return dict(_meta([_gt((0.3, -0.1, 3.0))]), category=category, image_id=image_id)


def test_omni3d50_subset_only_scores_its_categories():
    # A miss on "tram", which is not an Omni3D-50 KITTI category, only counts in the full AP
    metas = [_cat_meta("car"), _cat_meta("tram", image_id=2)]
    msgs = [_msg([_pred_box((0.3, -0.1, 3.0))]), _msg([])]
    m = Molmo3DDetEvaluator(omni3d50_subset="KITTI")(metas, {"messages": msgs}, None)
    assert m["omni3d50/AP3D"] > 0.9 and m["omni3d50_inv/AP3D"] > 0.9
    assert m["omni3d/AP3D"] < 0.6


def test_omni3d_overall_pools_subsets():
    hit, miss = _msg([_pred_box((0.3, -0.1, 3.0))]), _msg([])
    # Both subsets use image id 1, so pooling must keep their images apart: "car" is hit in KITTI
    # and missed in nuScenes, "chair" (Objectron) is hit, and "tram" is not in Omni3D-50
    m = omni3d_overall({
        "KITTI": [(_cat_meta("car"), hit), (_cat_meta("tram"), miss)],
        "nuScenes": [(_cat_meta("car"), miss)],
        "Objectron": [(_cat_meta("chair"), hit)],
    })
    # "car" has one of its two GT boxes found, so the category mean is between 0.5 and 1
    assert 0.5 < m["omni3d50_inv/AP3D"] < 1.0


# ---------------------------------------------------------------------------
# ignore GT: a detection on one is neither a hit nor a false positive
# ---------------------------------------------------------------------------

_HIT = (0.3, -0.1, 3.0)
_IGN = (-0.9, -0.1, 3.0)
_IGN_BBOX = (300.0, 100.0, 400.0, 200.0)


def _ap(meta, boxes):
    return Molmo3DDetEvaluator()([meta], {"messages": [_msg(boxes)]}, None)["omni3d/AP3D"]


def test_ignore_gt_does_not_penalize_a_detection_that_lands_on_it():
    hit = _pred_box(_HIT)
    on_ignored = _pred_box(_IGN, bbox_px=_IGN_BBOX)
    ign = _gt(_IGN, bbox=_IGN_BBOX)

    # The extra box is emitted FIRST: scores tie at 1.0 and the sort is stable, so it outranks
    # the real hit. A trailing false positive cannot lower AP at all -- which is exactly why the
    # measured gain from ignore GT is modest on real data.
    clean = _ap(_meta([_gt(_HIT)]), [hit])
    assert _ap(_meta([_gt(_HIT)]), [on_ignored, hit]) < clean
    # With the ignore row, the same prediction scores as if the extra box were never emitted.
    assert _ap(_meta([_gt(_HIT)], [ign]), [on_ignored, hit]) == clean


def test_ignore_gt_is_not_itself_recallable():
    # Missing an ignored box costs nothing: it is excluded from the positive count.
    assert (_ap(_meta([_gt(_HIT)], [_gt(_IGN, bbox=_IGN_BBOX)]), [_pred_box(_HIT)])
            == _ap(_meta([_gt(_HIT)]), [_pred_box(_HIT)]))


def test_use_ignore_gt_false_keeps_the_old_scoring():
    meta = _meta([_gt(_HIT)], [_gt(_IGN, bbox=_IGN_BBOX)])
    boxes = [_pred_box(_IGN, bbox_px=_IGN_BBOX), _pred_box(_HIT)]
    off = Molmo3DDetEvaluator(use_ignore_gt=False)([meta], {"messages": [_msg(boxes)]}, None)
    assert off["omni3d/AP3D"] == _ap(_meta([_gt(_HIT)]), boxes)


def _two_image_metrics(fp_depth, **kw):
    # Image 1: one correct box at z=3. Image 2: one false positive at `fp_depth`, its GT elsewhere.
    m1 = _meta([_gt(_HIT)])
    m2 = dict(_meta([_gt(_IGN, bbox=_IGN_BBOX)]), image_id=2)
    preds = {"messages": [_msg([_pred_box(_HIT)]), _msg([_pred_box((0.3, -0.1, fp_depth))])]}
    return Molmo3DDetEvaluator(**kw)([m1, m2], preds, None)


def test_inv_depth_ranks_nearer_boxes_first():
    # A nearer false positive outranks the hit under omni3d_inv; tied confidences keep emission order.
    near, far = _two_image_metrics(1.5), _two_image_metrics(6.0)
    assert near["omni3d_inv/AP3D"] < near["omni3d/AP3D"]
    assert far["omni3d_inv/AP3D"] == far["omni3d/AP3D"]


def test_inv_depth_metrics_off_keeps_the_old_keys_only():
    m = _two_image_metrics(1.5, inv_depth_metrics=False)
    assert not any(k.startswith("omni3d_inv/") for k in m)
    assert m["omni3d/AP3D"] == _two_image_metrics(1.5)["omni3d/AP3D"]


def test_inv_depth_metrics_empty_prediction():
    m = Molmo3DDetEvaluator()([_meta([_gt((0.3, -0.1, 3.0))])], {"messages": [_msg([])]}, None)
    assert m["omni3d_inv/AP3D"] == 0.0 and m["omni3d/AP3D"] == 0.0


def test_ap_partial_depth_shift():
    # 3D box pushed back in depth -> low 3D IoU: matches at 0.15, not at 0.50; 2D unchanged.
    m = Molmo3DDetEvaluator()([_meta([_gt((0.3, -0.1, 3.0))])],
                              {"messages": [_msg([_pred_box((0.3, -0.1, 3.6))])]}, None)
    assert m["omni3d/AP2D"] > 0.99
    assert m["omni3d/AP15"] > 0.99
    assert m["omni3d/AP50"] < 0.5


# ---------------------------------------------------------------------------
# Molmo3DDetF1Evaluator (Hungarian match @ IoU threshold)
# ---------------------------------------------------------------------------

def _f1(gt_boxes, pred_boxes, evaluator=None):
    ev = evaluator or Molmo3DDetF1Evaluator()
    out = ev([_meta(gt_boxes)], {"messages": [_msg(pred_boxes)]}, None)
    return {k.split("/")[-1]: round(float(v), 3) for k, v in out.items()}


_NO_POINT_MATCH = {"point_precision": 0.0, "point_recall": 0.0, "point_f1": 0.0}
# The fixtures' placeholder bbox2D isn't the true K-projection of the 3D center (that's only
# used for the box-IoU tests above), so the point-in-box metric never matches here regardless
# of prediction quality — expected 0.0 in every case below, not a signal about correctness.


def test_f1_perfect():
    assert _f1([_gt((0.3, -0.1, 3.0))], [_pred_box((0.3, -0.1, 3.0))]) == \
        {"precision": 1.0, "recall": 1.0, "f1": 1.0, **_NO_POINT_MATCH}


def test_f1_disjoint_miss():
    assert _f1([_gt((0.3, -0.1, 3.0))], [_pred_box((0.3, -0.1, 9.0))]) == \
        {"precision": 0.0, "recall": 0.0, "f1": 0.0, **_NO_POINT_MATCH}


def test_f1_two_gt_one_match():
    r = _f1([_gt((0.3, -0.1, 3.0)), _gt((0.0, 0.0, 4.0))],
            [_pred_box((0.3, -0.1, 3.0)), _pred_box((5.0, 5.0, 9.0))])
    assert r == {"precision": 0.5, "recall": 0.5, "f1": 0.5, **_NO_POINT_MATCH}


def test_f1_false_positive():
    r = _f1([_gt((0.3, -0.1, 3.0))],
            [_pred_box((0.3, -0.1, 3.0)), _pred_box((5.0, 5.0, 9.0))])
    assert r["precision"] == 0.5 and r["recall"] == 1.0 and abs(r["f1"] - 0.667) < 0.01


def test_f1_false_negative():
    r = _f1([_gt((0.3, -0.1, 3.0)), _gt((0.0, 0.0, 4.0))], [_pred_box((0.3, -0.1, 3.0))])
    assert r["precision"] == 1.0 and r["recall"] == 0.5 and abs(r["f1"] - 0.667) < 0.01


def test_f1_threshold():
    # unit cubes offset 0.5 -> IoU ~0.333: miss above it, hit below it (explicit
    # thresholds so this doesn't depend on the default iou_thresh).
    gt = [_gt((0.0, 0.0, 3.0), dims=(1.0, 1.0, 1.0))]
    pred = [_pred_box((0.5, 0.0, 3.0), dims=(1.0, 1.0, 1.0))]
    assert _f1(gt, pred, Molmo3DDetF1Evaluator(iou_thresh=0.5))["f1"] == 0.0
    assert _f1(gt, pred, Molmo3DDetF1Evaluator(iou_thresh=0.3))["f1"] == 1.0


# ---------------------------------------------------------------------------
# LET-style F1 (classify_let_matches, reported by Molmo3DDetEasyEvaluator)
# ---------------------------------------------------------------------------

def _let_item(center, dims=(1.0, 1.0, 1.0)):
    return {"center": tuple(center), "size": tuple(dims), "rotation": I}


def test_let_perfect_and_empty():
    gt = [_let_item((0.3, -0.1, 3.0))]
    r = classify_let_matches(gt, [_let_item((0.3, -0.1, 3.0))])
    assert r["f1"] == 1.0 and abs(r["iou_sum"] - 1.0) < 1e-3
    assert classify_let_matches([], [])["f1"] == 1.0
    assert classify_let_matches([], gt)["f1"] == 0.0
    assert classify_let_matches(gt, [])["f1"] == 0.0


def test_let_forgives_depth_error_along_the_ray():
    # the same box 20% farther along its ray: plain 3D IoU is 0, LET-IoU is 1
    g = np.array([1.0, 0.5, 4.0])
    r = classify_let_matches([_let_item(g)], [_let_item(g * 1.2)])
    assert r["f1"] == 1.0 and r["pred_metrics"][0]["let_iou"] > 0.999


def test_let_depth_gate_rejects_large_range_error():
    g = np.array([1.0, 0.5, 4.0])
    r = classify_let_matches([_let_item(g)], [_let_item(g * 1.5)])
    assert r["f1"] == 0.0 and r["pred_status"] == ["fail1"] and r["stage_tp"] == (0, 0)


def test_let_lateral_error_is_not_forgiven():
    # 0.5 m sideways on a unit cube 3 m out: LET-IoU ~0.32, so it passes 0.25 but not 0.5
    gt, pred = [_let_item((0.0, 0.0, 3.0))], [_let_item((0.5, 0.0, 3.0))]
    assert classify_let_matches(gt, pred, iou3d_thresh=0.25)["f1"] == 1.0
    r = classify_let_matches(gt, pred, iou3d_thresh=0.5)
    assert r["f1"] == 0.0 and r["pred_status"] == ["fail2"] and r["stage_tp"] == (1, 0)


def test_let_ratio_is_along_the_gt_ray():
    # range along the GT ray, not z: a point at the GT's range but off to the side projects short
    assert abs(let_longitudinal_ratio((0.0, 0.0, 5.0), (0.0, 0.0, 5.0)) - 1.0) < 1e-9
    assert abs(let_longitudinal_ratio((3.0, 0.0, 4.0), (0.0, 0.0, 5.0)) - 0.8) < 1e-9


def test_let_metrics_end_to_end():
    ev = Molmo3DDetEasyEvaluator()
    metas = [_meta([_gt((0.3, -0.1, 3.0))]), _meta([]), _meta([])]
    msgs = [_msg([_pred_box((0.3 * 1.1, -0.1 * 1.1, 3.3))]), _msg([]), _msg([_pred_box((0.0, 0.0, 3.0))])]
    out = ev(metas, {"messages": msgs}, None)
    assert abs(out["let3d/f1"] - 2 / 3) < 1e-6
    assert out["let3d/f1_gt1"] == 1.0 and out["let3d/f1_gt0"] == 0.5
    assert out["let3d/miss_exists"] == 0.5 and out["let3d/miss_all"] == 0.0
    assert out["let3d/mean_iou"] > 0.999


def test_let_metrics_off_keeps_the_old_keys_only():
    metas, msgs = [_meta([_gt((0.3, -0.1, 3.0))])], [_msg([_pred_box((0.3, -0.1, 3.0))])]
    on = Molmo3DDetEasyEvaluator()(metas, {"messages": msgs}, None)
    off = Molmo3DDetEasyEvaluator(let_metrics=False)(metas, {"messages": msgs}, None)
    assert all(k.startswith("easy3d/") for k in off)
    assert {k: v for k, v in on.items() if k.startswith("easy3d/")} == off
    assert on["let3d/f1"] == 1.0
