import math

import numpy as np
import torch
from pycocotools.coco import COCO

from olmo.eval.omni3d_eval import Omni3Deval, box3d_overlap
from olmo.eval.molmo3d_det_evaluator import build_8_corners_omni3d


def _corners(center=(0.0, 0.0, 0.0), dims=(1.0, 1.0, 1.0), R=None):
    R = np.eye(3) if R is None else R
    return build_8_corners_omni3d(center, dims, R)


def _iou(a, b) -> float:
    ta = torch.as_tensor(a[None], dtype=torch.float32)
    tb = torch.as_tensor(b[None], dtype=torch.float32)
    return float(box3d_overlap(ta, tb)[0, 0])


def _ry(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


# ---------------------------------------------------------------------------
# box3d_overlap — exact 3D IoU
# ---------------------------------------------------------------------------

def test_box3d_overlap_identical():
    assert abs(_iou(_corners(), _corners()) - 1.0) < 1e-3


def test_box3d_overlap_disjoint():
    assert _iou(_corners(), _corners(center=(2.0, 0.0, 0.0))) < 1e-6


def test_box3d_overlap_half_offset():
    # unit cubes offset 0.5 on one axis -> inter 0.5, union 1.5 -> 1/3
    assert abs(_iou(_corners(), _corners(center=(0.5, 0.0, 0.0))) - 1.0 / 3.0) < 1e-3


def test_box3d_overlap_contained():
    # unit cube inside a 2x cube -> inter 1, union 8 -> 0.125
    assert abs(_iou(_corners(), _corners(dims=(2.0, 2.0, 2.0))) - 0.125) < 1e-3


def test_box3d_overlap_rotated_45():
    # unit cube vs its 45deg-about-Y rotation: X-Z square rotated 45 -> IoU ~0.7071
    assert abs(_iou(_corners(), _corners(R=_ry(math.radians(45)))) - 0.7071) < 0.03


def test_box3d_overlap_shape():
    dt = torch.as_tensor(np.stack([_corners(), _corners((0.5, 0, 0)), _corners((2, 0, 0))]),
                         dtype=torch.float32)
    gt = torch.as_tensor(np.stack([_corners(), _corners((0.5, 0, 0))]), dtype=torch.float32)
    assert tuple(box3d_overlap(dt, gt).shape) == (3, 2)


# ---------------------------------------------------------------------------
# Omni3Deval — AP over a synthetic COCO GT/Dt
# ---------------------------------------------------------------------------

def _gt_anno(ann_id, img_id, cid, center, dims, R, bbox_xywh):
    return {
        "id": ann_id, "image_id": img_id, "category_id": cid,
        "bbox": list(bbox_xywh), "area": float(bbox_xywh[2] * bbox_xywh[3]), "iscrowd": 0,
        "bbox3D": build_8_corners_omni3d(center, dims, R).tolist(),
        "depth": float(center[2]), "ignore2D": 0, "ignore3D": 0,
    }


def _dt(img_id, cid, center, dims, R, bbox_xywh, score=1.0):
    return {
        "image_id": img_id, "category_id": cid, "bbox": list(bbox_xywh), "score": score,
        "bbox3D": build_8_corners_omni3d(center, dims, R).tolist(), "depth": float(center[2]),
    }


def _coco_gt(annos):
    gt = COCO()
    gt.dataset = {
        "images": [{"id": 1, "width": 640, "height": 480}],
        "categories": [{"id": 0, "name": "obj"}],
        "annotations": annos,
    }
    gt.createIndex()
    return gt


def _run(gt, dt_list, mode):
    ev = Omni3Deval(gt, gt.loadRes(dt_list), iouType="bbox", mode=mode)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev.stats


def test_omni3deval_perfect_match():
    R = np.eye(3)
    center, dims, bbox = (0.0, 0.0, 3.0), (1.0, 1.0, 1.0), (10, 10, 40, 40)
    gt = _coco_gt([_gt_anno(1, 1, 0, center, dims, R, bbox)])
    dt = [_dt(1, 0, center, dims, R, bbox)]
    assert _run(gt, dt, "2D")[0] > 0.99
    assert _run(gt, dt, "3D")[0] > 0.99


def test_omni3deval_partial_3d():
    # same 2D box, 3D center offset 0.5 -> 3D IoU ~0.333: matches at 0.15, not at 0.50.
    R = np.eye(3)
    dims, bbox = (1.0, 1.0, 1.0), (10, 10, 40, 40)
    gt = _coco_gt([_gt_anno(1, 1, 0, (0.0, 0.0, 3.0), dims, R, bbox)])
    dt = [_dt(1, 0, (0.5, 0.0, 3.0), dims, R, bbox)]
    s = _run(gt, dt, "3D")
    assert s[1] > 0.99   # AP15
    assert s[3] < 0.01   # AP50
