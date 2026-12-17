"""2D-projection F1 for a 3D-box model evaluated on VixMo point/mask data.

`VixMoPointsEvalConfig(as_3d_detection=True)` asks a box model the pointing question in the
`3d_detection_from_jitter` format, so the predictions are 3D boxes while the ground truth is
segmentation tublets. Nothing in the GT is 3D, so the two are compared where they overlap: on
the image plane, per frame.

The comparison is deliberately the "easy" gate's first stage only -- 2D IoU, as in
`Molmo3DDetEasyEvaluator` -- because the depth and 3D-IoU stages have no counterpart in mask
ground truth. What makes this one awkward is the camera: the 3D-det evaluators project through a
dataset `K`, and VixMo videos ship none. This model predicts its own field of view alongside the
boxes (`<camera hfov=.. vfov=../>`), so the projection uses the model's camera, and a box is only
as well placed as the FOV it was predicted with.
"""
import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from olmo.eval.molmo3d_det_evaluator import bbox_iou_2d, build_8_corners_omni3d
from olmo.eval.predictions_evaluator import PredictionsEvaluator, global_mean_dict
from olmo.message import BoundingBoxes3D, CameraIntrinsics

log = logging.getLogger(__name__)

DEFAULT_IOU_THRESH = 0.5
DEFAULT_TIME_DELTA = 0.5
"""Seconds. The videos are 2fps, so half a second is one frame either side."""


def parse_camera_fov(text: Optional[str]) -> Optional[Tuple[float, float]]:
    """`(hfov, vfov)` in degrees from a prediction's `<camera .../>` tag, else None.

    The tag is emitted as text and never parsed onto the message -- `extract_grounding` leaves it
    alone -- so it has to be read back off the string. The FIRST fov is taken: these predictions
    describe one camera, and a box is projected through that one.
    """
    parsed = CameraIntrinsics.parse(text)
    if parsed is None:
        return None
    hfov, vfov = parsed.fovs[0]
    # A degenerate FOV would send fx to infinity or negative; treat it as no prediction at all
    if not (0 < hfov < 180 and 0 < vfov < 180):
        return None
    return hfov, vfov


def intrinsics_from_fov(width: int, height: int, hfov: float, vfov: float):
    """`(fx, fy, cx, cy)` for a centered pinhole camera with the given field of view."""
    fx = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(vfov) / 2.0)
    return fx, fy, width / 2.0, height / 2.0


def lift_center(box, intr) -> Optional[Tuple[float, float, float]]:
    """A video box's 3D center, back-projected from the 2.5D `(center_2d, depth)` it carries.

    Video boxes are parsed without a `K`, so `center` is None and only the pixel anchor and depth
    survive. Lifting through the same intrinsics the box is then projected with is self-consistent
    by construction: the center lands back on the pixel the model named. What the FOV changes is
    the box's apparent *extent*, which is exactly what the IoU measures.
    """
    if box.center is not None:
        return tuple(float(v) for v in box.center)
    if box.center_2d is None or box.depth is None:
        return None
    fx, fy, cx, cy = intr
    u, v = box.center_2d
    z = float(box.depth)
    if z <= 0:
        return None
    return (z * (float(u) - cx) / fx, z * (float(v) - cy) / fy, z)


def project_box_to_2d(box, intr, width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    """Axis-aligned pixel `(x1, y1, x2, y2)` enclosing a Box3D's projected corners.

    Corners behind the camera are dropped rather than projected -- a negative z flips the sign and
    would smear the box across the frame. A box with nothing in front of the camera has no 2D
    footprint and returns None.
    """
    center = lift_center(box, intr)
    if center is None or box.size is None or box.rotation is None:
        return None
    corners = build_8_corners_omni3d(center, box.size, np.asarray(box.rotation, dtype=np.float64))
    fx, fy, cx, cy = intr
    in_front = corners[corners[:, 2] > 1e-6]
    if len(in_front) == 0:
        return None
    us = fx * in_front[:, 0] / in_front[:, 2] + cx
    vs = fy * in_front[:, 1] / in_front[:, 2] + cy
    x1, x2 = float(np.min(us)), float(np.max(us))
    y1, y2 = float(np.min(vs)), float(np.max(vs))
    # Clip to the frame: a box half out of shot should be compared on the part that is visible,
    # which is all the mask can ever cover.
    x1, x2 = max(0.0, x1), min(float(width), x2)
    y1, y2 = max(0.0, y1), min(float(height), y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def mask_to_bbox(mask) -> Optional[Tuple[float, float, float, float]]:
    """Pixel `(x1, y1, x2, y2)` of a binary mask's extent, or None if it is empty."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        return None
    ys, xs = np.nonzero(arr)
    if len(xs) == 0:
        return None
    # +1 on the far edge so a single-pixel mask has non-zero area
    return (float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0)


def tublet_boxes(time2mask: Dict[float, np.ndarray]) -> List[Tuple[float, Tuple]]:
    """`[(time, bbox)]` for one GT instance, skipping frames whose mask is empty."""
    out = []
    for t, mask in sorted(time2mask.items()):
        bbox = mask_to_bbox(mask)
        if bbox is not None:
            out.append((float(t), bbox))
    return out


def match_boxes_to_tublets(
    preds: List[Tuple[float, Tuple]],
    tublets: List[List[Tuple[float, Tuple]]],
    iou_thresh: float,
    time_delta: float,
):
    """Greedy-optimal one-to-one matching of predicted boxes to GT tublets.

    A prediction is a `(time, bbox)`; a tublet is that instance's boxes over time. The pair's
    score is the best IoU over the tublet's frames within `time_delta` of the prediction, so a
    box only has to be right on one frame it could plausibly be describing -- but it has to be
    right on a frame near when it says. Pairs below the threshold are never matched, and the
    assignment is Hungarian so one prediction cannot claim two instances.
    """
    if not preds or not tublets:
        return [], np.zeros((len(preds), len(tublets)))
    scores = np.zeros((len(preds), len(tublets)), dtype=np.float64)
    for i, (t_pred, bbox_pred) in enumerate(preds):
        for j, tub in enumerate(tublets):
            best = 0.0
            for t_gt, bbox_gt in tub:
                if abs(t_gt - t_pred) <= time_delta + 1e-9:
                    best = max(best, bbox_iou_2d(bbox_pred, bbox_gt))
            scores[i, j] = best
    row, col = linear_sum_assignment(-scores)
    matches = [(int(i), int(j)) for i, j in zip(row, col) if scores[i, j] >= iou_thresh]
    return matches, scores


class VixMoBox3DProjectedEval(PredictionsEvaluator):
    """F1 over 2D projections of predicted 3D boxes against VixMo mask tublets.

    Needs `video_width`, `video_height` and `gt_abs_masks` on the metadata (all supplied by
    `VixMoPointsEvalConfig`), plus `predictions["messages"]` for the parsed boxes and
    `predictions["predictions_text"]` for the camera tag.
    """

    iou_thresh: float = DEFAULT_IOU_THRESH
    time_delta: float = DEFAULT_TIME_DELTA
    default_hfov: Optional[float] = None
    """FOV to fall back on when a prediction has no `<camera>` tag. None counts those as
    unusable, which keeps the metric honest about a model that did not answer the question."""

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None) -> Dict[str, float]:
        messages = predictions.get("messages")
        texts = predictions.get("predictions_text")
        scores = {k: [] for k in ["precision", "recall", "f1", "has_camera", "n_pred", "n_gt",
                                  "unprojectable"]}

        for i, meta in enumerate(metadatas):
            w = int(meta.get("video_width") or 0)
            h = int(meta.get("video_height") or 0)
            tublets = [tublet_boxes(m) for m in (meta.get("gt_abs_masks") or [])]
            tublets = [t for t in tublets if t]
            n_gt = len(tublets)

            message = messages[i] if messages is not None else None
            text = texts[i] if texts is not None else None
            fov = parse_camera_fov(text)
            if fov is None and isinstance(getattr(message, "text", None), str):
                fov = parse_camera_fov(message.text)
            scores["has_camera"].append(float(fov is not None))
            if fov is None and self.default_hfov is not None:
                fov = (self.default_hfov, self.default_hfov * h / max(w, 1))

            boxes = []
            if message is not None:
                for el in (getattr(message, "multi_modal", None) or []):
                    if isinstance(el, BoundingBoxes3D):
                        boxes.extend(el.coordinates)

            preds, unprojectable = [], 0
            if fov is not None and w > 0 and h > 0:
                intr = intrinsics_from_fov(w, h, fov[0], fov[1])
                for box in boxes:
                    bbox = project_box_to_2d(box, intr, w, h)
                    if bbox is None or box.time is None:
                        # No footprint, or no timestamp to say which frame it belongs on
                        unprojectable += 1
                        continue
                    preds.append((float(box.time), bbox))
            else:
                unprojectable = len(boxes)

            matches, _ = match_boxes_to_tublets(preds, tublets, self.iou_thresh, self.time_delta)
            tp = len(matches)
            # An example with no GT and no prediction is a correct abstention, scored 1; predicting
            # anything there is pure precision loss, which is the hallucination case.
            if n_gt == 0 and not preds:
                precision = recall = f1 = 1.0
            elif not preds or n_gt == 0:
                precision = recall = f1 = 0.0
            else:
                precision = tp / len(preds)
                recall = tp / n_gt
                f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

            scores["precision"].append(precision)
            scores["recall"].append(recall)
            scores["f1"].append(f1)
            scores["n_pred"].append(float(len(preds)))
            scores["n_gt"].append(float(n_gt))
            scores["unprojectable"].append(float(unprojectable))

        return global_mean_dict({k: v for k, v in scores.items() if v})
