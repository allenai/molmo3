"""Omni3D-style AP evaluator for Molmo 3D detection (``<boxes2d3d>`` format).

Follows ``vlm_3d_eval_kit/omni_deval/omni_3deval.py``: it aggregates per-example
GT + parsed predictions into COCO-style GT/Dt structures and runs the vendored
``Omni3Deval`` (``olmo/eval/omni3d_eval.py``) for 2D + 3D AP.

Metadata contract (per example — the dataset must provide these):
  * ``image_id``  : int
  * ``width``     : int
  * ``height``    : int
  * ``K``         : 3x3 camera intrinsics (list/array), at ``width x height`` resolution
  * ``category``  : str  (the single category this example was prompted for)
  * ``gt_boxes``  : list of ``{center_cam:[X,Y,Z], dimensions:[W,H,L], R_cam:3x3,
                    bbox2D:[x1,y1,x2,y2] px}`` — the GT boxes of ``category`` in this image
  * ``ignore_boxes`` (optional): same shape, the annotations ``is_ignore`` removed from GT.
                    Scored as COCO ignore, so a detection on one is neither hit nor false
                    positive. Absent = the old behaviour of penalizing those detections.
Predictions: read from ``predictions["messages"][i]`` (the extract_grounding output — a
``BoundingBoxes3D`` already parsed onto the message); falls back to decoding
``predictions["predictions_text"][i]`` with the image K if a message isn't grounded.

Notes / current simplifications (first version):
  * Predicted boxes inherit the example's prompted ``category`` (detect-one-category
    eval), not the echoed tag label.
  * ``omni3d/`` AP scores a prediction by its grounding's ``confidence`` when the model reports
    one, else 1.0 (the eval kit's behaviour). The confidence is per-grounding, so an example's
    boxes all share a score and ``resort_by`` still breaks ties within the example.
  * ``omni3d_inv/`` AP scores each box by 1 / its predicted depth, ~2 mean AP3D higher, all
    from KITTI and nuScenes.
  * The tech report's numbers are ``omni3d50_inv/AP3D``: each subset restricted to its Omni3D-50
    categories (``omni3d50_subset``), and Overall from ``omni3d_overall``, which pools all six.
  * Ignore-GT reaches the scorer through ``ignore_boxes`` (``use_ignore_gt``), matching the
    eval kit. Only the ones with usable 3D geometry are passed, since ``Omni3Deval`` sets
    ``dtIg`` from a 3D IoU match — so a detection on a geometry-less ignored annotation is
    still penalized.
"""
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from scipy.optimize import linear_sum_assignment

from olmo.eval.omni3d_eval import Omni3Deval, box3d_overlap
from olmo.eval.predictions_evaluator import PredictionsEvaluator, global_list, global_mean_dict
from olmo.message import BoundingBoxes3D
from olmo.torch_util import get_global_rank, barrier

log = logging.getLogger(__name__)

# Omni3D-50 categories evaluated per subset, from WildDet3D's wilddet3d/data/datasets/omni3d
# (omni3d_*_det_map, nusc_det_map, objectron_det_map), i.e. Cube R-CNN's omni3d50 setting.
OMNI3D50 = {
    "KITTI": {"car", "cyclist", "pedestrian", "truck", "van"},
    "nuScenes": {"barrier", "bicycle", "bus", "car", "motorcycle", "pedestrian", "traffic cone",
                 "trailer", "truck"},
    "Objectron": {"bicycle", "books", "bottle", "camera", "cereal box", "chair", "cup", "laptop", "shoes"},
    "ARKitScenes": {"bathtub", "bed", "cabinet", "chair", "machine", "oven", "refrigerator", "shelves",
                    "sink", "sofa", "stove", "table", "television", "toilet"},
    "Hypersim": {"bathtub", "bed", "blinds", "bookcase", "books", "box", "cabinet", "chair", "clothes",
                 "counter", "curtain", "desk", "door", "floor mat", "lamp", "mirror", "night stand",
                 "picture", "pillow", "refrigerator", "shelves", "sink", "sofa", "stationery", "table",
                 "television", "towel", "window"},
    "SUNRGBD": {"bathtub", "bed", "bicycle", "bin", "blinds", "bookcase", "books", "bottle", "box",
                "cabinet", "chair", "clothes", "counter", "cup", "curtain", "desk", "door", "floor mat",
                "lamp", "laptop", "machine", "mirror", "night stand", "oven", "picture", "pillow",
                "refrigerator", "shelves", "shoes", "sink", "sofa", "stationery", "stove", "table",
                "television", "toilet", "towel", "window"},
}


def build_8_corners_omni3d(center, dims_whl, R) -> np.ndarray:
    """8 camera-frame corners in Omni3D order (local axes X=L, Y=H, Z=W), the vertex
    ordering ``box3d_overlap`` expects. Ported from ``format_encoders.build_8_corners_omni3d``."""
    W, H, L = float(dims_whl[0]), float(dims_whl[1]), float(dims_whl[2])
    local = np.array([
        [-L / 2, -H / 2, -W / 2], [+L / 2, -H / 2, -W / 2],
        [+L / 2, +H / 2, -W / 2], [-L / 2, +H / 2, -W / 2],
        [-L / 2, -H / 2, +W / 2], [+L / 2, -H / 2, +W / 2],
        [+L / 2, +H / 2, +W / 2], [-L / 2, +H / 2, +W / 2],
    ], dtype=np.float64)
    return (np.asarray(R, dtype=np.float64) @ local.T).T + np.asarray(center, dtype=np.float64)


class Molmo3DDetEvaluator(PredictionsEvaluator):
    """Omni3D AP (2D + 3D) for the ``<boxes2d3d>`` detect format."""

    metric_prefix: str = "omni3d"
    resort_by: Optional[str] = None

    use_confidence: bool = True
    """Use the model's confidence scores if available for AP metrics, otherwise always use 1.0"""

    inv_depth_metrics: bool = True
    """Also report AP with each box scored by 1 / its predicted depth, under `{metric_prefix}_inv/`.
    The `{metric_prefix}/` metrics keep the confidence scoring."""

    use_ignore_gt: bool = True
    """Score the dataset's `ignore_boxes` as COCO ignore GT: a detection landing on one counts as
    neither a hit nor a false positive, the eval kit's behaviour. Set False for the older numbers,
    which scored a correct detection of an ignored object as a false positive."""

    omni3d50_subset: Optional[str] = None
    """An Omni3D subset (key of `OMNI3D50`): also report AP over its Omni3D-50 categories only,
    under `omni3d50/` and `omni3d50_inv/`, the per-subset numbers of the tech report."""

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None) -> Dict[str, float]:
        # The model output was already run through extract_grounding, so the boxes live
        # (parsed) on each prediction message; use those rather than re-parsing the text.
        messages = predictions.get("messages")
        records = [self.get_record(meta, messages[i] if messages is not None else None)
                   for i, meta in enumerate(metadatas)]
        records = [r for r in records if r is not None]

        # Gather every device's records onto rank 0 (AP is a global pooled metric).
        records = global_list(records)
        if get_global_rank() == 0:
            result = self._score(records, self.metric_prefix)
            if self.omni3d50_subset is not None:
                keep = OMNI3D50[self.omni3d50_subset]
                result.update(self._score([r for r in records if r["category"] in keep], "omni3d50"))
        else:
            result = {}
        barrier()  # resync since the scorer can be slow
        return result

    def get_record(self, meta, message) -> Optional[Dict]:
        """The (gt, pred) record of one example, or None if it has no GT"""
        if "gt_boxes" not in meta or "K" not in meta:
            return None
        w, h = int(meta["width"]), int(meta["height"])
        gt_boxes = list(meta["gt_boxes"])
        if self.use_ignore_gt:
            gt_boxes += [dict(g, ignore=1) for g in meta.get("ignore_boxes") or []]
        return {
            "image_id": int(meta["image_id"]), "width": w, "height": h,
            "category": meta["category"], "gt_boxes": gt_boxes,
            "pred_boxes": self._pred_boxes_from_message(message, w, h, meta),
            "n_unmeasurable": self._n_unmeasurable(message),
        }

    @classmethod
    def _pred_boxes_from_message(cls, message, w, h, meta) -> List[dict]:
        """Predicted boxes (in the ``Boxes2d3dCodec.decode`` dict shape) for one example.

        Prefers the ``BoundingBoxes3D`` already parsed onto the message by
        ``extract_grounding``; falls back to decoding the raw ``<boxes2d3d>`` text with
        the image K if the message wasn't grounded (e.g. K missing at decode time)."""
        b3d = next((el for el in (getattr(message, "multi_modal", None) or [])
                    if isinstance(el, BoundingBoxes3D)), None)
        if b3d is not None:
            K = np.asarray(b3d.K, dtype=np.float64).reshape(3, 3) if b3d.K is not None else None
            boxes = [cls._box3d_to_pred(box, K, w, h) for box in b3d.coordinates]
            for b in boxes:
                b["score"] = b3d.confidence
            return boxes
        return []

    @staticmethod
    def _n_unmeasurable(message) -> int:
        """Objects the model flagged unmeasurable (`box3d_format="flag"`); they carry no box."""
        return sum(len(el.unmeasurable or []) for el in (getattr(message, "multi_modal", None) or [])
                   if isinstance(el, BoundingBoxes3D))

    @classmethod
    def _box3d_to_pred(cls, box, K, w, h) -> dict:
        """A parsed Box3D -> the {bbox2d [0,1000], center, dims_whl, R} shape ``_score`` uses."""
        R = np.asarray(box.rotation, dtype=np.float64)
        if box.bbox_2d is not None:                      # normalized [0,1] fraction of the image
            x1, y1, x2, y2 = box.bbox_2d
            bbox2d = [x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000]
        else:                                            # 3D-only box: derive from projected corners
            bbox2d = cls._project_bbox2d(box.center, box.size, R, K, w, h)
        center2d = None                                  # 3D center projected to the image plane, in pixels
        cx, cy, cz = box.center
        if K is not None and cz > 1e-6:
            center2d = [K[0, 0] * cx / cz + K[0, 2], K[1, 1] * cy / cz + K[1, 2]]
        return {"bbox2d": bbox2d, "center": list(box.center), "dims_whl": list(box.size), "R": R,
                "center2d": center2d}

    @staticmethod
    def _project_bbox2d(center, dims_whl, R, K, w, h) -> list:
        if K is None:
            return [0, 0, 0, 0]
        us, vs = [], []
        for X, Y, Z in build_8_corners_omni3d(center, dims_whl, R):
            if Z > 1e-6:
                us.append(K[0, 0] * X / Z + K[0, 2])
                vs.append(K[1, 1] * Y / Z + K[1, 2])
        if not us:
            return [0, 0, 0, 0]
        return [min(us) / w * 1000, min(vs) / h * 1000, max(us) / w * 1000, max(vs) / h * 1000]

    @staticmethod
    def _ap(gt, dts: List[Dict], p: str) -> Dict[str, float]:
        keys = [f"{p}/AP2D", f"{p}/AP3D", f"{p}/AP15", f"{p}/AP25", f"{p}/AP50"]
        if not dts:  # no predictions -> everything is a false negative -> AP 0
            return {k: 0.0 for k in keys}
        cocoDt = gt.loadRes(dts)
        metrics: Dict[str, float] = {}
        eval_2d = Omni3Deval(gt, cocoDt, iouType="bbox", mode="2D")
        eval_2d.evaluate(); eval_2d.accumulate(); eval_2d.summarize()
        metrics[f"{p}/AP2D"] = float(eval_2d.stats[0])

        eval_3d = Omni3Deval(gt, cocoDt, iouType="bbox", mode="3D")
        eval_3d.evaluate(); eval_3d.accumulate(); eval_3d.summarize()
        s = eval_3d.stats
        metrics[f"{p}/AP3D"] = float(s[0])                        # mean AP3D @ 0.05:0.50
        metrics[f"{p}/AP15"] = float(s[1]) if len(s) > 1 else 0.0
        metrics[f"{p}/AP25"] = float(s[2]) if len(s) > 2 else 0.0
        metrics[f"{p}/AP50"] = float(s[3]) if len(s) > 3 else 0.0
        return metrics

    def _score(self, records: List[Dict], p: str) -> Dict[str, float]:
        # Category name -> contiguous id (sorted, like the eval kit's data_loader).
        cat_id = {n: i for i, n in enumerate(sorted({r["category"] for r in records}))}

        images: Dict[int, Dict] = {}
        gt_annos: List[Dict] = []
        dts: List[Dict] = []
        inv_depth: List[float] = []
        ann_id = 1
        for r in records:
            iid, w, h, cid = r["image_id"], r["width"], r["height"], cat_id[r["category"]]
            images[iid] = {"id": iid, "width": w, "height": h}
            for g in r["gt_boxes"]:
                x1, y1, x2, y2 = g["bbox2D"]
                corners = build_8_corners_omni3d(g["center_cam"], g["dimensions"], g["R_cam"])
                gt_annos.append({
                    "id": ann_id, "image_id": iid, "category_id": cid,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": float((x2 - x1) * (y2 - y1)),
                    "iscrowd": 0, "bbox3D": corners.tolist(), "depth": float(g["center_cam"][2]),
                    # `ignore` GT neither scores as a hit nor penalizes a detection that lands on
                    # it, matching the eval kit. Absent unless the dataset supplies ignored boxes.
                    "ignore2D": int(g.get("ignore", 0)), "ignore3D": int(g.get("ignore", 0)),
                })
                ann_id += 1
            # An example's boxes share one score, so their order in `dts` still sets the match
            # priority within it (Omni3Deval sorts detections by score with a stable sort,
            # preserving list order on ties). Resort closest-first so nearer boxes pick GT first.
            pred_boxes = r["pred_boxes"]
            if self.resort_by == "depth":
                pred_boxes = sorted(pred_boxes, key=lambda b: b["center"][2])
            elif self.resort_by is not None:
                raise ValueError(f"Unsupported resort_by={self.resort_by!r} (expected None or 'depth')")
            for b in pred_boxes:
                x1n, y1n, x2n, y2n = b["bbox2d"]
                x1, x2 = x1n / 1000.0 * w, x2n / 1000.0 * w
                y1, y2 = y1n / 1000.0 * h, y2n / 1000.0 * h
                corners = build_8_corners_omni3d(b["center"], b["dims_whl"], b["R"])
                score = b.get("score") if self.use_confidence else None
                dts.append({
                    "image_id": iid, "category_id": cid,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": 1.0 if score is None else float(score),
                    "bbox3D": corners.tolist(), "depth": float(b["center"][2]),
                })
                inv_depth.append(1.0 / max(float(b["center"][2]), 1e-6))

        gt = COCO()
        gt.dataset = {
            "images": list(images.values()),
            "categories": [{"id": i, "name": n} for n, i in cat_id.items()],
            "annotations": gt_annos,
        }
        gt.createIndex()

        n_unmeasurable = sum(r.get("n_unmeasurable", 0) for r in records)
        # fraction of predicted objects abstained on; these never count as detections
        unmeasurable_rate = n_unmeasurable / max(n_unmeasurable + len(dts), 1)

        metrics: Dict[str, float] = {f"{p}/unmeasurable_rate": unmeasurable_rate}
        metrics.update(self._ap(gt, dts, p))
        if self.inv_depth_metrics:
            metrics.update(self._ap(gt, [dict(d, score=s) for d, s in zip(dts, inv_depth)], f"{p}_inv"))
        return metrics


def omni3d_overall(subsets: Dict[str, List[Tuple[Dict, Optional[Dict]]]]) -> Dict[str, float]:
    """Omni3D Overall AP as in Cube R-CNN / WildDet3D and the tech report.

    `subsets` maps each Omni3D subset to its (metadata, saved prediction message) pairs. Every
    subset is restricted to its Omni3D-50 categories and they are scored as one pooled evaluation,
    categories merged by name, rather than averaging the per-subset APs.
    """
    evaluator = Molmo3DDetEvaluator()
    records = []
    for k, (subset, examples) in enumerate(sorted(subsets.items())):
        for meta, message in examples:
            if meta["category"] not in OMNI3D50[subset]:
                continue
            record = evaluator.get_record(meta, message)
            if record is not None:
                # Image ids repeat across subsets, so offset them to keep each subset's images distinct
                records.append(dict(record, image_id=record["image_id"] + k * 10 ** 9))
    return evaluator._score(records, "omni3d50")


class Molmo3DDetF1Evaluator(PredictionsEvaluator):
    """Simple 3D-detection F1 (like ``PointingEval`` but with 3D-IoU matching).

    Per (image, category) example: optimally match predicted boxes to GT by 3D IoU
    (Hungarian), count a match as a TP when its IoU >= ``iou_thresh``, then report the
    **mean** precision / recall / F1 over examples (macro, synced across devices). Reads
    the parsed ``BoundingBoxes3D`` off each prediction message (falls back to the
    ``<boxes2d3d>`` text), same as ``Molmo3DDetEvaluator``.

    Also reports ``point_{precision,recall,f1}``: the same macro F1 but matching each
    predicted 3D center (projected onto the image plane) to a GT box whose 2D box contains
    it — a laxer, localization-only score that ignores box size/orientation/depth.
    """
    iou_thresh: float = 0.15

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None) -> Dict[str, float]:
        messages = predictions.get("messages")
        scores = dict(precision=[], recall=[], f1=[],
                      point_precision=[], point_recall=[], point_f1=[])
        for i, meta in enumerate(metadatas):
            if "gt_boxes" not in meta:
                continue
            w, h = int(meta["width"]), int(meta["height"])
            message = messages[i] if messages is not None else None
            preds = Molmo3DDetEvaluator._pred_boxes_from_message(message, w, h, meta)
            precision, recall, f1 = self._prf(preds, meta["gt_boxes"])
            scores["precision"].append(precision)
            scores["recall"].append(recall)
            scores["f1"].append(f1)
            p_precision, p_recall, p_f1 = self._point_prf(preds, meta["gt_boxes"])
            scores["point_precision"].append(p_precision)
            scores["point_recall"].append(p_recall)
            scores["point_f1"].append(p_f1)
        # global_mean_dict averages per-example scores and syncs across devices.
        return global_mean_dict(scores)

    def _prf(self, preds: List[dict], gt_boxes: List[dict]):
        n_pred, n_gt = len(preds), len(gt_boxes)
        if n_gt == 0:                       # correct only if nothing was predicted
            v = 1.0 if n_pred == 0 else 0.0
            return v, v, v
        if n_pred == 0:
            return 0.0, 0.0, 0.0
        iou = self._iou_matrix(preds, gt_boxes)            # (n_pred, n_gt)
        row, col = linear_sum_assignment(-iou)             # optimal (max-IoU) assignment
        tp = int(np.sum(iou[row, col] >= self.iou_thresh))
        precision = tp / n_pred
        recall = tp / n_gt
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    @staticmethod
    def _iou_matrix(preds: List[dict], gt_boxes: List[dict]) -> np.ndarray:
        pc = torch.as_tensor(np.stack(
            [build_8_corners_omni3d(p["center"], p["dims_whl"], p["R"]) for p in preds]),
            dtype=torch.float32)
        gc = torch.as_tensor(np.stack(
            [build_8_corners_omni3d(g["center_cam"], g["dimensions"], g["R_cam"]) for g in gt_boxes]),
            dtype=torch.float32)
        return box3d_overlap(pc, gc).numpy()

    def _point_prf(self, preds: List[dict], gt_boxes: List[dict]):
        """PRF from matching each predicted 3D center (projected to the image plane) to a GT box that
        contains it, via an optimal 1-1 assignment (a center counts once, for at most one GT box)."""
        n_pred, n_gt = len(preds), len(gt_boxes)
        if n_gt == 0:                       # correct only if nothing was predicted
            v = 1.0 if n_pred == 0 else 0.0
            return v, v, v
        if n_pred == 0:
            return 0.0, 0.0, 0.0
        inside = self._inside_matrix(preds, gt_boxes)      # (n_pred, n_gt), 1 if center in GT 2D box
        row, col = linear_sum_assignment(-inside)          # optimal assignment (max # of hits)
        tp = int(np.sum(inside[row, col] > 0))
        precision = tp / n_pred
        recall = tp / n_gt
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    @staticmethod
    def _inside_matrix(preds: List[dict], gt_boxes: List[dict]) -> np.ndarray:
        """(n_pred, n_gt) with 1.0 where a predicted center (projected, in pixels) lies inside the GT
        2D box (also pixels). Predictions without a projectable center (no K) match nothing."""
        m = np.zeros((len(preds), len(gt_boxes)), dtype=np.float64)
        for i, p in enumerate(preds):
            c = p.get("center2d")
            if c is None:
                continue
            u, v = c
            for j, g in enumerate(gt_boxes):
                x1, y1, x2, y2 = g["bbox2D"]
                if x1 <= u <= x2 and y1 <= v <= y2:
                    m[i, j] = 1.0
        return m


# --------------------------------------------------------------------------------------------- #
# "Easy" 3D-detection metric: three independent, human-interpretable pass/fail gates evaluated in
# order, instead of one combined 3D-IoU threshold (where e.g. a small rotation error on a long thin
# box can crater the IoU even though the detection is basically right):
#   1. 2D IoU (projected box) > EASY_IOU2D_THRESH        -- roughly the right place, roughly the right
#                                                            apparent size
#   2. symmetric depth ratio  >= EASY_DEPTH_RATIO_THRESH -- roughly the right range/depth
#   3. 3D IoU with both boxes re-centered on the origin (so only size + rotation matter, not
#      position) >= EASY_IOU3D_CENTERED_THRESH           -- roughly the right shape/orientation
# A pair is a full match only if all three hold, checked in this order; "which stage failed first"
# is exactly the first False in this sequence.
# --------------------------------------------------------------------------------------------- #

EASY_IOU2D_THRESH = 0.5
EASY_DEPTH_RATIO_THRESH = 0.75
EASY_IOU3D_CENTERED_THRESH = 0.25

# pred_status values, in pipeline order (index i = "failed at stage i" for i in 1..3):
EASY_STAGE_LABELS = ("fail1", "fail2", "fail3")
EASY_MATCH, EASY_EXTRA = "match", "extra"


def bbox_iou_2d(a, b) -> float:
    """2D IoU of two axis-aligned ``(x1, y1, x2, y2)`` boxes in a shared (pixel) coordinate frame."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def symmetric_depth_ratio(z1, z2) -> float:
    """``min(z1, z2) / max(z1, z2)`` in ``[0, 1]`` — 1.0 for identical depths, symmetric in the two
    depths (unlike a one-sided relative error, over- and under-estimating by the same factor score
    the same). 0.0 if either depth is non-positive (behind/at the camera)."""
    z1, z2 = float(z1), float(z2)
    if z1 <= 0 or z2 <= 0:
        return 0.0
    lo, hi = (z1, z2) if z1 <= z2 else (z2, z1)
    return lo / hi


def center_aligned_iou_3d(size_a, rotation_a, size_b, rotation_b) -> float:
    """3D IoU of two boxes after translating both to share a center (the origin) — isolates
    size + rotation agreement from position error."""
    ca = build_8_corners_omni3d((0.0, 0.0, 0.0), size_a, rotation_a)
    cb = build_8_corners_omni3d((0.0, 0.0, 0.0), size_b, rotation_b)
    pa = torch.as_tensor(ca[None], dtype=torch.float32)
    pb = torch.as_tensor(cb[None], dtype=torch.float32)
    return float(box3d_overlap(pa, pb)[0, 0])


def classify_easy_matches(
    gt: List[Dict], pred: List[Dict],
    iou2d_thresh: float = EASY_IOU2D_THRESH,
    depth_ratio_thresh: float = EASY_DEPTH_RATIO_THRESH,
    iou3d_thresh: float = EASY_IOU3D_CENTERED_THRESH,
) -> Dict:
    """Classify each predicted box against the GT boxes using the three-stage "easy" gate.

    ``gt`` / ``pred`` are lists of ``{"center": (x,y,z), "size": (w,h,l), "rotation": 3x3,
    "bbox_px": (x1,y1,x2,y2)}`` — plain geometry in a shared (pixel / meter) frame; the caller is
    responsible for resolving any unit/normalization differences between GT and predicted boxes
    before calling this (e.g. ``dev_viz/viz_3d_det.py``'s ``_prep_box``).

    Matching: a single Hungarian assignment is used for both the per-box status (below) and for
    precision/recall/F1, weighted so it *first* maximizes the number of full (all-3-stage) matches,
    then breaks ties by partial progress — so the "how many are truly correct" count is unambiguous
    and matches what's rendered.

    Returns a dict:
      ``pred_status``    : one of "match" / "fail1" / "fail2" / "fail3" / "extra" per predicted box
                           (fail1/2/3 = failed at that stage; "extra" = no GT box available at all,
                           e.g. n_gt == 0, or more predictions than GT).
      ``pred_gt_index``  : the assigned GT index per predicted box, or None if unassigned.
      ``gt_stage_matched``: per GT box, ``(stage1_ok, stage2_ok, stage3_ok)`` — whether *some*
                           prediction reaches that stage with it (an independent max-matching per
                           stage, not tied to the final one-to-one assignment) — the basis for a
                           per-stage "recall funnel".
      ``tp``, ``n_pred``, ``n_gt``, ``precision``, ``recall``, ``f1``
      ``stage_tp``       : (n_gt matched at stage 1, at stage 1+2, at all 3) — ``stage_tp[2] == tp``.
      ``pred_metrics``   : per predicted box, ``{"iou2d", "gt_depth", "pred_depth", "depth_ratio",
                           "iou3d"}`` against its assigned GT (``None`` if unassigned) — the raw
                           values behind the pass/fail gates, e.g. for a UI detail panel.
    """
    n_gt, n_pred = len(gt), len(pred)

    if n_gt == 0:
        # Nothing to compare against: every prediction is an unmatched "extra" (hallucination).
        f1 = 1.0 if n_pred == 0 else 0.0
        return {
            "pred_status": [EASY_EXTRA] * n_pred, "pred_gt_index": [None] * n_pred,
            "gt_stage_matched": [], "tp": 0, "n_pred": n_pred, "n_gt": 0,
            "precision": f1, "recall": f1, "f1": f1, "stage_tp": (0, 0, 0),
            "pred_metrics": [None] * n_pred,
        }
    if n_pred == 0:
        return {
            "pred_status": [], "pred_gt_index": [],
            "gt_stage_matched": [(False, False, False)] * n_gt,
            "tp": 0, "n_pred": 0, "n_gt": n_gt,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "stage_tp": (0, 0, 0),
            "pred_metrics": [],
        }

    iou2d_val = np.zeros((n_pred, n_gt), dtype=np.float64)
    depth_ratio_val = np.zeros((n_pred, n_gt), dtype=np.float64)
    iou3d_val = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            iou2d_val[i, j] = bbox_iou_2d(p["bbox_px"], g["bbox_px"])
            depth_ratio_val[i, j] = symmetric_depth_ratio(p["center"][2], g["center"][2])
            iou3d_val[i, j] = center_aligned_iou_3d(p["size"], p["rotation"], g["size"], g["rotation"])
    c1 = iou2d_val > iou2d_thresh
    c2 = depth_ratio_val >= depth_ratio_thresh
    c3 = iou3d_val >= iou3d_thresh

    # Sequential "how far did this pair get": 0 fails stage 1; 1 passes stage 1 only; 2 passes
    # stage 1+2; 3 passes all three (full match). Monotonic, and >= k iff stages 1..k all pass.
    score = np.where(c1, np.where(c2, np.where(c3, 3, 2), 1), 0)

    # Give full matches a dominant weight (> any possible sum of partial scores) so maximizing the
    # weighted sum is equivalent to first maximizing the count of full matches, then the count of
    # partial progress among the rest — a single Hungarian call for both the per-box status below
    # and for precision/recall/F1, so they can never disagree on "how many are actually correct".
    dominant = 10 * max(n_pred, n_gt) + 10
    weight = np.where(score == 3, dominant, score).astype(np.float64)
    row, col = linear_sum_assignment(-weight)

    pred_status = [EASY_EXTRA] * n_pred
    pred_gt_index: List[Optional[int]] = [None] * n_pred
    pred_metrics: List[Optional[Dict[str, float]]] = [None] * n_pred
    for r, c in zip(row, col):
        pred_gt_index[r] = int(c)
        s = int(score[r, c])
        pred_status[r] = EASY_MATCH if s == 3 else EASY_STAGE_LABELS[s]
        pred_metrics[r] = {
            "iou2d": float(iou2d_val[r, c]),
            "gt_depth": float(gt[c]["center"][2]),
            "pred_depth": float(pred[r]["center"][2]),
            "depth_ratio": float(depth_ratio_val[r, c]),
            "iou3d": float(iou3d_val[r, c]),
        }
    tp = sum(1 for s in pred_status if s == EASY_MATCH)

    # Per-stage GT coverage: an independent max-bipartite-matching at each cumulative stage —
    # "could *some* prediction reach this stage with this GT", not "did it win the final
    # one-to-one assignment". Stage 3's count always equals `tp` (same graph, both maximum-matching).
    stage_tp = []
    gt_stage_matched = [[False, False, False] for _ in range(n_gt)]
    for k in (1, 2, 3):
        pass_k = score >= k
        if pass_k.any():
            rk, ck = linear_sum_assignment(-pass_k.astype(np.float64))
            matched_gt = {int(c) for r, c in zip(rk, ck) if pass_k[r, c]}
        else:
            matched_gt = set()
        stage_tp.append(len(matched_gt))
        for j in matched_gt:
            gt_stage_matched[j][k - 1] = True

    precision = tp / n_pred
    recall = tp / n_gt
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "pred_status": pred_status, "pred_gt_index": pred_gt_index,
        "gt_stage_matched": [tuple(x) for x in gt_stage_matched],
        "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
        "precision": precision, "recall": recall, "f1": f1, "stage_tp": tuple(stage_tp),
        "pred_metrics": pred_metrics,
    }


# --------------------------------------------------------------------------------------------- #
# LET-style 3D metric (Hung et al. 2022, "LET-3D-AP", arXiv:2206.07705), scored as our per-example
# F1 rather than AP. Per (pred, GT) pair:
#   1. longitudinal gate: the prediction's range along the sensor->GT ray vs the GT range, as a
#      symmetric ratio >= depth_ratio_thresh (the paper uses an additive max(10% range, T_m) window)
#   2. LET-IoU: slide the prediction along its own ray to the point nearest the GT center
#      ((g . u_P) u_P, the paper's closed form), then ordinary 3D IoU >= iou3d_thresh
# Works entirely in 3D, so unlike the easy metric there is no projected-vs-tight 2D box mismatch.
# --------------------------------------------------------------------------------------------- #

LET_DEPTH_RATIO_THRESH = 0.75
LET_IOU3D_THRESH = 0.25


def let_longitudinal_ratio(p_center, g_center) -> float:
    """Symmetric ratio of the prediction's range along the sensor->GT ray to the GT range."""
    g = np.asarray(g_center, dtype=np.float64)
    g_norm = np.linalg.norm(g)
    if g_norm <= 0:
        return 0.0
    return symmetric_depth_ratio(float(np.dot(np.asarray(p_center, dtype=np.float64), g) / g_norm), g_norm)


def let_iou_3d(p: Dict, g: Dict) -> float:
    """3D IoU after sliding the prediction along its line of sight to the point nearest the GT center."""
    pc = np.asarray(p["center"], dtype=np.float64)
    p_norm = np.linalg.norm(pc)
    if p_norm <= 0:
        return 0.0
    u = pc / p_norm
    aligned = np.dot(np.asarray(g["center"], dtype=np.float64), u) * u
    ca = build_8_corners_omni3d(aligned, p["size"], p["rotation"])
    cb = build_8_corners_omni3d(g["center"], g["size"], g["rotation"])
    return float(box3d_overlap(torch.as_tensor(ca[None], dtype=torch.float32),
                               torch.as_tensor(cb[None], dtype=torch.float32))[0, 0])


def classify_let_matches(
    gt: List[Dict], pred: List[Dict],
    depth_ratio_thresh: float = LET_DEPTH_RATIO_THRESH,
    iou3d_thresh: float = LET_IOU3D_THRESH,
) -> Dict:
    """Same inputs and output keys as ``classify_easy_matches``, with two stages (longitudinal gate,
    LET-IoU) instead of three; ``iou_sum`` is the summed LET-IoU of the full matches."""
    n_gt, n_pred = len(gt), len(pred)
    if n_gt == 0 or n_pred == 0:
        f1 = 1.0 if n_gt == n_pred else 0.0
        return {
            "pred_status": [EASY_EXTRA] * n_pred, "pred_gt_index": [None] * n_pred,
            "gt_stage_matched": [(False, False)] * n_gt, "tp": 0, "n_pred": n_pred, "n_gt": n_gt,
            "precision": f1, "recall": f1, "f1": f1, "stage_tp": (0, 0), "iou_sum": 0.0,
            "pred_metrics": [None] * n_pred,
        }

    ratio = np.array([[let_longitudinal_ratio(p["center"], g["center"]) for g in gt] for p in pred])
    c1 = ratio >= depth_ratio_thresh
    # the paper only computes LET-IoU for pairs inside the longitudinal tolerance
    iou = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, j in zip(*np.nonzero(c1)):
        iou[i, j] = let_iou_3d(pred[i], gt[j])
    c2 = c1 & (iou >= iou3d_thresh)
    score = np.where(c2, 2, np.where(c1, 1, 0))

    # maximize full matches first, then break ties by LET-IoU, then by gate-1 progress
    dominant = 10 * max(n_pred, n_gt) + 10
    weight = np.where(c2, dominant + iou, score).astype(np.float64)
    row, col = linear_sum_assignment(-weight)

    pred_status = [EASY_EXTRA] * n_pred
    pred_gt_index: List[Optional[int]] = [None] * n_pred
    pred_metrics: List[Optional[Dict[str, float]]] = [None] * n_pred
    iou_sum = 0.0
    for r, c in zip(row, col):
        pred_gt_index[r] = int(c)
        s = int(score[r, c])
        pred_status[r] = EASY_MATCH if s == 2 else EASY_STAGE_LABELS[s]
        if s == 2:
            iou_sum += float(iou[r, c])
        pred_metrics[r] = {"depth_ratio": float(ratio[r, c]), "let_iou": float(iou[r, c])}
    tp = sum(1 for s in pred_status if s == EASY_MATCH)

    stage_tp = []
    gt_stage_matched = [[False, False] for _ in range(n_gt)]
    for k in (1, 2):
        pass_k = score >= k
        matched_gt = set()
        if pass_k.any():
            rk, ck = linear_sum_assignment(-pass_k.astype(np.float64))
            matched_gt = {int(c) for r, c in zip(rk, ck) if pass_k[r, c]}
        stage_tp.append(len(matched_gt))
        for j in matched_gt:
            gt_stage_matched[j][k - 1] = True

    precision, recall = tp / n_pred, tp / n_gt
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "pred_status": pred_status, "pred_gt_index": pred_gt_index,
        "gt_stage_matched": [tuple(x) for x in gt_stage_matched],
        "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
        "precision": precision, "recall": recall, "f1": f1, "stage_tp": tuple(stage_tp),
        "iou_sum": iou_sum, "pred_metrics": pred_metrics,
    }


class Molmo3DDetEasyEvaluator(PredictionsEvaluator):
    """The 3-gate "easy" 3D-detection metric (2D IoU / depth ratio / centered 3D IoU, checked in that
    order — see ``classify_easy_matches``) as a training-time evaluator, alongside the existing AP
    (``Molmo3DDetEvaluator``) and 3D-IoU-threshold F1 (``Molmo3DDetF1Evaluator``) evaluators.

    Reports macro precision/recall/F1 (mean per image) plus a 4-stage miss-rate "funnel":
    ``miss_exists`` (of the examples with NO GT boxes, the fraction where the model predicted one
    anyway — a hallucination), then, pooled over every GT box: ``miss_loc``/``miss_loc_depth``/
    ``miss_all`` — what fraction have no prediction reaching stage 1 (2D IoU), stages 1+2
    (+ depth), and all 3 (the full match — this last one is exactly ``1 - recall``). Also breaks F1
    out by GT count — 0 / exactly 1 / >=2 GT boxes — since those are qualitatively different
    problems (hallucination avoidance, single-object localization, and crowded-scene detection).

    Reads GT/predictions the same way as ``Molmo3DDetEvaluator``/``Molmo3DDetF1Evaluator`` (``meta``
    needs ``gt_boxes``, ``K``, ``width``, ``height``; predictions come from the parsed message,
    falling back to the raw ``<boxes2d3d>`` text).

    With ``let_metrics`` it also matches the same boxes with ``classify_let_matches`` and reports the
    same F1 breakdown under ``let3d/``, with a ``miss_depth``/``miss_all`` funnel and ``mean_iou``
    (mean LET-IoU of the matches)."""

    metric_prefix: str = "easy3d"
    iou2d_thresh: float = EASY_IOU2D_THRESH
    depth_ratio_thresh: float = EASY_DEPTH_RATIO_THRESH
    iou3d_thresh: float = EASY_IOU3D_CENTERED_THRESH

    let_metrics: bool = True
    """Also report LET-style metrics (``classify_let_matches``) under ``let_metric_prefix``."""

    let_metric_prefix: str = "let3d"
    let_depth_ratio_thresh: float = LET_DEPTH_RATIO_THRESH
    let_iou3d_thresh: float = LET_IOU3D_THRESH

    min_confidence: float = 0.5
    """Boxes scoring below this are dropped before matching, so a low-confidence box costs nothing
    rather than diluting precision. A box reporting NO confidence is kept -- emitting one is a
    per-checkpoint capability, and dropping those would zero every older run."""

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None) -> Dict[str, float]:
        messages = predictions.get("messages")

        records: List[Dict] = []
        for i, meta in enumerate(metadatas):
            if "gt_boxes" not in meta or "K" not in meta:
                continue
            w, h = int(meta["width"]), int(meta["height"])
            message = messages[i] if messages is not None else None
            pred_boxes = Molmo3DDetEvaluator._pred_boxes_from_message(message, w, h, meta)
            kept = [p for p in pred_boxes
                    if p.get("score") is None or p["score"] >= self.min_confidence]
            n_low = len(pred_boxes) - len(kept)
            gt_items = [self._gt_item(g) for g in meta["gt_boxes"]]
            pred_items = [self._pred_item(p, w, h) for p in kept]
            r = classify_easy_matches(gt_items, pred_items, self.iou2d_thresh,
                                      self.depth_ratio_thresh, self.iou3d_thresh)
            rec = {"n_gt": r["n_gt"], "n_pred": r["n_pred"], "precision": r["precision"],
                   "recall": r["recall"], "f1": r["f1"], "stage_tp": r["stage_tp"],
                   "low_confidence": n_low}
            if self.let_metrics:
                lr = classify_let_matches(gt_items, pred_items, self.let_depth_ratio_thresh,
                                          self.let_iou3d_thresh)
                rec["let"] = {"n_gt": lr["n_gt"], "n_pred": lr["n_pred"], "precision": lr["precision"],
                              "recall": lr["recall"], "f1": lr["f1"], "stage_tp": lr["stage_tp"],
                              "iou_sum": lr["iou_sum"]}
            records.append(rec)

        # Gather every device's per-example records onto rank 0 (the miss-rate funnel is a global
        # pooled stat over all GT boxes, not something that reduces per-example — same pattern as
        # Molmo3DDetEvaluator's AP, which also needs the full pooled set on one rank).
        records = global_list(records)
        if get_global_rank() == 0:
            result = self._aggregate(records)
            if self.let_metrics:
                result.update(self._aggregate_let([r["let"] for r in records]))
        else:
            result = {}
        barrier()
        return result

    @staticmethod
    def _gt_item(g: Dict) -> Dict:
        return {"center": tuple(float(v) for v in g["center_cam"]),
                "size": tuple(float(v) for v in g["dimensions"]),
                "rotation": tuple(tuple(float(v) for v in row) for row in g["R_cam"]),
                "bbox_px": tuple(float(v) for v in g["bbox2D"])}

    @staticmethod
    def _pred_item(p: Dict, w: int, h: int) -> Dict:
        # p["bbox2d"] is in the [0, 1000] codec scale (same as Molmo3DDetEvaluator/F1Evaluator use);
        # convert to real pixels to match _gt_item's bbox2D convention.
        x1n, y1n, x2n, y2n = p["bbox2d"]
        return {"center": tuple(float(v) for v in p["center"]),
                "size": tuple(float(v) for v in p["dims_whl"]),
                "rotation": tuple(tuple(float(v) for v in row) for row in p["R"]),
                "bbox_px": (x1n / 1000.0 * w, y1n / 1000.0 * h, x2n / 1000.0 * w, y2n / 1000.0 * h)}

    def _aggregate(self, records: List[Dict]) -> Dict[str, float]:
        p = self.metric_prefix
        keys = (f"{p}/precision", f"{p}/recall", f"{p}/f1",
               f"{p}/miss_exists", f"{p}/miss_loc", f"{p}/miss_loc_depth", f"{p}/miss_all",
               f"{p}/f1_gt0", f"{p}/f1_gt1", f"{p}/f1_gt2plus", f"{p}/low_confidence")
        if not records:
            return {k: 0.0 for k in keys}
        n = len(records)
        precision = sum(r["precision"] for r in records) / n
        recall = sum(r["recall"] for r in records) / n
        f1 = sum(r["f1"] for r in records) / n
        total_gt = sum(r["n_gt"] for r in records)
        if total_gt > 0:
            stage_sum = [sum(r["stage_tp"][k] for r in records) for k in range(3)]
            miss = [1.0 - s / total_gt for s in stage_sum]
        else:
            miss = [0.0, 0.0, 0.0]

        # miss_exists: of the examples with NO ground truth boxes at all, what fraction had the
        # model predict one anyway (a hallucination) -- the "does it even exist" gate that precedes
        # the loc/depth/shape cascade, which only applies once there's something real to find.
        gt0_records = [r for r in records if r["n_gt"] == 0]
        miss_exists = (sum(1 for r in gt0_records if r["n_pred"] > 0) / len(gt0_records)
                      if gt0_records else 0.0)

        def mean_f1(predicate) -> float:
            vals = [r["f1"] for r in records if predicate(r["n_gt"])]
            return sum(vals) / len(vals) if vals else 0.0

        return {
            f"{p}/precision": precision, f"{p}/recall": recall, f"{p}/f1": f1,
            f"{p}/miss_exists": miss_exists,
            f"{p}/miss_loc": miss[0], f"{p}/miss_loc_depth": miss[1], f"{p}/miss_all": miss[2],
            f"{p}/f1_gt0": mean_f1(lambda n_gt: n_gt == 0),
            f"{p}/f1_gt1": mean_f1(lambda n_gt: n_gt == 1),
            f"{p}/f1_gt2plus": mean_f1(lambda n_gt: n_gt >= 2),
            f"{p}/low_confidence": sum(r.get("low_confidence", 0) for r in records) / n,
        }

    def _aggregate_let(self, records: List[Dict]) -> Dict[str, float]:
        p = self.let_metric_prefix
        keys = (f"{p}/precision", f"{p}/recall", f"{p}/f1", f"{p}/miss_exists", f"{p}/miss_depth",
                f"{p}/miss_all", f"{p}/mean_iou", f"{p}/f1_gt0", f"{p}/f1_gt1", f"{p}/f1_gt2plus")
        if not records:
            return {k: 0.0 for k in keys}
        n = len(records)
        total_gt = sum(r["n_gt"] for r in records)
        miss = ([1.0 - sum(r["stage_tp"][k] for r in records) / total_gt for k in range(2)]
                if total_gt else [0.0, 0.0])
        n_tp = sum(r["stage_tp"][1] for r in records)
        gt0 = [r for r in records if r["n_gt"] == 0]

        def mean_f1(predicate) -> float:
            vals = [r["f1"] for r in records if predicate(r["n_gt"])]
            return sum(vals) / len(vals) if vals else 0.0

        return {
            f"{p}/precision": sum(r["precision"] for r in records) / n,
            f"{p}/recall": sum(r["recall"] for r in records) / n,
            f"{p}/f1": sum(r["f1"] for r in records) / n,
            f"{p}/miss_exists": sum(1 for r in gt0 if r["n_pred"] > 0) / len(gt0) if gt0 else 0.0,
            f"{p}/miss_depth": miss[0], f"{p}/miss_all": miss[1],
            f"{p}/mean_iou": sum(r["iou_sum"] for r in records) / n_tp if n_tp else 0.0,
            f"{p}/f1_gt0": mean_f1(lambda k: k == 0),
            f"{p}/f1_gt1": mean_f1(lambda k: k == 1),
            f"{p}/f1_gt2plus": mean_f1(lambda k: k >= 2),
        }
