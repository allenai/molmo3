"""Scoring for the balanced SA-Co v5 sets, where points and masks take one code path.

Scoring follows SA-Co's oracle: a prediction is compared against every annotator's ground truth
and the best local F1 wins, EMPTY ground truths included (sam3/eval/cgf1_eval.py
`_select_best_scoring`, which explicitly prefers a candidate where no F1 is defined because both
sides are empty -- "we can assume it's a perfect prediction"). So a model that stays silent on a
query one annotator also saw nothing in is not penalised for agreeing with them. `_f1(0, 0, 0) = 1`
reproduces that preference, since nothing can beat it.

A consequence worth knowing when reading the balanced-sampling numbers: which class an example is
scored as therefore depends on what the model predicted, so the effective class balance is not the
one the sampler drew. `oracle_annotator=False` restricts the choice to non-empty ground truths,
which fixes the label to the example but is NOT the published metric and is not comparable to
SA-Co numbers.

The class balance is a sampling artifact, so anything mixing the classes is corrected. v5 keeps
every positive up to a cap and subsamples negatives hard, which leaves within-class rates
(`is_present_acc`, `is_absent_acc`, and the AUC) untouched but makes IL_MCC
and the pooled F1 meaningless unless each class is scaled back to its original size.
Instance-count views (`single_f1`, `low_freq_f1`, `med_freq_4_9_f1`, `high_freq_f1`) bucket on the
example's own count, never on the annotator the oracle chose, and `low_freq` excludes the
zero-instance examples that made v4's version track the refusal rate instead of pointing.

The two headline reads are `positive_f1` (pointing, threshold-free, population fixed by the
annotations) and `classification_acc` (the refusal decision, prevalence-free). `J` is the same
quantity as the latter rescaled, `2*classification_acc - 1`, and is kept because it is exactly the
prevalence-free factor of IL_MCC: `MCC = J * sqrt(pi(1-pi) / q(1-q))`, and only that second factor
is what the sampling moves.

For segmentation, `sam3_cgF1` / `sam3_pmF1` reproduce sam3/eval/cgf1_eval.py: micro-pooled counts,
Hungarian matching, IoU 0.5:0.95, its own oracle choice, crowd GTs ignored.
"""
import dataclasses
import logging
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import rankdata

from olmo.eval.predictions_evaluator import PredictionsEvaluator
from olmo.message import Points, Segmentation, VideoPoints
from olmo.torch_util import get_default_device, get_global_rank, get_world_size, is_distributed
from olmo.util import ann_to_rles, point_to_rle

log = logging.getLogger(__name__)

# Row layout gathered from every rank; one row per example.
# Each example has exactly two possible outcomes, neither depending on the threshold: OPEN_* if
# the confidence clears it, SHUT_* if not. Storing both lets any threshold be scored without
# re-running the mask matching.
(COL_SUBSET, COL_CONF, COL_WEIGHT, COL_POS_F1, COL_N_ANN_POS, COL_N_ANN_SETS, COL_GT_COUNT,
 COL_OPEN_F1, COL_OPEN_GT, COL_OPEN_PRED, COL_SHUT_F1, COL_SHUT_GT,
 COL_OPEN_IOU, COL_POS_IOU,
 # SAM 3's official cgF1 (segmentation only): the annotator its oracle picks, and its TP counts
 COL_S3_OPEN_GT, COL_S3_OPEN_TN, COL_S3_SHUT_GT) = range(17)
SAM3_IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
COL_S3_TP = 17  # first of len(SAM3_IOU_THRESHOLDS) columns
N_COLS = COL_S3_TP + len(SAM3_IOU_THRESHOLDS)

# Instance-count views. `low_freq` excludes the zero-instance examples, which made v4's version a
# proxy for the refusal rate (r = 0.997 with is_absent_acc). low/med/high are disjoint (1-3, 4-9,
# 10+, as in the tech report); the medium bucket is named `med_freq_4_9` so it can't be confused
# with v4's overlapping 3-10 `med_freq`. `single` is a subset of `low_freq`.
COUNT_BUCKETS = [
    ("zero", lambda c: c == 0),
    ("single", lambda c: c == 1),
    ("low_freq", lambda c: (c >= 1) & (c <= 3)),
    ("med_freq_4_9", lambda c: (c >= 4) & (c <= 9)),
    ("high_freq", lambda c: c >= 10),
]


def _f1(n_pred: float, n_gt: float, n_match: float) -> float:
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0
    precision, recall = n_match / n_pred, n_match / n_gt
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _count_matches(pred_rles: List[Dict], gt_rles: List[Dict], threshold: float) -> int:
    """Most pred/GT pairs that can be matched one-to-one above `threshold` IoU.

    Maximum-bipartite on the thresholded matrix rather than `linear_sum_assignment` on the IoUs:
    the assignment that maximises TOTAL IoU can clear the threshold on fewer pairs than one that
    just maximises the count, and the count is what F1 is built from.
    """
    if not pred_rles or not gt_rles:
        return 0
    is_crowd = [int(bool(g.get("iscrowd", 0))) for g in gt_rles]
    ious = np.asarray(mask_utils.iou(pred_rles, gt_rles, is_crowd))
    above = ious > threshold
    if not above.any():
        return 0
    matched = maximum_bipartite_matching(csr_matrix(above))
    return int((matched != -1).sum())


def _union_iou(pred_rles: List[Dict], gt_rles: List[Dict]) -> float:
    """IoU of the merged prediction against the merged ground truth, as the v4 seg evals score it.

    Empty against empty is a perfect 1.0; either one empty alone is 0.
    """
    if not pred_rles and not gt_rles:
        return 1.0
    if not pred_rles or not gt_rles:
        return 0.0
    strip = lambda rs: [{"size": r["size"], "counts": r["counts"]} for r in rs]
    return float(mask_utils.iou([mask_utils.merge(strip(pred_rles))],
                                [mask_utils.merge(strip(gt_rles))], [0])[0, 0])


def _sam3_scoring(pred_rles: List[Dict], sets: List[List[Dict]]) -> Tuple[int, int, np.ndarray]:
    """(GT count, is-TN, TPs per IoU threshold) for the annotator SAM 3's oracle picks.

    Follows sam3/eval/cgf1_eval.py: crowd GTs are ignored, predictions are matched to GTs by
    Hungarian on IoU, and the annotator is the one with the best local F1 averaged over the IoU
    thresholds, except that one where both sides are empty (a TN) always wins.
    """
    chosen = None
    for gt in sets:
        gt = [{"size": g["size"], "counts": g["counts"]} for g in gt if not g.get("iscrowd", 0)]
        if not gt and not pred_rles:
            return 0, 1, np.zeros(len(SAM3_IOU_THRESHOLDS))
        tp = np.zeros(len(SAM3_IOU_THRESHOLDS))
        if gt and pred_rles:
            ious = np.asarray(mask_utils.iou(pred_rles, gt, [0] * len(gt))).reshape(len(pred_rles), len(gt))
            r, c = linear_sum_assignment(-ious)
            tp = np.array([(ious[r, c] >= t).sum() for t in SAM3_IOU_THRESHOLDS], dtype=np.float64)
        fp, fn = len(pred_rles) - tp, len(gt) - tp
        prec, rec = tp / (tp + fp + 1e-4), tp / (tp + fn + 1e-4)
        local_f1 = float(np.mean(2 * prec * rec / (prec + rec + 1e-4)))
        if chosen is None or local_f1 > chosen[0]:
            chosen = (local_f1, len(gt), tp)
    return chosen[1], 0, chosen[2]


def _as_rle(mask) -> Dict:
    """One mask as an RLE, whether it arrived encoded or already decoded."""
    if isinstance(mask, np.ndarray):
        return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return mask


def _gt_sets(metadata) -> List[List[Dict]]:
    """Ground truth as a list of annotator sets, each a list of RLEs.

    SA-Co gives three annotators under `annotations`, which is what the oracle chooses between.
    Datasets with a single ground truth (PixMo) give a flat `masks` list, which becomes one set --
    the oracle is then a no-op and every metric reduces to the ordinary single-GT definition.
    `iscrowd` is carried through because `mask_utils.iou` scores a crowd region by containment.
    """
    if "annotations" in metadata:
        return [[dict(_as_rle(a["segmentation"]), iscrowd=a.get("iscrowd", 0))
                 for a in metadata["annotations"][part]] for part in "abc"]
    return [[dict(_as_rle(m), iscrowd=0) for m in (metadata.get("masks") or [])]]


class GroundingEvaluatorV5(PredictionsEvaluator):
    """Point and mask scoring for SA-Co v5.

    A predicted point becomes a one-pixel mask, so points and masks share one code path and
    differ only in `is_segmentation`.

    Computes our F1 metrics, SAM 3's official metrics for masks, and confidence metrics if the
    model returns confidence scores
    """

    requires_force_first_point: bool = dataclasses.field(default=True, kw_only=True)
    """`positive_f1` and `presence_auc` need the grounding the model would have made even where it
    would have refused; the confidence then stands in for the refusal decision."""

    subsets: Optional[List[str]] = None

    is_segmentation: bool = False
    """Masks rather than points. Sets the match threshold and enables the IoU metrics.

    A predicted point is scored as a one-pixel mask, so it only ever overlaps a real mask by
    ~1/area: masks match at IoU 0.5, points at any overlap at all."""

    confidence_threshold: float = 0.5
    """A grounding whose confidence falls below this is scored as if it predicted nothing."""

    threshold_steps: int = 100
    """Grid resolution for `optimal_f1`."""

    min_positive_annotators: int = 2
    """Annotators that must have seen something for `positive_f1` to score the example.

    Capped at however many ground truths the data has, so this is a majority on SA-Co's three
    annotators and simply "non-empty" on single-ground-truth sets."""

    oracle_annotator: bool = True
    """Pick the ground truth that scores best, empty ones included -- the SA-Co metric.

    False restricts the choice to non-empty ground truths, so refusing on an example any annotator
    marked positive scores 0 instead of 1. Stricter, and deliberately not comparable to published
    SA-Co numbers."""

    sample_rates: Optional[Dict[str, List[float]]] = None
    """`{subset: [positive_rate, negative_rate]}` overriding what the metadata records.

    A list rather than a tuple because OmegaConf rejects `Tuple[float, float]` as a field type.

    Only the class-mixing metrics use it. Leave it None to read `positive_sample_rate` /
    `negative_sample_rate` off each example, which is what the v5 builder writes -- the rate is
    kept/available, so it cannot be recovered from the caps alone and it varies ~20x across
    subsets (the pools differ by an order of magnitude while the cap is fixed)."""

    require_sample_rates: bool = True
    """Fail rather than silently reporting biased IL_MCC/f1 when the rates are missing.

    Set False for v4-style data, where every example was drawn at the same rate and the
    class-mixing metrics are unbiased with no correction."""

    def _predicted_rles(self, message, metadata, sets: List[List[Dict]]) -> List[Dict]:
        """The model's output as RLEs, whether it emitted masks or points."""
        for obj in message.multi_modal:
            if isinstance(obj, Segmentation):
                return [_as_rle(m) for m in ann_to_rles(obj.masks)]
        points = []
        for obj in message.multi_modal:
            if isinstance(obj, (Points, VideoPoints)):
                points = [c[-2:] for c in obj.coordinates]
                break
        if not points:
            return []
        gt = [m for one_set in sets for m in one_set]
        pts = np.asarray(points, dtype=np.float64)
        if not gt:
            # Nothing to match against; only the count is used downstream.
            size = metadata.get("image_size")
            mask_w, mask_h = size if size else (int(pts[:, 0].max()) + 1, int(pts[:, 1].max()) + 1)
        else:
            mask_h, mask_w = gt[0]["size"]
            # SA-Co occasionally annotates masks at a higher resolution than the image the model
            # saw, so points move into mask space. Absent `image_size` the two are assumed to
            # share a space already, which is what the single-GT datasets do.
            size = metadata.get("image_size")
            if size is not None and (mask_h, mask_w) != (size[1], size[0]):
                pts = pts * np.array([mask_w / size[0], mask_h / size[1]])[None, :]
        pts = np.minimum(np.round(pts), np.array([mask_w, mask_h])[None, :] - 1)
        pts = np.maximum(pts, 0)
        return [point_to_rle(p, mask_h, mask_w) for p in pts]

    @property
    def iou_threshold(self) -> float:
        return 0.5 if self.is_segmentation else 1e-8

    @staticmethod
    def _confidence(message) -> float:
        for obj in message.multi_modal:
            conf = getattr(obj, "confidence", None)
            if conf is not None:
                return float(conf)
        return np.nan

    def _rows(self, metadatas, predictions, subsets: List[str]) -> np.ndarray:
        subset_ix = {s: i for i, s in enumerate(subsets)}
        rows = np.zeros([len(metadatas), N_COLS], dtype=np.float64)
        for i, (message, metadata) in enumerate(zip(predictions["messages"], metadatas)):
            sets = _gt_sets(metadata)
            # Bucket on the example's own instance count (v4 takes the max over annotators), so
            # membership cannot move with what the model predicted.
            gt_count = max((len(one_set) for one_set in sets), default=0)
            pred = self._predicted_rles(message, metadata, sets)
            n_annotators_positive = metadata.get("n_annotators_positive")
            if n_annotators_positive is None:  # data that records no per-annotator split
                n_annotators_positive = sum(1 for one_set in sets if one_set)

            # SA-Co's oracle: score against every ground truth and keep the best, the empty ones
            # included, so a model that agrees with an annotator who saw nothing is not penalised
            # for it. Ties keep the earliest annotator.
            candidates = sets if self.oracle_annotator else ([s for s in sets if s] or [[]])
            best, raw_n_gt, raw_n_match, pos_f1 = -1.0, 0, 0, 0.0
            best_set, best_pos_set = [], []
            for gt_rles in candidates:
                matches = _count_matches(pred, gt_rles, self.iou_threshold)
                score = _f1(len(pred), len(gt_rles), matches)
                if score > best:
                    best, raw_n_gt, raw_n_match, best_set = score, len(gt_rles), matches, gt_rles
                if gt_rles and (not best_pos_set or score > pos_f1):
                    # Best non-empty ground truth, raw prediction: localisation with the refusal
                    # decision taken out. Only isolates it while force_first_point is on.
                    pos_f1, best_pos_set = score, gt_rles
            # IoU is scored against whichever ground truth F1 selected, so the two agree.
            open_iou = _union_iou(pred, best_set) if self.is_segmentation else 0.0
            pos_iou = _union_iou(pred, best_pos_set) if self.is_segmentation else 0.0

            # The threshold applies BEFORE the oracle, not after: a low-confidence grounding
            # stands for a refusal, and the oracle grades a refusal against an empty ground truth
            # where one exists. Scoring the raw prediction first would grade it against a NON-empty
            # annotator instead, which is not what the model would have produced. An empty
            # prediction ties every candidate at f1=0 bar the empty ones, so no re-matching needed.
            shut_f1 = 1.0 if any(not c for c in candidates) else 0.0
            shut_gt = 0 if any(not c for c in candidates) else len(candidates[0])
            conf = self._confidence(message)

            subset = metadata.get("subset", subsets[0])
            # The de-biasing factor follows the pool the example was DRAWN from, which under the
            # oracle is not the class it ends up scored as.
            drawn_positive = n_annotators_positive > 0
            if self.sample_rates and subset in self.sample_rates:
                rate = self.sample_rates[subset][0 if drawn_positive else 1]
            else:
                key = "positive_sample_rate" if drawn_positive else "negative_sample_rate"
                rate = metadata.get(key)
                if rate is None:
                    if self.require_sample_rates:
                        raise ValueError(
                            f"{key} missing from example metadata; IL_MCC/f1 would be "
                            f"biased by the class subsampling. Pass `sample_rates`, or set "
                            f"`require_sample_rates=False` if the data was not subsampled.")
                    rate = 1.0
            rows[i, :COL_S3_OPEN_GT] = [
                subset_ix[subset], conf, 1.0 / max(float(rate), 1e-12),
                pos_f1, n_annotators_positive, len(sets), gt_count,
                max(best, 0.0), raw_n_gt, len(pred), shut_f1, shut_gt,
                open_iou, pos_iou,
            ]
            if self.is_segmentation:
                s3_gt, s3_tn, s3_tp = _sam3_scoring(pred, sets)
                # a refusal is an empty prediction, which the same oracle scores
                s3_shut_gt, _, _ = _sam3_scoring([], sets)
                rows[i, COL_S3_OPEN_GT:COL_S3_TP] = [s3_gt, s3_tn, s3_shut_gt]
                rows[i, COL_S3_TP:] = s3_tp
        return rows

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        subsets = self.subsets if self.subsets is not None else ["all"]

        # Each ranks scores its own examples, then the scores are aggregated on to rank0
        log.info("Scoring rows...")
        rows = self._rows(metadatas, predictions, subsets)

        log.info("Gathering rows...")
        all_rows = _gather_rows(rows)

        log.info("Computing metrics...")
        if all_rows is None:
            return {}

        metrics = {}
        per_subset, parts = [], []
        for ix, subset in enumerate(subsets):
            part = all_rows[all_rows[:, COL_SUBSET] == ix]
            parts.append(part)
            got = self._metrics(part, self.confidence_threshold)
            per_subset.append(got)
            if self.subsets is not None:
                metrics.update({f"{subset}/{k}": v for k, v in got.items()})
        keys = sorted({k for m in per_subset for k in m})
        for key in keys:
            vals = [m[key] for m in per_subset if key in m]
            if vals:
                metrics[key] = float(np.mean(vals))
        # A mean over fewer subsets is not comparable to one over all of them, so say how many.
        metrics["n_subsets"] = float(sum(1 for m in per_subset if m))
        # Micro-average: one score over every example pooled, rather than a mean of per-subset
        # scores. The class-mixing metrics stay population-weighted through the per-example
        # weights, so those are scores over the whole population. The within-class rates pool
        # the sample, whose subsets v5 caps to near-equal size.
        if len(subsets) > 1:
            micro = self._metrics(all_rows, self.confidence_threshold)
            metrics.update({f"micro/{k}": v for k, v in micro.items()})
        if np.isfinite(all_rows[:, COL_CONF]).any():
            metrics.update(self._optima(parts))
        return metrics

    def _metrics(self, rows: np.ndarray, threshold: float) -> Dict[str, float]:
        if len(rows) == 0:
            return {}
        conf = rows[:, COL_CONF]
        # A text-only answer emits no patch token and so has no confidence. Those are refusals,
        # and a handful of them must not suppress the confidence metrics for the whole eval.
        conf_known = np.isfinite(conf)
        has_conf = bool(conf_known.any())

        refused = conf_known & (conf < threshold)
        f1 = np.where(refused, rows[:, COL_SHUT_F1], rows[:, COL_OPEN_F1])
        has_gt = np.where(refused, rows[:, COL_SHUT_GT], rows[:, COL_OPEN_GT]) > 0
        has_pred = (~refused) & (rows[:, COL_OPEN_PRED] > 0)
        tp = float((has_gt & has_pred).sum())
        fn = float((has_gt & ~has_pred).sum())
        fp = float((~has_gt & has_pred).sum())
        tn = float((~has_gt & ~has_pred).sum())

        out = {
            "il_tp": tp, "il_fn": fn, "il_fp": fp, "il_tn": tn,
            "n_positive": float(has_gt.sum()), "n_negative": float((~has_gt).sum()),
        }
        # The de-biasing factors only live in the in-memory metadata, so record what was actually
        # applied: without this nobody can check or redo the correction from metrics.json alone.
        # n / sum(1/rate) recovers the rate exactly when it is constant, and is the effective rate
        # otherwise.
        weights = rows[:, COL_WEIGHT]
        for tag, mask in [("positive", has_gt), ("negative", ~has_gt)]:
            total = float(weights[mask].sum())
            if total > 0:
                out[f"{tag}_sample_rate"] = float(mask.sum()) / total
        # Within-class, so the subsampling never enters.
        out["is_present_acc"] = tp / (tp + fn) if tp + fn else 0.0
        out["is_absent_acc"] = tn / (tn + fp) if tn + fp else 0.0
        # Mean of the two within-class rates, so the class balance never enters it. Does
        # depend on the confidence threshold: it scores the decision as actually made.
        out["classification_acc"] = (out["is_present_acc"] + out["is_absent_acc"]) / 2
        out["J"] = out["is_present_acc"] + out["is_absent_acc"] - 1

        # Class-mixing: scale each example back by how heavily its class was subsampled. Carried
        # per example rather than looked up per subset, so a mixture of rates is handled correctly.
        c_tp = float(weights[has_gt & has_pred].sum())
        c_fn = float(weights[has_gt & ~has_pred].sum())
        c_fp = float(weights[~has_gt & has_pred].sum())
        c_tn = float(weights[~has_gt & ~has_pred].sum())
        den = ((c_tp + c_fp) * (c_tp + c_fn) * (c_tn + c_fp) * (c_tn + c_fn)) ** 0.5
        out["IL_MCC"] = float((c_tp * c_tn - c_fp * c_fn) / den) if den > 0 else 0.0
        out["f1"] = float((f1 * weights).sum() / weights.sum())

        if self.is_segmentation:
            # Empty-vs-empty is a perfect IoU, so a correct refusal scores 1 exactly as in f1.
            iou = np.where(refused, rows[:, COL_SHUT_F1], rows[:, COL_OPEN_IOU])
            out["mean_iou"] = float((iou * weights).sum() / weights.sum())
            if has_gt.any():
                out["positive_macro_iou"] = float(iou[has_gt].mean())
            out.update(self._sam3_metrics(rows, refused, weights))

        counts = rows[:, COL_GT_COUNT]
        for bucket, select in COUNT_BUCKETS:
            in_bucket = select(counts)
            out[f"{bucket}_n"] = float(in_bucket.sum())
            if in_bucket.any():
                out[f"{bucket}_f1"] = float(f1[in_bucket].mean())

        # Localisation on examples enough annotators agreed carry something, scored against the
        # best non-empty ground truth with no confidence threshold. No threshold and no prevalence
        # correction enter it, and the population is fixed by the annotations rather than by what
        # the model predicted, which is what makes it the stable read.
        need = np.minimum(self.min_positive_annotators, rows[:, COL_N_ANN_SETS])
        is_positive = rows[:, COL_N_ANN_POS] >= need
        if is_positive.any():
            out["positive_f1"] = float(rows[is_positive, COL_POS_F1].mean())
            out["positive_f1_n"] = float(is_positive.sum())
            if self.is_segmentation:
                out["positive_iou"] = float(rows[is_positive, COL_POS_IOU].mean())

        if has_conf:
            out["n_no_confidence"] = float((~conf_known).sum())
            auc = _auc(conf[conf_known], has_gt[conf_known])
            if auc is not None:
                out["presence_auc"] = auc
        return out

    @staticmethod
    def _sam3_metrics(rows: np.ndarray, refused: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
        """SAM 3's official pmF1 / cgF1 (sam3/eval/cgf1_eval.py CGF1Eval.accumulate).

        pmF1 pools TP/FP/FN over the examples with a GT, averaged over IoU 0.5:0.95; cgF1 is pmF1
        times the image-level MCC. Counts carry the per-example class weights, as IL_MCC above.
        """
        n_dt = np.where(refused, 0, rows[:, COL_OPEN_PRED])
        gt = np.where(refused, rows[:, COL_S3_SHUT_GT], rows[:, COL_S3_OPEN_GT])
        tn = np.where(refused, rows[:, COL_S3_SHUT_GT] == 0, rows[:, COL_S3_OPEN_TN] > 0)
        tp = np.where(refused[:, None], 0.0, rows[:, COL_S3_TP:])
        il_tp, il_fp = (gt > 0) & (n_dt > 0), (gt == 0) & (n_dt > 0)
        il_fn = (gt > 0) & (n_dt == 0)
        c_tp, c_fp, c_tn, c_fn = (float(weights[m].sum()) for m in (il_tp, il_fp, tn, il_fn))
        den = ((c_tp + c_fp) * (c_tp + c_fn) * (c_tn + c_fp) * (c_tn + c_fn)) ** 0.5 + 1e-6
        mcc = (c_tp * c_tn - c_fp * c_fn) / den
        pos = il_tp | il_fn
        w = weights[pos, None]
        TP = (tp[pos] * w).sum(0)
        FN = ((gt[pos, None] - tp[pos]) * w).sum(0)
        PFP = (np.where(il_tp[pos, None], n_dt[pos, None] - tp[pos], 0.0) * w).sum(0)
        prec, rec = TP / (TP + PFP + 1e-4), TP / (TP + FN + 1e-4)
        pmf1 = 2 * prec * rec / (prec + rec + 1e-4)
        return {"sam3_pmF1": float(pmf1.mean()), "sam3_cgF1": float(pmf1.mean() * mcc),
                "sam3_pmF1@0.5": float(pmf1[0]), "sam3_cgF1@0.5": float(pmf1[0] * mcc),
                "sam3_IL_MCC": float(mcc)}

    @staticmethod
    def _f1_at(rows: np.ndarray, threshold: float) -> float:
        """Pooled f1 for one subset at `threshold`, without redoing the mask matching."""
        conf = rows[:, COL_CONF]
        refused = np.isfinite(conf) & (conf < threshold)
        f1 = np.where(refused, rows[:, COL_SHUT_F1], rows[:, COL_OPEN_F1])
        w = rows[:, COL_WEIGHT]
        return float((f1 * w).sum() / w.sum())

    def _optima(self, parts: List[np.ndarray]) -> Dict[str, float]:
        """Best f1 over ONE threshold shared by every subset.

        Swept across subsets rather than within them: a per-subset optimum is not reachable by any
        single configuration, and on SA-Co it is worth only ~0.2 pts more than the shared one.
        Selecting the threshold on the eval costs nothing at this size -- cross-fitting it on half
        the data moved f1 by 0.00 pts over 34k examples -- but the value needs that threshold
        shipped with it, so it is reported alongside.
        """
        best_t, best = self.confidence_threshold, -1.0
        for t in np.linspace(0.0, 1.0, self.threshold_steps + 1):
            got = [self._f1_at(p, float(t)) for p in parts if len(p)]
            score = float(np.mean(got)) if got else 0.0
            if score > best:
                best_t, best = float(t), score
        return {"optimal_f1": best, "optimal_f1_threshold": best_t}


def _gather_rows(rows: np.ndarray) -> Optional[np.ndarray]:
    """Every rank's rows, concatenated on rank 0; None elsewhere.

    Plain tensors rather than `gather_object`, which would pickle each shard and stage it on
    whatever `torch.cuda.current_device()` happens to be under NCCL. Ranks hold different numbers
    of examples, so the counts go first and the rows are padded to the largest before the gather.
    Gathered to rank 0 alone -- the other ranks do not report, so shipping them a copy of the
    whole eval is wasted bandwidth.
    """
    if not is_distributed():
        return rows
    device = get_default_device()
    rank, world = get_global_rank(), get_world_size()

    counts = torch.zeros(world, dtype=torch.long, device=device)
    counts[rank] = len(rows)
    dist.all_reduce(counts)
    # At least one row so no backend has to handle a zero-sized collective.
    padded = torch.zeros([max(int(counts.max()), 1), N_COLS], dtype=torch.float64, device=device)
    if len(rows):
        padded[:len(rows)] = torch.as_tensor(rows, dtype=torch.float64, device=device)

    holder = [torch.empty_like(padded) for _ in range(world)] if rank == 0 else None
    dist.gather(padded, holder, dst=0)
    if rank != 0:
        return None
    parts = [t[:n].cpu().numpy() for t, n in zip(holder, counts.cpu().tolist()) if n]
    return np.concatenate(parts, 0) if parts else np.zeros([0, N_COLS])


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """P(score of a positive > score of a negative), ties counted as half.

    Prevalence-free -- it only ever compares a positive against a negative -- so unlike MCC this
    needs no correction for the subsampling.
    """
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
