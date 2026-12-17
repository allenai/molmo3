"""Evaluators for embodied-reasoning (ER) benchmarks.

The scoring matches molmo2's ``olmo/eval/er_pointing_eval.py``, so metrics are comparable with
it. Per-example scores are gathered before aggregating, rather than using ``global_mean_dict``,
so every rank reports the same per-category keys.

``ErPointingEval`` scores predicted points against a ground-truth region,
reporting the conventions used by the ER benchmark literature (see
``pointing_scores``; every metric sees every emitted point, in emission order):

- ``success``: 1 if the model produced at least one point and every predicted
  point lies inside the region (RefSpatial-Bench / PointBench convention).
- ``point_rate``: fraction of predicted points inside the region, 0 if no
  points were produced (RoboPoint / Where2Place / VABench-P convention).
- ``any_in_mask``: 1 if at least one predicted point lies inside the region --
  the MolmoAct2 paper-time protocol (VLMEvalKit ``evaluate_pointing``, used
  for every pointing benchmark in its Table 3).
- ``first_in_mask``: 1 if the first emitted point lies inside the region.
- ``pointarena``: the official PointArena Point-Bench criterion (first point
  only, except the ``counting`` category: exactly the annotated ``count``
  points, all in the mask).
- ``robospatial``: the official RoboSpatial-Eval criterion (any of the first
  two emitted points in the region).

The region comes from example metadata: a boolean (H, W) ``mask``, or an
absolute-pixel ``bbox`` [x1, y1, x2, y2] when no mask exists.

For multi-image examples the preprocessor records ``image_group_size``
alongside ``image_size``; the ground truth is on the first image, so points are
parsed with their image index and only those on image 1 are scored (points the
model puts on other images count as misses).

Predictions are parsed both as Molmo point tags and as RoboPoint-style
"[(x, y), ...]" tuples normalized to [0, 1] (the answer format Molmo2-ER was
finetuned to produce), keeping whichever parse recovers more points.

``ErTraceEval`` scores visual traces (ordered waypoints) with the official
VABench-V / ShareRobot-V protocol (Embodied-R1, arXiv:2508.13998 and
Embodied-R1.5, arXiv:2606.11324): predictions are scaled to the benchmark's
0-999 coordinate grid, both trajectories are linearly interpolated to a
common length, then RMSE = sqrt(mean(dx^2 + dy^2)) and
MAE = mean((|dx| + |dy|) / 2) are averaged over examples with a valid
(2+ point) prediction. DFD (discrete Frechet distance) is computed on the
un-interpolated trajectories, as in the official EmbodiedEvalKit (which also
clamps per-example distances to 1000; we do not).

``TraceSpatialEval`` scores TraceSpatial-Bench (RoboTracer, arXiv:2512.13660)
in the paper's 2D setting: start-in-mask / end-in-destination-bbox rates plus
path RMSE / MAE / Hausdorff / discrete Frechet on [0, 1]-normalized traces
arc-length-resampled to 100 points.

``TraceSpatial3DEval`` scores the same benchmark in the paper's 3D setting
(metric-depth waypoints; the protocol RoboBrain-2.5 reports): 3D start / end
success within 0.2 m, TSDF-based collision checking along the trace, their
conjunction as ``success``, and 3D path metrics in meters. Needs open3d, which
is not installed by default;
the import is lazy, so only ``tracespatial_bench_3d`` requires it.

``ErYesNoEval`` scores plain yes/no questions (RoboSpatial-Home configuration
and compatibility subsets) by accuracy, with per-``category`` breakdowns.

``ErPioS3Eval`` reports generation-side parse stats for PIO-S3 (visual trace
prediction); its real metric is the ER1.5 EmbodiedEvalKit's offline LLM
trajectory judge, which this repo does not include.

``ErOpenEQAEval`` scores OpenEQA open-ended video QA with Meta's open-eqa
LLM-as-judge (mmbench 1-5 template, binary mark >= 4), following the reference
ER eval protocol; without an
OPENAI_API_KEY it saves predictions unscored for offline judging.

Point-Bench joins the suite as task ``point_bench_er`` (``PointBenchErConfig``
in er_benchmarks.py) — the native ``point_bench`` dataset and prompt, plus the
annotated ``count`` of the counting examples in metadata, scored by
``ErPointingEval`` like every other ER pointing benchmark. Its headline is the official
PointArena criterion ``pointarena``; the plain ``point_bench`` task keeps the strict
all-in-mask evaluator.

``image_size`` is added to example metadata automatically by the preprocessor.
"""
import logging
import re
from collections import defaultdict
from typing import Optional

import numpy as np
import torch.distributed as dist

from olmo.eval.molmo_prediction_evaluators import PointBenchEval
from olmo.eval.predictions_evaluator import PredictionsEvaluator
from olmo.eval.vqa import select_mc_option
from olmo.preprocessing.point_formatter import (
    extract_image_points,
    extract_multi_image_points,
)

log = logging.getLogger(__name__)


def _all_gather_concat(items: list) -> list:
    """Concatenate per-rank lists using a single collective.

    Every evaluator here aggregates with this and returns plain floats so that
    each rank reports an identical set of metric keys. Returning per-rank
    lists instead would make the harness run one collective per key, and
    data-dependent keys (e.g. per-category scores computed from that rank's
    shard of the data) then deadlock the process group."""
    if not (dist.is_available() and dist.is_initialized()):
        return items
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, items)
    return [x for rank_items in gathered for x in rank_items]


def _point_in_region(x, y, metadata, image_w, image_h):
    if metadata.get("mask") is not None:
        return PointBenchEval.is_point_in_mask(x, y, metadata["mask"], image_w, image_h)
    x1, y1, x2, y2 = metadata["bbox"]
    return bool(x1 <= x <= x2 and y1 <= y <= y2)


# RoboPoint-style answers, e.g. "[(0.66, 0.79), (0.5, 0.31)]" with x, y
# normalized to [0, 1] -- the format Molmo2-ER was finetuned to produce.
# Values above 1 are deliberately not matched so that prose containing pixel
# numbers is not misread as points.
_NORM_TUPLE_RE = re.compile(r"\(\s*(0?\.\d+|[01](?:\.0+)?)\s*,\s*(0?\.\d+|[01](?:\.0+)?)\s*\)")


def _extract_image_points(predictions, ix, image_w, image_h):
    """molmo2's ``evaluators._extract_image_points``.

    ``PredictionsEvaluators`` flattens a molmo3 ``messages`` output into
    ``predictions["points"]`` with x, y in absolute pixels as the trailing two
    columns: (image_ix, x, y) for ``Points``, (timestamp, x, y) for
    ``VideoPoints`` and (object_ix, timestamp, x, y) for ``VideoTracks``. Only
    those two are kept (molmo2 drops the single leading column; a trace answered
    in track grammar used to reach the scorers as (t, x, y) and crash them).

    ONE deliberate difference from molmo2, forced by how that key is populated. molmo2 sets ``pred["points"]`` per *batch*, only when the model
    produced grounding tokens at all, so a model that answers in point *text*
    never has the key and is scored by the tag parser. Here it is added for
    every example as soon as the output is a ``messages`` object -- which is
    always, for molmo3 -- and leaves it empty when that example carried no
    ``Points``. Keying on presence alone would therefore hard-zero any
    checkpoint that answers in text tags (the molmo3 stage-1 checkpoint does
    exactly that). Falling back per example restores molmo2's behaviour and
    cannot change it where points exist: ``_render_message_text`` renders
    grounding coordinates back into the same ``<point>`` tags this parser
    reads, so the two routes agree wherever both are available.
    """
    points = []
    if "points" in predictions:
        points = predictions["points"][ix]
        if len(points) > 0:
            points = np.asarray(points)[:, -2:]
    if len(points) == 0:
        text = predictions["predictions_text"][ix]
        points = extract_image_points(text, image_w, image_h)
    return points


def _extract_points_with_fallback(predictions, ix, image_w, image_h):
    points = _extract_image_points(predictions, ix, image_w, image_h)
    tuples = [
        (float(x) * image_w, float(y) * image_h)
        for x, y in _NORM_TUPLE_RE.findall(predictions["predictions_text"][ix])]
    # The legacy Molmo point parser can match a single low-precision pair
    # inside a RoboPoint-style tuple list (e.g. "(0.5, 0.5)" in "[(0.5, 0.5),
    # (0.4766, 0.5312)]"), so use whichever parse recovers more points
    if len(tuples) > len(points):
        return tuples
    return points


def _extract_points_and_size(predictions, ix, metadata):
    """Predicted (x, y) points plus the (w, h) of the scored image.

    Multi-image examples are scored against the first image; points on other
    images are dropped (counting as misses through point_rate/success).

    NOTE the ``image_size`` branch is checked first, which matters here: unlike
    molmo2, molmo3's preprocessor sets ``image_group_size`` on *every* example
    (single-image included) and only adds ``image_size`` when there is exactly
    one image. Ordering the checks this way keeps single-image behaviour
    identical to molmo2's; the group branch is reached only for genuine
    multi-image examples, as in molmo2."""
    if metadata.get("image_size") is not None:
        image_w, image_h = metadata["image_size"]
        return _extract_points_with_fallback(predictions, ix, image_w, image_h), image_w, image_h
    sizes = metadata["image_group_size"]
    widths, heights = zip(*sizes)
    text = predictions["predictions_text"][ix]
    try:
        points = extract_multi_image_points(text, list(widths), list(heights))
    except IndexError:
        # Model referenced an image index that does not exist
        points = []
    n_points = len(points)
    # image indices in the text are one-based
    points = [(x, y) for image_ix, x, y in points if int(image_ix) == 1]
    if n_points and not points:
        log.warning(f"All {n_points} predicted points are on a non-target image")
    return points, sizes[0][0], sizes[0][1]


def pointing_scores(in_region, metadata):
    """Per-example pointing metrics from the in-region flags of the predicted
    points, in the order the model emitted them (empty = no prediction).
    Byte-identical to molmo2's ``er_pointing_eval.pointing_scores``.

    - ``success``: every point in the region (strict all-in-mask)
    - ``point_rate``: fraction of points in the region (partial credit)
    - ``any_in_mask``: at least one point in the region (MolmoAct2 Table 3)
    - ``first_in_mask``: the first emitted point is in the region
    - ``pointarena``: the official Point-Bench criterion, as implemented by
      PointArena's own ``model_evaluator.py`` / ``molmo_evaluator.py``
      (github.com/pointarena/pointarena): for the ``counting`` category the
      model must emit exactly the annotated ``count`` points and every one
      must be in the mask; for every other category only the *first* emitted
      point is kept and scored. Without a ``count`` annotation the counting
      branch falls back to all-in-mask; on benchmarks without a counting
      category it equals ``first_in_mask``.
    - ``robospatial``: the official RoboSpatial-Eval criterion
      (github.com/chanhee-luke/RoboSpatial-Eval ``evaluation.py``,
      ``num_points_to_match: 2``): only the first *two* emitted points are kept
      and the example is correct if *any* of them is in the region. Only the
      selection rule is borrowed -- the points are our own parse, not its
      tuple regex.
    - ``no_pred``: no point parsed (every other metric is 0)
    """
    if not in_region:
        return dict(success=0.0, point_rate=0.0, any_in_mask=0.0,
                    first_in_mask=0.0, pointarena=0.0, robospatial=0.0, no_pred=1.0)
    first_in_mask = float(in_region[0])
    if metadata.get("category") == "counting":
        expected = metadata.get("count")
        pointarena = float(
            all(in_region) and (expected is None or len(in_region) == int(expected)))
    else:
        pointarena = first_in_mask
    return dict(
        success=float(all(in_region)),
        point_rate=sum(in_region) / len(in_region),
        any_in_mask=float(any(in_region)),
        first_in_mask=first_in_mask,
        pointarena=pointarena,
        robospatial=float(any(in_region[:2])),
        no_pred=0.0)


class ErPointingEval(PredictionsEvaluator):
    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            points, image_w, image_h = _extract_points_and_size(predictions, ix, metadata)
            in_region = [
                _point_in_region(x, y, metadata, image_w, image_h)
                for x, y in points
            ]
            example_scores = pointing_scores(in_region, metadata)
            if "predictions" in predictions and tokenizer is not None:
                # no end token: the answer hit the generation cap
                tokens = np.asarray(predictions["predictions"][ix])
                example_scores["cut_off"] = float(not np.any(tokens == tokenizer.eos_token_id))
            per_example.append((metadata.get("category"), example_scores))

        scores = defaultdict(list)
        by_category = defaultdict(lambda: defaultdict(list))
        for category, example_scores in _all_gather_concat(per_example):
            for k, v in example_scores.items():
                scores[k].append(v)
                if category:
                    by_category[category][k].append(v)

        out = {k: float(np.mean(v)) for k, v in scores.items()}
        for category, cat_scores in by_category.items():
            for k, v in cat_scores.items():
                out[f"{category}/{k}"] = float(np.mean(v))
        return out


def interpolate_trajectory(trajectory: np.ndarray, new_length: int) -> np.ndarray:
    """Linearly resample an (N, 2) trajectory to (new_length, 2)"""
    old_indices = np.arange(len(trajectory))
    new_indices = np.linspace(0, len(trajectory) - 1, new_length)
    return np.stack([
        np.interp(new_indices, old_indices, trajectory[:, 0]),
        np.interp(new_indices, old_indices, trajectory[:, 1]),
    ], -1)


def interpolate_trajectory_arclength(trajectory: np.ndarray, new_length: int) -> np.ndarray:
    """Resample an (N, 2) trajectory to new_length points uniform in arc length"""
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(trajectory, axis=0), axis=-1))])
    if t[-1] == 0:  # degenerate trajectory with all points equal
        return np.repeat(trajectory[:1], new_length, 0)
    new_t = np.linspace(0, t[-1], new_length)
    return np.stack([
        np.interp(new_t, t, trajectory[:, 0]),
        np.interp(new_t, t, trajectory[:, 1]),
    ], -1)


def discrete_frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Discrete Frechet distance between (N, 2) and (M, 2) trajectories"""
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    ca = np.empty_like(dist)
    ca[0, 0] = dist[0, 0]
    for i in range(1, len(a)):
        ca[i, 0] = max(ca[i - 1, 0], dist[i, 0])
    for j in range(1, len(b)):
        ca[0, j] = max(ca[0, j - 1], dist[0, j])
    for i in range(1, len(a)):
        for j in range(1, len(b)):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), dist[i, j])
    return float(ca[-1, -1])


def hausdorff_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Hausdorff distance between (N, 2) and (M, 2) point sets"""
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(max(dist.min(1).max(), dist.min(0).max()))


TRACE_NO_ANSWER_RMSE = 1000.0  # also the per-example cap of `rmse_all`


def trace_rmse_all_term(pred, gt, rmse: Optional[float]) -> float:
    """One example's contribution to ``rmse_all`` (VABench-V / ShareRobot-V).

    The official EmbodiedEvalKit average (``rmse``) drops every example whose
    answer is not a 2+ point trace, with no penalty, so a model that answers
    less is scored on an easier, self-selected subset. ``rmse_all`` keeps the
    denominator at ALL examples:

    - 2+ points: the example's ordinary RMSE (``rmse``, passed in);
    - exactly 1 point: scored as the trace that never leaves that point, i.e.
      the RMS distance from it to every ground-truth waypoint;
    - no point (nothing parsed): ``TRACE_NO_ANSWER_RMSE``.

    Every term is capped at ``TRACE_NO_ANSWER_RMSE`` (the kit's own per-example
    clamp), so answering never scores worse than not answering. ``pred`` and
    ``gt`` are (N, 2) on the 0-999 grid."""
    if rmse is None:
        if len(pred) == 0 or len(gt) == 0:
            return TRACE_NO_ANSWER_RMSE
        # one side is a single point: broadcast it against the other trace
        diffs = np.asarray(pred, dtype=np.float64).reshape(-1, 1, 2) - \
            np.asarray(gt, dtype=np.float64).reshape(1, -1, 2)
        rmse = float(np.sqrt(np.mean(np.sum(diffs ** 2, -1))))
    return float(min(rmse, TRACE_NO_ANSWER_RMSE))


class ErTraceEval(PredictionsEvaluator):
    TRACE_SCALE = 999  # VABench traces use a 0-999 coordinate grid
    # EmbodiedEvalKit caps every per-example distance at the grid size before
    # averaging (`min(float(rmse), 1000)`, likewise mae / dfd).
    MAX_DISTANCE = 1000.0

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        all_terms = []  # (rmse_all term, number of predicted points), every example
        for ix, metadata in enumerate(metadatas):
            image_w, image_h = metadata["image_size"]
            gt = np.asarray(metadata["trajectory"], dtype=np.float64)
            points = _extract_points_with_fallback(predictions, ix, image_w, image_h)
            pred = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            pred[:, 0] = pred[:, 0] / image_w * self.TRACE_SCALE
            pred[:, 1] = pred[:, 1] / image_h * self.TRACE_SCALE
            if len(points) <= 1 or len(gt) <= 1:
                # Official protocol drops examples without a valid trajectory
                # from the RMSE/MAE averages, tracked here as invalid_rate;
                # `rmse_all` scores them instead (see trace_rmse_all_term)
                per_example.append(None)
                all_terms.append((trace_rmse_all_term(pred, gt, None), len(pred)))
                continue
            dfd = discrete_frechet_distance(pred, gt)
            new_length = max(len(pred), len(gt))
            pred = interpolate_trajectory(pred, new_length)
            gt = interpolate_trajectory(gt, new_length)
            diffs = pred - gt
            rmse = min(float(np.sqrt(np.mean(np.sum(diffs ** 2, -1)))), self.MAX_DISTANCE)
            per_example.append((
                rmse,
                min(float(np.mean(np.sum(np.abs(diffs), -1) / 2)), self.MAX_DISTANCE),
                min(dfd, self.MAX_DISTANCE),
            ))
            all_terms.append((trace_rmse_all_term(pred, gt, rmse), len(points)))

        per_example = _all_gather_concat(per_example)
        all_terms = _all_gather_concat(all_terms)
        valid = [p for p in per_example if p is not None]
        out = {}
        if valid:
            out["rmse"] = float(np.mean([rmse for rmse, _, _ in valid]))
            out["mae"] = float(np.mean([mae for _, mae, _ in valid]))
            out["dfd"] = float(np.mean([dfd for _, _, dfd in valid]))
        if per_example:
            out["invalid_rate"] = float(1 - len(valid) / len(per_example))
            # Fixed-denominator RMSE: nothing is dropped
            out["rmse_all"] = float(np.mean([t for t, _ in all_terms]))
            out["one_point_rate"] = float(np.mean([n == 1 for _, n in all_terms]))
            out["no_point_rate"] = float(np.mean([n == 0 for _, n in all_terms]))
        return out


class TraceSpatialEval(PredictionsEvaluator):
    """2D eval for TraceSpatial-Bench (see `TraceSpatialBenchConfig` in
    er_benchmarks.py); ground truth comes normalized to [0, 1] in metadata.

    Following the official protocol, examples without a parsed trace count as
    failures in the start/end success rates (denominator = all examples) but
    are dropped from the path metrics (tracked as invalid_rate); the start
    check uses the first predicted point, the end check the last (up to) 3.
    """
    N_INTERP = 100  # official protocol resamples traces to 100 points

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            image_w, image_h = metadata["image_size"]
            points = _extract_points_with_fallback(predictions, ix, image_w, image_h)
            gt = np.asarray(metadata["trajectory_norm"], dtype=np.float64)
            scores = dict(start_in_mask=0.0, end_in_bbox=0.0)
            path = None
            if len(points) > 0:
                scores["start_in_mask"] = float(PointBenchEval.is_point_in_mask(
                    points[0][0], points[0][1], metadata["mask"], image_w, image_h))
                pred = np.asarray(points, dtype=np.float64) / [image_w, image_h]
                x1, y1, x2, y2 = metadata["end_bbox_norm"]
                scores["end_in_bbox"] = float(any(
                    x1 <= x <= x2 and y1 <= y <= y2 for x, y in pred[-3:]))
                if len(pred) > 1 and len(gt) > 1:
                    pred = interpolate_trajectory_arclength(pred, self.N_INTERP)
                    gt_interp = interpolate_trajectory_arclength(gt, self.N_INTERP)
                    diffs = pred - gt_interp
                    path = dict(
                        rmse=float(np.sqrt(np.mean(np.sum(diffs ** 2, -1)))),
                        mae=float(np.mean(np.sum(np.abs(diffs), -1) / 2)),
                        hausdorff=hausdorff_distance(pred, gt_interp),
                        frechet=discrete_frechet_distance(pred, gt_interp),
                    )
            per_example.append((metadata.get("category"), scores, path))

        per_example = _all_gather_concat(per_example)
        scores = defaultdict(list)
        by_category = defaultdict(lambda: defaultdict(list))
        for category, example_scores, path in per_example:
            example_scores = dict(example_scores)
            example_scores["invalid"] = float(path is None)
            for k, v in example_scores.items():
                scores[k].append(v)
                if category:
                    by_category[category][k].append(v)
            if path is not None:
                for k, v in path.items():
                    scores[k].append(v)

        out = {("invalid_rate" if k == "invalid" else k): float(np.mean(v))
               for k, v in scores.items()}
        for category, cat_scores in by_category.items():
            for k, v in cat_scores.items():
                if k != "invalid":
                    out[f"{category}/{k}"] = float(np.mean(v))
        return out


# 3D trace tuples "(x, y, d)" with x, y normalized to [0, 1] and d the
# absolute depth in meters (any non-negative float) -- the format asked for by
# TraceSpatialBench3DConfig and supervised by the robocasa_3d_trace SFT subset
_NORM_TRIPLE_RE = re.compile(
    r"\(\s*(0?\.\d+|[01](?:\.0+)?)\s*,\s*(0?\.\d+|[01](?:\.0+)?)\s*,"
    r"\s*([0-9]+(?:\.[0-9]+)?)\s*\)")


def _interpolate_arclength_nd(trajectory: np.ndarray, new_length: int) -> np.ndarray:
    """Resample an (N, D) trajectory to new_length arc-length-uniform points
    (the official `interpolate_trajectory_by_distance`)"""
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(trajectory, axis=0), axis=-1))])
    if t[-1] == 0:  # degenerate trajectory with all points equal
        return np.repeat(trajectory[:1], new_length, 0)
    new_t = np.linspace(0, t[-1], new_length)
    return np.stack([np.interp(new_t, t, trajectory[:, d])
                     for d in range(trajectory.shape[1])], -1)


def _backproject_to_3d(points, width, height, intrinsics):
    """(x, y, d) with x/y in [0, 1] and d in meters -> (N, 3) camera-frame"""
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    x = points[:, 0] * width
    y = points[:, 1] * height
    d = points[:, 2]
    return np.stack([(x - cx) * d / fx, (y - cy) * d / fy, d], -1)


def _object_point_cloud(mask, depth_mm, intrinsics):
    """Target-object point cloud from mask + metric depth, cleaned with the
    official pipeline: statistical outlier removal -> voxel downsampling ->
    DBSCAN keep-largest-cluster (RoboTracer `create_object_pcd_from_mask`)"""
    import open3d as o3d
    valid = mask & (depth_mm > 0) & (depth_mm < 15 * 1000)
    v, u = np.nonzero(valid)
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    x = (u - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points = np.stack([x, y, z], -1)
    if len(points) == 0:
        return points
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    # the official code computes the downsampling scale before filtering
    scale = np.linalg.norm(points.std(axis=0)) * 3.0 + 1e-6
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=1.2)
    pcd = pcd.voxel_down_sample(voxel_size=max(0.01, scale / 40))
    labels = np.asarray(pcd.cluster_dbscan(eps=0.02, min_points=10))
    kept = np.asarray(pcd.points)
    cluster_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
    if len(cluster_labels):
        largest = kept[labels == cluster_labels[np.argmax(counts)]]
        # official fallback: keep everything if the largest cluster is tiny
        if len(largest) >= 5:
            kept = largest
    return kept


def _point_to_box_distance(point, center, extent, rotation):
    """Distance from a point to an oriented 3D box (0 inside)"""
    local = np.linalg.inv(rotation) @ (point - center)
    half = 0.5 * extent
    if np.all(np.abs(local) <= half):
        return 0.0
    closest = rotation @ np.clip(local, -half, half) + center
    return float(np.linalg.norm(point - closest))


def _occupancy_grid(depth_mm, object_mask, intrinsics, voxel_size=0.02,
                    depth_scale=1000.0, depth_trunc=5.0):
    """Voxel occupancy of the scene minus the target object, via single-view
    TSDF fusion (RoboTracer `create_occupancy_grid_from_tsdf`)"""
    import open3d as o3d
    depth = depth_mm.copy()
    depth[object_mask] = 0
    h, w = depth.shape
    o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
        w, h, intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2])
    dummy_color = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        dummy_color, o3d.geometry.Image(depth), depth_scale=depth_scale,
        depth_trunc=depth_trunc, convert_rgb_to_intensity=False)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size, sdf_trunc=4 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
    volume.integrate(rgbd, o3d_intrinsics, np.eye(4))
    obstacle_pcd = volume.extract_point_cloud()
    if not obstacle_pcd.has_points():
        raise ValueError("TSDF extracted no points")
    grid = o3d.geometry.VoxelGrid.create_from_point_cloud(obstacle_pcd, voxel_size)
    voxels = grid.get_voxels()
    if not voxels:
        raise ValueError("VoxelGrid is empty")
    occupied = set(tuple(v.grid_index) for v in voxels)
    return occupied, np.asarray(grid.origin), voxel_size


def _trace_collides(occupied, origin, voxel_size, object_points, pred_3d,
                    ratio_thresh):
    """True if, at any waypoint, more than ratio_thresh of the object's points
    (translated along the un-interpolated predicted trace) land in occupied
    scene voxels (RoboTracer `calculate_trajectory_collisions`)"""
    start = pred_3d[0]
    for pos in pred_3d:
        translated = object_points + (pos - start)
        # official truncation (not floor): points marginally outside the grid
        # on the negative side land in index 0, matching their counting
        indices = ((translated - origin) / voxel_size).astype(int)
        hits = sum(tuple(ix) in occupied for ix in indices)
        if hits / max(len(object_points), 1) > ratio_thresh:
            return True
    return False


class TraceSpatial3DEval(PredictionsEvaluator):
    """Official 3D eval for TraceSpatial-Bench (see `TraceSpatialBench3DConfig`),
    mirroring RoboTracer's `compute_accuracy_3d` (summarize_acc.py):

    - predictions are parsed as [(x, y, d), ...] tuples and back-projected
      into the GT-depth camera frame
    - ``start_success``: min(distance to the cleaned target point cloud,
      distance to the GT start) < 0.20 m
    - ``end_success``: min point-to-OBB distance over the last <=3 points
      < 0.20 m
    - ``no_collision``: the object point cloud, translated along the raw
      predicted trace, never has >20% of its points inside occupied scene
      voxels (2 cm TSDF grid with the object itself removed)
    - ``success`` (headline): start AND end AND no collision, denominator =
      all examples
    - 3D path RMSE/MAE/Hausdorff/Frechet in meters on traces resampled to
      100 arc-length-uniform points

    Following the official code, examples without a parsable (x, y, d) trace
    count as failures in ``success`` but are excluded from the other means
    (tracked as ``invalid_rate``); per-metric failures (e.g. an empty object
    point cloud) drop only the affected metric, and a failed collision check
    counts as no collision. Requires open3d (imported lazily)."""

    N_INTERP = 100
    START_THRESH_M = 0.20
    END_THRESH_M = 0.20
    COLLISION_RATIO_THRESH = 0.20

    n_to_log: Optional[int] = None

    def _score_example(self, metadata, text):
        triples = _NORM_TRIPLE_RE.findall(text)
        if not triples:
            return None
        pred = np.asarray(triples, dtype=np.float64)
        depth_mm = np.asarray(metadata["gt_depth_mm"])
        mask = np.asarray(metadata["mask"]).astype(bool)
        intrinsics = np.asarray(metadata["gt_depth_intrinsics"], dtype=np.float64)
        height, width = depth_mm.shape
        pred_3d = _backproject_to_3d(pred, width, height, intrinsics)
        gt_3d = np.asarray(metadata["trajectory_3d"], dtype=np.float64)

        scores = {}
        object_points = None
        try:
            object_points = _object_point_cloud(mask, depth_mm, intrinsics)
            if len(object_points) == 0:
                raise ValueError("empty object point cloud")
            d_obj = float(np.min(np.linalg.norm(object_points - pred_3d[0], axis=1)))
            d_gt = float(np.linalg.norm(pred_3d[0] - gt_3d[0]))
            scores["start_dist_m"] = min(d_obj, d_gt)
        except Exception as e:
            log.warning(f"TraceSpatial3D start distance failed: {e}")

        try:
            end_candidates = pred_3d[-3:] if len(pred_3d) >= 3 else pred_3d[-1:]
            scores["end_dist_m"] = float(min(
                _point_to_box_distance(
                    p, metadata["bbox_center"], metadata["bbox_extent"],
                    np.asarray(metadata["bbox_rotation"]).reshape(3, 3))
                for p in end_candidates))
        except Exception as e:
            log.warning(f"TraceSpatial3D end distance failed: {e}")

        collides = False
        try:
            if object_points is None or len(object_points) == 0:
                raise ValueError("no object point cloud for collision check")
            occupied, origin, voxel_size = _occupancy_grid(depth_mm, mask, intrinsics)
            collides = _trace_collides(
                occupied, origin, voxel_size, object_points, pred_3d,
                self.COLLISION_RATIO_THRESH)
        except Exception as e:
            # official behavior: a failed collision check counts as no collision
            log.warning(f"TraceSpatial3D collision check failed: {e}")

        start_ok = scores.get("start_dist_m", np.inf) < self.START_THRESH_M
        end_ok = scores.get("end_dist_m", np.inf) < self.END_THRESH_M
        scores["start_success"] = float(start_ok)
        scores["end_success"] = float(end_ok)
        scores["no_collision"] = float(not collides)
        scores["success"] = float(start_ok and end_ok and not collides)

        if len(pred_3d) > 1 and len(gt_3d) > 1:
            pred_interp = _interpolate_arclength_nd(pred_3d, self.N_INTERP)
            gt_interp = _interpolate_arclength_nd(gt_3d, self.N_INTERP)
            frechet = discrete_frechet_distance(pred_interp, gt_interp)
            # official outlier filter (a no-op at metric scale, kept for parity)
            if frechet <= 100:
                diffs = pred_interp - gt_interp
                scores["rmse_m"] = float(np.sqrt(np.mean(np.sum(diffs ** 2, -1))))
                scores["mae_m"] = float(np.mean(np.abs(diffs)))
                scores["hausdorff_m"] = hausdorff_distance(pred_interp, gt_interp)
                scores["frechet_m"] = frechet
        return scores

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            scores = self._score_example(
                metadata, predictions["predictions_text"][ix])
            per_example.append((metadata.get("category"), scores))

        per_example = _all_gather_concat(per_example)
        scores = defaultdict(list)
        by_category = defaultdict(lambda: defaultdict(list))
        for category, example_scores in per_example:
            # unparsable predictions fail `success` (denominator = all
            # examples, as official) but are dropped from the other means
            scores["success"].append(
                0.0 if example_scores is None else example_scores["success"])
            scores["invalid"].append(float(example_scores is None))
            if example_scores is None:
                continue
            for k, v in example_scores.items():
                if k != "success":
                    scores[k].append(v)
                if category:
                    by_category[category][k].append(v)

        out = {("invalid_rate" if k == "invalid" else k): float(np.mean(v))
               for k, v in scores.items()}
        for category, cat_scores in by_category.items():
            for k, v in cat_scores.items():
                out[f"{category}/{k}"] = float(np.mean(v))
        return out


# An explicit yes/no in the answer text; MC letter answers ("B.") fall back
# to the standard option matcher
_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def _predicts_yes(text, option_names=None, yes_idx=0) -> bool:
    match = _YES_NO_RE.search(text)
    if match:
        return match.group(1).lower() == "yes"
    # option_names is the (A, B)-style names of the options when the question
    # was asked as multiple choice, Yes at `yes_idx`; select_mc_option always
    # resolves to some option (edit-distance fallback)
    return select_mc_option(text.strip(), list(option_names or ("yes", "no"))) == yes_idx


class ErYesNoEval(PredictionsEvaluator):
    """Accuracy for plain yes/no ER benchmarks (RoboSpatial-Home
    configuration / compatibility), with per-`category` breakdowns; the
    ground-truth "Yes"/"No" comes from the metadata `answer`.

    When the question was asked as a two-option MC (the `_mc` variants), the
    metadata `yes_idx` says which option is Yes and `first_option_rate` -- how
    often the first-listed option was picked -- is reported next to
    `yes_rate`, so a letter bias can be told apart from a yes/no bias."""

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            yes_idx = metadata.get("yes_idx")
            pred_yes = _predicts_yes(
                predictions["predictions_text"][ix], metadata.get("option_names"),
                yes_idx or 0)
            gt_yes = str(metadata["answer"]).strip().lower() == "yes"
            picked_first = None if yes_idx is None else pred_yes == (yes_idx == 0)
            per_example.append((metadata.get("category"), gt_yes, pred_yes, picked_first))

        per_example = _all_gather_concat(per_example)
        by_category = defaultdict(list)
        for example in per_example:
            if example[0]:
                by_category[example[0]].append(example)

        def _metrics(examples):
            out = dict(
                accuracy=float(np.mean([gt == pred for _, gt, pred, _ in examples])),
                yes_rate=float(np.mean([pred for _, _, pred, _ in examples])),
            )
            if all(first is not None for *_, first in examples):
                out["first_option_rate"] = float(np.mean([first for *_, first in examples]))
            return out

        out = _metrics(per_example)
        for category, examples in by_category.items():
            for k, v in _metrics(examples).items():
                out[f"{category}/{k}"] = v
        return out


_MC_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def extract_answer_letter(text, max_letter="H"):
    """Multiple-choice answer letter from free-form model output, or None.

    From VLMEvalKit_embodied_benchmark ``evaluation_utils.py``, so CV-Bench /
    MindCube letters are extracted exactly as in the reference protocol. Handles
    "(A)", "A.", "A)", "Answer: A", a bare "A", ...; the patterns are tried in
    order and the first hit wins, so "(B) is wrong, the answer is A" -> B.
    Returns the bare upper-case letter (the reference wraps it in parens).
    Identical to molmo2's ``er_pointing_eval.extract_answer_letter``.
    """
    if not text:
        return None
    text = text.strip().upper()
    valid_letters = _MC_LETTERS[: ord(max_letter) - ord("A") + 1]
    letter_pattern = f"[{valid_letters}]"
    patterns = [
        rf"\(({letter_pattern})\)",
        rf"ANSWER:?\s*IS?\s*\(?({letter_pattern})\)?",
        rf"^({letter_pattern})\.",
        rf"^({letter_pattern})\)",
        rf"^({letter_pattern}):",
        rf"^({letter_pattern})\s",
        rf"\s({letter_pattern})$",
        rf"\b({letter_pattern})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    if len(text) == 1 and text in valid_letters:
        return text
    return None


class ErMcLetterEval(PredictionsEvaluator):
    """Letter accuracy for multiple-choice ER benchmarks scored under the
    reference ER eval protocol (CV-Bench, MindCube), with the same metrics as
    molmo2's ``ErMcLetterEval``:
    ``extract_answer_letter`` on the raw prediction, compared with the
    ground-truth `answer_idx`; an unparseable answer counts as wrong and is
    reported in `parse_failure`. `max_letter` (the largest letter the extractor
    accepts: the reference uses "H" for CV-Bench, "D" for MindCube) comes from
    the metadata so the dataset owns its protocol. Breakdowns are reported per
    `category` and per `question_type` when the metadata carries them (the
    reference breaks CV-Bench down by `task`, MindCube by `type`)."""

    BREAKDOWN_KEYS = ("category", "question_type")

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            letter = extract_answer_letter(
                predictions["predictions_text"][ix], metadata.get("max_letter", "H"))
            pred_idx = ord(letter) - ord("A") if letter else -1
            groups = tuple(metadata.get(k) for k in self.BREAKDOWN_KEYS)
            per_example.append((groups, int(metadata["answer_idx"]), pred_idx))

        per_example = _all_gather_concat(per_example)
        by_group = defaultdict(list)
        for example in per_example:
            for group in example[0]:
                if group:
                    by_group[str(group)].append(example)

        def _metrics(examples):
            return dict(
                accuracy=float(np.mean([gt == pred for _, gt, pred in examples])),
                parse_failure=float(np.mean([pred < 0 for _, _, pred in examples])),
            )

        out = _metrics(per_example)
        for group, examples in sorted(by_group.items()):
            for k, v in _metrics(examples).items():
                out[f"{group}/{k}"] = v
        return out


class ErPioS3Eval(PredictionsEvaluator):
    """PIO-S3 in-loop evaluator (see ``PioS3Config`` in er_benchmarks.py),
    with the same keys and arithmetic as molmo2's ``ErPioS3Eval``.

    PIO-S3 has no geometric ground truth: its metric is an offline LLM judge over the
    rendered trajectory (the ER1.5 EmbodiedEvalKit protocol), not included here. This
    evaluator only reports generation-side parse stats, with ``judged = 0`` marking the
    metrics as pre-judge; predictions are saved with the standard path."""

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        n_points = []
        for ix, metadata in enumerate(metadatas):
            points, _, _ = _extract_points_and_size(predictions, ix, metadata)
            n_points.append(float(len(points)))
        n_points = np.asarray(_all_gather_concat(n_points), dtype=np.float64)
        return {
            "n_examples": float(len(n_points)),
            "parse_rate": float(np.mean(n_points >= 2)),
            "no_pred": float(np.mean(n_points == 0)),
            "n_points_mean": float(np.mean(n_points)),
            "judged": 0.0,
        }


# ── PointMotionBench 3D trajectory forecasting ──────────────────────────

# The MolmoMotion trajectory_3d_evaluator protocol: predictions are
# `<tracks coords="ts id dx dy dz ...;...">` blocks of anchor-relative deltas
# quantized x1000; metrics are in camera-frame meters.
PMB_PWT_THRESHOLDS = (0.01, 0.02, 0.05, 0.10, 0.20)


def parse_tracks_text(text):
    """Parse `<tracks coords="t obj dx dy dz;...">` block(s) into
    {timestamp: [(obj, x, y, z)]}; later blocks override earlier ones on
    duplicate timestamps. Returns None if nothing parses."""
    frames = {}
    for m in re.finditer(r'<tracks\s+coords="([^"]*)"', text):
        coords_str = m.group(1)
        if not coords_str.strip():
            continue
        for frame_str in coords_str.split(";"):
            tokens = frame_str.split()
            if len(tokens) < 2:
                continue
            try:
                timestamp = float(tokens[0])
            except ValueError:
                continue
            points = []
            i = 1
            while i + 3 < len(tokens):
                try:
                    points.append((int(tokens[i]), int(tokens[i + 1]),
                                   int(tokens[i + 2]), int(tokens[i + 3])))
                    i += 4
                except (ValueError, IndexError):
                    i += 1
            frames[timestamp] = points
    return frames if frames else None


def tracks_to_delta(parsed, num_points, num_frames, start_timestamp):
    """Parsed dict -> (P, F, 3) de-quantized deltas + (P, F) prediction mask."""
    delta = np.zeros((num_points, num_frames, 3), dtype=np.float32)
    vis = np.zeros((num_points, num_frames), dtype=bool)
    for fi in range(num_frames):
        ts = start_timestamp + fi
        if ts not in parsed:
            continue
        for obj_id, x, y, z in parsed[ts]:
            pi = obj_id - 1
            if 0 <= pi < num_points:
                delta[pi, fi] = (x / 1000.0, y / 1000.0, z / 1000.0)
                vis[pi, fi] = True
    return delta, vis


def _pmb_traj_metrics(pred_raw, gt_raw, gt_vis):
    """ADE / FDE / PWT over GT-visibility-masked positions; None if none."""
    if gt_vis.sum() == 0:
        return None
    l2 = np.sqrt(((pred_raw - gt_raw).astype(np.float64) ** 2).sum(axis=2))  # (P, F)
    ade = float(l2[gt_vis].mean())
    fde_vals = []
    for p in range(gt_vis.shape[0]):
        idxs = np.where(gt_vis[p])[0]
        if len(idxs) > 0:
            fde_vals.append(l2[p, idxs[-1]])
    fde = float(np.mean(fde_vals)) if fde_vals else float("nan")
    masked = l2[gt_vis]
    pwt = float(np.mean([(masked <= t).mean() for t in PMB_PWT_THRESHOLDS]))
    return ade, fde, pwt


class PointMotionBenchEval(PredictionsEvaluator):
    """ADE/FDE/PWT (camera-frame meters) + parse_rate for PointMotionBench
    `<tracks>` trajectory predictions (see `PointMotionBenchConfig` in
    er_benchmarks.py), with the same keys and arithmetic as molmo2's
    `PointMotionBenchEval`. Semantics match the source evaluator
    exactly: ADE/FDE/PWT average over *parsed* examples only, so they must be
    read alongside parse_rate; an example whose GT has no visible future
    position counts as unparsed. Per-`category` breakdowns (the WorldTrack
    sub-splits) follow the other ER evaluators. The array-valued metadata it
    reads (gt_anchor, gt_future_raw, gt_future_vis) reaches it in-loop; the
    saved predictions carry only the scalar keys."""

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        per_example = []
        for ix, metadata in enumerate(metadatas):
            gt_anchor = np.asarray(metadata["gt_anchor"], dtype=np.float32)
            gt_future = np.asarray(metadata["gt_future_raw"], dtype=np.float32)
            gt_vis = np.asarray(metadata["gt_future_vis"], dtype=bool)
            parsed = parse_tracks_text(predictions["predictions_text"][ix])
            scores = None
            if parsed is not None:
                pred_delta, _ = tracks_to_delta(
                    parsed, gt_future.shape[0], gt_future.shape[1],
                    start_timestamp=float(metadata["n_history"]))
                scores = _pmb_traj_metrics(pred_delta + gt_anchor, gt_future, gt_vis)
            per_example.append((metadata.get("category"), scores))

        per_example = _all_gather_concat(per_example)
        by_category = defaultdict(list)
        for example in per_example:
            if example[0]:
                by_category[example[0]].append(example)

        def _metrics(examples):
            scored = [s for _, s in examples if s is not None]
            out = dict(parse_rate=float(np.mean([s is not None for _, s in examples])),
                       n_examples=float(len(examples)))
            if scored:
                out["ADE"] = float(np.mean([s[0] for s in scored]))
                fde = [s[1] for s in scored if not np.isnan(s[1])]
                if fde:
                    out["FDE"] = float(np.mean(fde))
                out["PWT"] = float(np.mean([s[2] for s in scored]))
            return out

        out = _metrics(per_example)
        if len(by_category) > 1:
            for category, examples in by_category.items():
                for k, v in _metrics(examples).items():
                    out[f"{category}/{k}"] = v
        return out
