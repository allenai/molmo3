"""ER evaluators on flattened Molmo3 grounding whose rows carry more than (image_ix, x, y)."""

import numpy as np

from olmo.eval.er_pointing_eval import (
    ErPointingEval,
    ErTraceEval,
    _extract_image_points,
    pointing_scores,
)

W, H = 100, 50


def _flat(rows, text="<|PLACEHOLDER|>"):
    return {"predictions_text": [text], "points": [np.array(rows) if rows else []]}


def test_extract_image_points_keeps_trailing_xy_of_wide_rows():
    # VideoTracks flatten to (object_ix, timestamp, x, y) rows in PredictionsEvaluators
    preds = _flat([[0, 0.0, 10.0, 20.0], [1, 0.0, 30.0, 40.0]])
    np.testing.assert_allclose(
        _extract_image_points(preds, 0, W, H), [[10.0, 20.0], [30.0, 40.0]]
    )


def test_extract_image_points_still_drops_image_index():
    preds = _flat([[0, 10.0, 20.0], [0, 30.0, 40.0]])
    np.testing.assert_allclose(
        _extract_image_points(preds, 0, W, H), [[10.0, 20.0], [30.0, 40.0]]
    )


def test_trace_eval_scores_track_style_points():
    preds = _flat([[0, 0.0, 0.0, 0.0], [1, 0.0, 100.0, 50.0]])
    meta = [dict(image_size=(W, H), trajectory=[[0.0, 0.0], [999.0, 999.0]])]
    out = ErTraceEval()(meta, preds, None)
    assert out["invalid_rate"] == 0.0
    assert out["rmse"] == 0.0


def test_trace_eval_rmse_all_keeps_every_example():
    # GT on the 0-999 grid; a 999x999 image makes pixel coordinates the grid's own
    gt = [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]]
    meta = [dict(image_size=(999, 999), trajectory=gt)] * 3
    preds = {
        "predictions_text": ["<|PLACEHOLDER|>"] * 3,
        "points": [
            np.array([[0, 0.0, 0.0], [0, 100.0, 0.0], [0, 200.0, 0.0]]),  # the GT trace
            np.array([[0, 100.0, 0.0]]),                                  # one point
            [],                                                           # nothing
        ],
    }
    out = ErTraceEval()(meta, preds, None)
    # the kit average sees only the first example
    assert out["rmse"] == 0.0
    np.testing.assert_allclose(out["invalid_rate"], 2 / 3)
    np.testing.assert_allclose(out["one_point_rate"], 1 / 3)
    np.testing.assert_allclose(out["no_point_rate"], 1 / 3)
    # one point = a trace that stays on it; no point = 1000
    one_point = np.sqrt((100.0 ** 2 + 0.0 + 100.0 ** 2) / 3)
    np.testing.assert_allclose(out["rmse_all"], (0.0 + one_point + 1000.0) / 3)


def test_trace_eval_clamps_each_example_at_1000():
    # A valid trace in the opposite corner: unclamped RMSE = 999 * sqrt(2) ~ 1413
    preds = _flat([[0, W, H], [0, W, H]])
    meta = [dict(image_size=(W, H), trajectory=[[0.0, 0.0], [0.0, 0.0]])]
    out = ErTraceEval()(meta, preds, None)
    assert out["invalid_rate"] == 0.0
    assert out["rmse"] == 1000.0
    assert out["dfd"] == 1000.0
    assert out["mae"] == 999.0  # (|dx| + |dy|) / 2, under the cap
    assert out["rmse_all"] == out["rmse"]


def test_pointing_eval_scores_track_style_points():
    preds = _flat([[0, 0.0, 10.0, 10.0], [1, 0.0, 90.0, 40.0]])
    meta = [dict(image_size=(W, H), bbox=[0, 0, 50, 50])]
    out = ErPointingEval()(meta, preds, None)
    assert out["point_rate"] == 0.5
    assert out["success"] == 0.0
    assert out["any_in_mask"] == 1.0
    assert out["first_in_mask"] == 1.0
    # No counting category: the official criterion is the first point
    assert out["pointarena"] == 1.0


def test_pointing_scores_official_pointarena_criterion():
    # Single-target category: the first emitted point decides, later misses are ignored
    assert pointing_scores([True, False], dict(category="spatial"))["pointarena"] == 1.0
    assert pointing_scores([False, True], dict(category="spatial"))["pointarena"] == 0.0
    # Counting: exactly `count` points, all in the mask
    assert pointing_scores([True, True], dict(category="counting", count=2))["pointarena"] == 1.0
    assert pointing_scores([True, True], dict(category="counting", count=3))["pointarena"] == 0.0
    assert pointing_scores([True, False], dict(category="counting", count=2))["pointarena"] == 0.0
    # Counting without an annotation falls back to all-in-mask
    assert pointing_scores([True, True, True], dict(category="counting"))["pointarena"] == 1.0
    # Nothing parsed: every metric 0, no_pred 1
    empty = pointing_scores([], dict(category="counting", count=2))
    assert empty["pointarena"] == 0.0 and empty["no_pred"] == 1.0
    # The every-point metrics are untouched by the category
    scores = pointing_scores([True, False], dict(category="spatial"))
    assert scores["success"] == 0.0
    assert scores["point_rate"] == 0.5
    assert scores["any_in_mask"] == 1.0


def test_pointing_eval_reports_pointarena_per_category():
    # Row 0 (spatial): first point in, second out -> pointarena 1, partial credit 0.5.
    # Row 1 (counting, count=2): both points in -> pointarena 1.
    # Row 2 (counting, count=1): both points in but one too many -> pointarena 0, success 1.
    rows = [[0, 10.0, 10.0], [0, 90.0, 40.0]]
    rows_in = [[0, 10.0, 10.0], [0, 20.0, 20.0]]
    preds = {"predictions_text": ["<|PLACEHOLDER|>"] * 3,
             "points": [np.array(rows), np.array(rows_in), np.array(rows_in)]}
    meta = [dict(image_size=(W, H), bbox=[0, 0, 50, 50], category="spatial"),
            dict(image_size=(W, H), bbox=[0, 0, 50, 50], category="counting", count=2),
            dict(image_size=(W, H), bbox=[0, 0, 50, 50], category="counting", count=1)]
    out = ErPointingEval()(meta, preds, None)
    assert out["spatial/pointarena"] == 1.0
    assert out["spatial/point_rate"] == 0.5
    assert out["counting/pointarena"] == 0.5
    assert out["counting/success"] == 1.0
    assert out["pointarena"] == 2 / 3
    assert out["no_pred"] == 0.0
