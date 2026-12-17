"""Decoding of token-indexing video predictions into point vs track groundings.

A tracking answer carries an object id per point, and the tracking evaluators read those ids out
of `post_process`'s `points` array, so the grounding must keep them and must not touch that array.
"""

import re
from collections import defaultdict

import numpy as np

from olmo.models.molmo_point.molmo_point import (
    TRACK_PREDICTION, build_video_grounding)

# Two objects in each of two frames, as `token_ids_to_coordinates` returns them: [id, t, x, y]
TRACK_POINTS = np.array([
    [1, 0.0, 10.0, 20.0],
    [2, 0.0, 30.0, 40.0],
    [1, 1.0, 11.0, 21.0],
    [2, 1.0, 31.0, 41.0],
])
TRACK_TEXT = '<tracks coords="...">two people</point>'
POINT_TEXT = '<points coords="...">two people</point>'

PLACEHOLDER_RE = re.compile(r"<(?:points|tracks)[^/>].*\">.*</point>")


def _evaluator_grouping(coords):
    """The grouping in molmo_prediction_evaluators.py's token-indexing branch"""
    grouped = defaultdict(dict)
    for p in coords:
        point_id, time, x, y = int(p[0]), int(p[1]), p[2], p[3]
        grouped[time][str(point_id)] = {"point": [x, y], "occluded": False}
    return grouped


def test_track_prediction_keeps_object_ids():
    eval_points, grounding = build_video_grounding(TRACK_TEXT, TRACK_POINTS)
    # The tracking evaluators read the ids out of this array
    np.testing.assert_array_equal(eval_points, TRACK_POINTS)
    assert grounding.type == "video_tracks"
    coords = np.asarray(grounding.coordinates)
    # [mm_index, object_id, t, x, y]
    assert coords.shape == (4, 5)
    np.testing.assert_array_equal(coords[:, 0], 0)
    np.testing.assert_array_equal(coords[:, 1], [1, 2, 1, 2])
    np.testing.assert_array_equal(coords[:, 2:], TRACK_POINTS[:, 1:])


def test_point_prediction_uses_id_slot_for_mm_index():
    eval_points, grounding = build_video_grounding(POINT_TEXT, TRACK_POINTS)
    # Point numbers carry no meaning, so this stays zeroed as it always was
    np.testing.assert_array_equal(eval_points[:, 0], 0)
    np.testing.assert_array_equal(eval_points[:, 1:], TRACK_POINTS[:, 1:])
    assert grounding.type == "video_points"
    coords = np.asarray(grounding.coordinates)
    assert coords.shape == (4, 4)
    np.testing.assert_array_equal(coords[:, 0], 0)
    np.testing.assert_array_equal(coords[:, 1:], TRACK_POINTS[:, 1:])


def test_source_points_are_not_mutated():
    original = TRACK_POINTS.copy()
    for txt in [TRACK_TEXT, POINT_TEXT]:
        build_video_grounding(txt, TRACK_POINTS)
        np.testing.assert_array_equal(TRACK_POINTS, original)


def test_evaluator_keeps_every_point_of_a_multi_object_frame():
    eval_points, _ = build_video_grounding(TRACK_TEXT, TRACK_POINTS)
    grouped = _evaluator_grouping(eval_points)
    assert [len(v) for v in grouped.values()] == [2, 2]
    # Zeroed ids collide within a frame and silently drop all but the last point
    zeroed = TRACK_POINTS.copy()
    zeroed[:, 0] = 0
    assert [len(v) for v in _evaluator_grouping(zeroed).values()] == [1, 1]


def test_track_regexes_match_the_formatter_output():
    assert TRACK_PREDICTION.search(TRACK_TEXT)
    assert not TRACK_PREDICTION.search(POINT_TEXT)
    assert PLACEHOLDER_RE.search(TRACK_TEXT)
    assert PLACEHOLDER_RE.search(POINT_TEXT)
