import math
import re

import numpy as np


# Version 2 interprets explicit units before computing the existing MRA.
VSI_SCORER_VERSION = 2
VSI_NUMERIC_UNITS = {
    "object_counting": "count",
    "object_abs_distance": "meters",
    "object_size_estimation": "centimeters",
    "room_size_estimation": "square_meters",
}
_UNITS = {
    "meters": ("length", 1.0, ("m", "meter", "meters", "metre", "metres")),
    "centimeters": ("length", .01, ("cm", "centimeter", "centimeters", "centimetre", "centimetres")),
    "square_meters": ("area", 1.0, ("m²", "m^2", "m2", "sq m", "sq. m", "sqm",
                                     "square meter", "square meters", "square metre", "square metres")),
    "square_centimeters": ("area", .0001, ("cm²", "cm^2", "cm2", "sq cm", "sq. cm",
                                           "square centimeter", "square centimeters",
                                           "square centimetre", "square centimetres")),
    "count": ("count", 1.0, ()),
}
_UNIT_ALIASES = {alias: (dimension, scale)
                 for dimension, scale, aliases in _UNITS.values() for alias in aliases}
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"


def normalize_vsi_number(pred: str, question_type: str | None = None) -> float | None:
    """A single quantity in the task's units; bare numbers already use those units.

    Without task context only bare numbers are accepted. Never infer units from GT.
    An optional leading `Answer:` and terminal period are formatting, not reasoning.
    """
    expected = _UNITS[VSI_NUMERIC_UNITS[question_type]] if question_type is not None else None
    match = re.fullmatch(rf"(?:answer:\s*)?({_NUMBER})\s*(.*?)\.?", pred.strip(), re.IGNORECASE)
    if match is None:
        return None
    value = float(match[1])
    unit = " ".join(match[2].lower().split())
    if unit:
        actual = _UNIT_ALIASES.get(unit)
        if expected is None or actual is None or actual[0] != expected[0]:
            return None
        value *= actual[1] / expected[1]
    return value if math.isfinite(value) and value >= 0 else None


def abs_dist_norm(pred: float, target: float) -> float:
    return abs(pred - target) / target


def to_float(pred: str) -> float | None:
    try:
        pred = float(pred)
    except BaseException as e:
        pred = None
    return pred


def mean_relative_accuracy(
    pred: float,
    target: float,
    start: float,
    end: float,
    interval: float,
) -> float:
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


def vsi_bench_na_score(
    pred: str,
    target: str,
    start: float = 0.5,
    end: float = 0.95,
    interval: float = 0.05,
    *,
    question_type: str | None = None,
) -> float:
    pred_value = normalize_vsi_number(pred, question_type)
    target_value = to_float(target)
    if pred_value is None or target_value is None or not math.isfinite(target_value) or target_value <= 0:
        return 0.
    return float(mean_relative_accuracy(pred_value, target_value, start, end, interval))
