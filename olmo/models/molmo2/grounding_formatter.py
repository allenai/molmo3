import dataclasses
import logging
import math
import re
from collections import defaultdict
from typing import Optional, List, Tuple, Any
import numpy as np
from pyarrow.compute import field

from olmo.config import BaseConfig

from olmo.message import Points, VideoPoints, VideoTracks, \
    normalize_coordinates, InterleavedText, PLACEHOLDER, BoundingBoxes3D, Box3D, Points3D
from olmo.preprocessing.preprocessor_utils import MaskedText
from olmo.util import parse_timestamp


# ----------------------------------------------------------------------------
# 3D box encoding — R18 detect-all variant "a" (<boxes2d3d>), log-z + delta-bbox.
# Ported VERBATIM from vlm_3d_eval_kit/format_encoders.py (the single source of
# truth for the eval kit). Per-box = 17 tokens:
#   idx x1 y1 x2 y2 Δu Δv logZ W H L r1..r6
# * x1..y2 : 2D bbox, %03d integers in [0,1000], image-normalized.
# * Δu Δv  : integer (normalized *1000) offset of the projected 3D center from
#            the RE-QUANTIZED emitted-bbox center; needs K.
# * logZ   : ln(z_meters), 3 decimals.
# * W H L  : canonicalized dims (Omni3D order), 2 decimals.
# * r1..r6 : rotation_6d (first two columns of canonicalized R), 2 decimals.
# Keep in sync with format_encoders.py if that format ever changes.
# ----------------------------------------------------------------------------

class Boxes2d3dCodec:
    """Encodes boxes into text
    """

    TAG = "boxes2d3d"
    TOKENS_PER_BOX = 17
    LOG_Z_EPS = 1e-3
    DELTA_NORM_MAX_ABS = 5000
    NEEDS_K = True   # decoding X, Y from (Δu, Δv) requires the intrinsics
    _TAG_RE = re.compile(r'<boxes2d3d coords="([^"]*)">(.*?)</boxes2d3d>', re.DOTALL)
    sort_by: str = "depth"

    # -- shared 2D-coord + rotation + delta/z helpers ------------------------
    @classmethod
    def _normalize_2d_coord(cls, px: float, full: int) -> int:
        return max(0, min(1000, int(round(px * 1000.0 / float(full)))))

    @classmethod
    def _format_2d_coord(cls, px: float, full: int) -> str:
        return f"{cls._normalize_2d_coord(px, full):03d}"

    @staticmethod
    def _matrix_to_rotation_6d(R: np.ndarray) -> np.ndarray:
        return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float64)

    @staticmethod
    def _rotation_6d_to_matrix(rot6d) -> np.ndarray:
        """Gram-Schmidt on the first two columns to recover a proper SO(3) matrix."""
        a1 = np.asarray(rot6d[:3], dtype=np.float64)
        a2 = np.asarray(rot6d[3:], dtype=np.float64)
        b1 = a1 / np.linalg.norm(a1)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / np.linalg.norm(b2)
        b3 = np.cross(b1, b2)
        return np.stack([b1, b2, b3], axis=1)

    @staticmethod
    def _yaw_from_R_opencv(R: np.ndarray) -> float:
        return float(np.arctan2(-R[2, 0], R[0, 0]))

    @classmethod
    def _canonicalize_rotation(cls, R: np.ndarray, dims_whl) -> Tuple[np.ndarray, np.ndarray]:
        R_out = np.array(R, dtype=np.float64).copy()
        dims_out = np.array(dims_whl, dtype=np.float64).copy()
        # Step 1: force W <= L (indices 0 and 2 in Omni3D dims order); Ry(90) on R.
        W, H_, L = dims_out[0], dims_out[1], dims_out[2]
        if W > L:
            dims_out[0], dims_out[2] = L, W
            col0 = R_out[:, 0].copy()
            col2 = R_out[:, 2].copy()
            R_out[:, 0] = -col2
            R_out[:, 2] = col0
        # Step 2: fold yaw into [0, pi); Ry(180) on R.
        yaw = cls._yaw_from_R_opencv(R_out)
        eps = 1e-4
        if yaw < 0 or yaw > np.pi - eps:
            R_out[:, 0] = -R_out[:, 0]
            R_out[:, 2] = -R_out[:, 2]
        return R_out, dims_out

    @classmethod
    def _delta_norm_xy(cls, X, Y, Z, K, anchor_u_px, anchor_v_px, image_w, image_h) -> Tuple[int, int]:
        K = np.asarray(K, dtype=np.float64)
        Z = max(float(Z), cls.LOG_Z_EPS)
        u_proj = K[0, 0] * float(X) / Z + K[0, 2]
        v_proj = K[1, 1] * float(Y) / Z + K[1, 2]
        du = int(round((u_proj - float(anchor_u_px)) / float(image_w) * 1000.0))
        dv = int(round((v_proj - float(anchor_v_px)) / float(image_h) * 1000.0))
        du = max(-cls.DELTA_NORM_MAX_ABS, min(cls.DELTA_NORM_MAX_ABS, du))
        dv = max(-cls.DELTA_NORM_MAX_ABS, min(cls.DELTA_NORM_MAX_ABS, dv))
        return du, dv

    @classmethod
    def _xy_from_delta(cls, du, dv, z, K, anchor_u_px, anchor_v_px, image_w, image_h) -> Tuple[float, float]:
        """Inverse of ``_delta_norm_xy``: (Δu, Δv) + anchor + decoded z -> (X, Y) meters."""
        K = np.asarray(K, dtype=np.float64)
        u_proj = float(anchor_u_px) + float(du) / 1000.0 * float(image_w)
        v_proj = float(anchor_v_px) + float(dv) / 1000.0 * float(image_h)
        X = z * (u_proj - K[0, 2]) / K[0, 0]
        Y = z * (v_proj - K[1, 2]) / K[1, 1]
        return X, Y

    @classmethod
    def _format_z_log(cls, z: float) -> str:
        return f"{math.log(max(float(z), cls.LOG_Z_EPS)):.3f}"

    # -- encode: boxes -> text ----------------------------------------------
    @classmethod
    def encode(cls, annos, image_w, image_h, K) -> str:
        """Encode boxes into the ``<boxes2d3d>`` coordinate string (space-joined tokens only;
        the surrounding tag + label are added by the caller). ``annos`` = dicts with center_cam,
        dimensions (W,H,L), R_cam (3x3), bbox2D (xyxy px). Sorted near-to-far."""
        if cls.sort_by == "depth":
            annos = sorted(annos, key=lambda a: float(a["center_cam"][2]))
        elif cls.sort_by == "xy":
            annos = sorted(annos, key=lambda a: a["center_cam"])
        else:
            raise NotImplementedError()
        tokens: List[str] = []
        for i, a in enumerate(annos, start=1):
            tokens += cls._encode_box_tokens(
                a["center_cam"], a["dimensions"], a["R_cam"], a["bbox2D"], i, image_w, image_h, K)
        return " ".join(tokens)

    @classmethod
    def _encode_box_tokens(cls, center, dims_whl, R, bbox2D, idx, image_w, image_h, K) -> List[str]:
        """[idx, x1, y1, x2, y2, Δu, Δv, logZ, W, H, L, r1..r6] — 17 tokens."""
        x1, y1, x2, y2 = (float(v) for v in bbox2D)
        tokens = [str(int(idx)),
                  cls._format_2d_coord(x1, image_w), cls._format_2d_coord(y1, image_h),
                  cls._format_2d_coord(x2, image_w), cls._format_2d_coord(y2, image_h)]
        # delta_bbox anchor = center of the RE-QUANTIZED bbox (so enc/dec agree exactly).
        x1_q = cls._normalize_2d_coord(x1, image_w) / 1000.0 * float(image_w)
        y1_q = cls._normalize_2d_coord(y1, image_h) / 1000.0 * float(image_h)
        x2_q = cls._normalize_2d_coord(x2, image_w) / 1000.0 * float(image_w)
        y2_q = cls._normalize_2d_coord(y2, image_h) / 1000.0 * float(image_h)
        cu = (x1_q + x2_q) / 2.0
        cv = (y1_q + y2_q) / 2.0
        R_canon, dims_canon = cls._canonicalize_rotation(np.asarray(R), dims_whl)
        rot6d = cls._matrix_to_rotation_6d(R_canon)
        du, dv = cls._delta_norm_xy(center[0], center[1], center[2], K, cu, cv, image_w, image_h)
        tokens += [str(du), str(dv), cls._format_z_log(center[2])]
        tokens += [f"{float(v):.2f}" for v in dims_canon]
        tokens += [f"{float(v):.2f}" for v in rot6d]
        return tokens

    # -- decode: text -> boxes ----------------------------------------------
    @classmethod
    def decode(cls, text, image_w, image_h, K) -> List[dict]:
        """Parse every ``<boxes2d3d>`` tag in ``text``. Returns a list of
        ``{label, span, boxes}`` where each box is
        ``{idx, bbox2d (norm [0,1000] ints), center [X,Y,Z] m, dims_whl (W,H,L),
        R (3x3, canonicalized)}``."""
        return [
            {"label": m.group(2), "span": (m.start(), m.end()),
             "boxes": cls._decode_coords(m.group(1), image_w, image_h, K)}
            for m in cls._TAG_RE.finditer(text)
        ]

    @classmethod
    def _decode_coords(cls, coords, image_w, image_h, K) -> List[dict]:
        toks = coords.split()
        n = cls.TOKENS_PER_BOX
        out = []
        for j in range(0, len(toks) - n + 1, n):
            try:
                out.append(cls._parse_box_tokens(toks[j:j + n], image_w, image_h, K))
            except ValueError:
                logging.warning(f"Error parsing box coordinates: {toks[j:j + n]} from {coords}")
        return out

    @classmethod
    def _parse_box_tokens(cls, chunk, image_w, image_h, K) -> dict:
        """Inverse of ``_encode_box_tokens``. Recovers the CANONICAL rotation the
        model emitted (encode canonicalizes W<=L + yaw-fold), not the original."""
        idx = int(chunk[0])
        bbox2d = [int(v) for v in chunk[1:5]]                 # normalized [0, 1000]
        Z = math.exp(float(chunk[7]))
        x1n, y1n, x2n, y2n = bbox2d
        anchor_u = (x1n + x2n) / 2.0 / 1000.0 * float(image_w)
        anchor_v = (y1n + y2n) / 2.0 / 1000.0 * float(image_h)
        X, Y = cls._xy_from_delta(int(chunk[5]), int(chunk[6]), Z, K, anchor_u, anchor_v, image_w, image_h)
        dims = [float(v) for v in chunk[8:11]]                # W, H, L
        R = cls._rotation_6d_to_matrix([float(v) for v in chunk[11:17]])
        return {"idx": idx, "bbox2d": bbox2d, "center": [float(X), float(Y), float(Z)],
                "dims_whl": dims, "R": R}


class Boxes3dCodec(Boxes2d3dCodec):
    """3D-only ``<boxes3d>`` format — the 3D box is emitted directly, with **no 2D box**.

    Per box: ``idx X Y logZ W H L r1..r6`` (13 tokens). Unlike ``<boxes2d3d>`` there is
    no 2D bbox and no (Δu, Δv) delta: the center X, Y are raw meters and Z is ``ln(Z)``.
    Because nothing is anchored to a projected 2D point, decoding needs **no intrinsics**
    (K). Rotation canonicalization + rotation_6d are shared with the parent codec.
    """

    TAG = "boxes3d"
    TOKENS_PER_BOX = 13
    NEEDS_K = False   # X, Y, Z are stored directly in meters
    _TAG_RE = re.compile(r'<boxes3d coords="([^"]*)">(.*?)</boxes3d>', re.DOTALL)

    @classmethod
    def encode(cls, annos, image_w=None, image_h=None, K=None) -> str:
        """Encode boxes into the ``<boxes3d>`` coordinate string (space-joined tokens only; the
        surrounding tag + label are added by the caller). ``annos`` = dicts with center_cam,
        dimensions (W,H,L), R_cam (3x3). ``image_w/image_h/K`` are accepted for a common interface
        with ``Boxes2d3dCodec`` but are unused. Sorted near-to-far."""
        if cls.sort_by == "depth":
            annos = sorted(annos, key=lambda a: float(a["center_cam"][2]))
        elif cls.sort_by == "xy":
            annos = sorted(annos, key=lambda a: a["center_cam"])
        else:
            raise NotImplementedError()
        tokens: List[str] = []
        for i, a in enumerate(annos, start=1):
            tokens += cls._encode_box_tokens(a["center_cam"], a["dimensions"], a["R_cam"], i)
        return " ".join(tokens)

    @classmethod
    def _encode_box_tokens(cls, center, dims_whl, R, idx) -> List[str]:
        """[idx, X, Y, logZ, W, H, L, r1..r6] — 13 tokens. X, Y raw meters; no 2D anchor."""
        R_canon, dims_canon = cls._canonicalize_rotation(np.asarray(R), dims_whl)
        rot6d = cls._matrix_to_rotation_6d(R_canon)
        tokens = [str(int(idx)),
                  f"{float(center[0]):.2f}", f"{float(center[1]):.2f}", cls._format_z_log(center[2])]
        tokens += [f"{float(v):.2f}" for v in dims_canon]
        tokens += [f"{float(v):.2f}" for v in rot6d]
        return tokens

    @classmethod
    def _parse_box_tokens(cls, chunk, image_w=None, image_h=None, K=None) -> dict:
        """Inverse of ``_encode_box_tokens``; no K needed. ``bbox2d`` is None (not emitted)."""
        idx = int(chunk[0])
        X, Y = float(chunk[1]), float(chunk[2])
        Z = math.exp(float(chunk[3]))
        dims = [float(v) for v in chunk[4:7]]                 # W, H, L
        R = cls._rotation_6d_to_matrix([float(v) for v in chunk[7:13]])
        return {"idx": idx, "bbox2d": None, "center": [X, Y, Z], "dims_whl": dims, "R": R}


class PointsBoxes3dCodec(Boxes2d3dCodec):
    """2D-point-anchored 3D box ``<pointsboxes3d>`` — no 2D box, but a 2D **point**.

    Per box: ``idx x y logZ W H L r1..r6`` (13 tokens). ``x, y`` are the
    ``[0, 1000]``-quantized **image-plane projection** of the 3D center (not raw meters);
    depth is ``ln(Z)``. Decoding back-projects ``(x, y, Z)`` through K to recover the
    metric X, Y — so, like ``<boxes2d3d>``, this format **needs K** to encode and decode.
    Rotation canonicalization + rotation_6d are shared with the parent codec.
    """

    TAG = "pointsboxes3d"
    TOKENS_PER_BOX = 13
    NEEDS_K = True   # x, y are a projection; recovering X, Y needs the intrinsics
    UNK = "<|UNK|>"  # placeholder used by ``encode_points`` for the masked geometry fields
    _TAG_RE = re.compile(r'<pointsboxes3d coords="([^"]*)">(.*?)</pointsboxes3d>', re.DOTALL)

    @classmethod
    def encode(cls, annos, image_w, image_h, K) -> str:
        """Encode boxes into the ``<pointsboxes3d>`` coordinate string (space-joined tokens only;
        the surrounding tag + label are added by the caller). ``annos`` = dicts with center_cam,
        dimensions (W,H,L), R_cam (3x3). Needs K to project the center. Sorted near-to-far."""
        if cls.sort_by == "depth":
            annos = sorted(annos, key=lambda a: float(a["center_cam"][2]))
        elif cls.sort_by == "xy":
            annos = sorted(annos, key=lambda a: a["center_cam"])
        else:
            raise NotImplementedError()
        tokens: List[str] = []
        for i, a in enumerate(annos, start=1):
            tokens += cls._encode_box_tokens(a["center_cam"], a["dimensions"], a["R_cam"],
                                             i, image_w, image_h, K)
        return " ".join(tokens)

    @classmethod
    def encode_points(cls, points) -> str:
        """Like :meth:`encode`, but the inputs are already 2D image-plane points (no 3D center,
        no projection, no K), and only that (x, y) is kept — depth (logZ), dimensions (W, H, L)
        and rotation (r1..r6) are all replaced with ``<|UNK|>``. Produces the same
        13-token-per-box ``<pointsboxes3d>`` layout so it stays aligned, just with the geometry
        masked out. ``points`` is a list of ``(x, y)`` tuples already normalized to [0, 1].
        Sorted by image position (x, y)."""
        points = sorted(points, key=tuple)
        tokens: List[str] = []
        for i, pt in enumerate(points, start=1):
            tokens += cls._encode_point_tokens(pt, i)
        return " ".join(tokens)

    @classmethod
    def _encode_point_tokens(cls, point, idx) -> List[str]:
        """[idx, x, y, <|UNK|> x10] — 13 tokens; (x, y) is the [0,1]-normalized point scaled to
        [0,1000], the remaining logZ, W, H, L, r1..r6 fields are masked with ``<|UNK|>``."""
        # ``full=1`` turns _format_2d_coord's px/full into the [0,1] -> [0,1000] scaling.
        tokens = [str(int(idx)),
                  cls._format_2d_coord(float(point[0]), 1), cls._format_2d_coord(float(point[1]), 1)]
        tokens += [cls.UNK] * (cls.TOKENS_PER_BOX - len(tokens))  # logZ, W, H, L, r1..r6
        return tokens

    @classmethod
    def _encode_box_tokens(cls, center, dims_whl, R, idx, image_w, image_h, K) -> List[str]:
        """[idx, x, y, logZ, W, H, L, r1..r6] — 13 tokens. x, y = [0,1000] projection of the
        center through K (image plane)."""
        K = np.asarray(K, dtype=np.float64)
        X, Y, Z = float(center[0]), float(center[1]), float(center[2])
        Zc = max(Z, cls.LOG_Z_EPS)
        u_proj = K[0, 0] * X / Zc + K[0, 2]
        v_proj = K[1, 1] * Y / Zc + K[1, 2]
        R_canon, dims_canon = cls._canonicalize_rotation(np.asarray(R), dims_whl)
        rot6d = cls._matrix_to_rotation_6d(R_canon)
        tokens = [str(int(idx)),
                  cls._format_2d_coord(u_proj, image_w), cls._format_2d_coord(v_proj, image_h),
                  cls._format_z_log(Z)]
        tokens += [f"{float(v):.2f}" for v in dims_canon]
        tokens += [f"{float(v):.2f}" for v in rot6d]
        return tokens

    @classmethod
    def _parse_box_tokens(cls, chunk, image_w, image_h, K) -> dict:
        """Inverse of ``_encode_box_tokens``: back-project the 2D point + logZ through K."""
        K = np.asarray(K, dtype=np.float64)
        idx = int(chunk[0])
        xn, yn = int(chunk[1]), int(chunk[2])
        Z = math.exp(float(chunk[3]))
        u_px = xn / 1000.0 * float(image_w)
        v_px = yn / 1000.0 * float(image_h)
        X = Z * (u_px - K[0, 2]) / K[0, 0]
        Y = Z * (v_px - K[1, 2]) / K[1, 1]
        dims = [float(v) for v in chunk[4:7]]                 # W, H, L
        R = cls._rotation_6d_to_matrix([float(v) for v in chunk[7:13]])
        return {"idx": idx, "bbox2d": None, "center": [float(X), float(Y), float(Z)],
                "dims_whl": dims, "R": R}


def seconds_to_timestamp(seconds, second_decimal_places=2):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60  # Keep decimal
    seconds = f"%0{second_decimal_places+3}.{second_decimal_places}f" % seconds
    formatted = f"{hours:02}:{minutes:02}:{seconds}"
    return formatted


class GroundingPreprocessor(BaseConfig):
    """Formats grounding inputs (Points, VideoPoints, VideoTracks, ect.) into text strings"""
    coordinate_scale: str = "1000"
    dist_scale: str = "m"  # raw metres (%.2f); "log"=log1p(dist*100), "cm"=int cm
    sort_order: str = "xy"
    """Order points within one image: "xy" by the rounded coordinate, "random", or "given" to emit them
    as passed. "given" is for a caller that has already ordered them on some key this renderer cannot
    see -- the point-token models' `sort_input_points="patch"` sorts a GIVEN point list by its patch
    address, which needs the image's patch grid."""
    sort_by_object_id: bool = True
    sort_tracking: bool = True
    image_sep: str = "\t"
    seconds_decimal_places: int = 1
    output_timestamp_mode: str = "seconds_decimal"
    sort_by_image_id: bool = False
    box3d_format: str = "boxes2d3d"
    """3D-box render format (one of the ``Boxes*Codec`` tags):
      ``boxes2d3d``     -> 2D bbox + Δ-anchored 3D center (needs K).
      ``boxes3d``       -> 3D box emitted directly, raw metric X, Y, no 2D anchor (no K).
      ``pointsboxes3d`` -> 2D point (image-plane projection of the center) + logZ (needs K)."""
    coord_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)
    frame_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)
    points_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)
    coord_3d_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)
    frame_3d_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)
    points_3d_regex: Any = dataclasses.field(default=None, metadata={"omegaconf_ignore": True}, init=False)

    @staticmethod
    def build(pointing_format: str, **kwargs):
        if pointing_format == "html-v1":
            return GroundingPreprocessor(**kwargs)
        elif pointing_format == "html-v2":
            return GroundingPreprocessor(image_sep=";", **kwargs)
        elif pointing_format == "html-v3":
            return GroundingPreprocessor(image_sep=";", sort_by_object_id=False, **kwargs)
        else:
            raise NotImplementedError(pointing_format)

    def __post_init__(self):
        assert self.image_sep in ["\t", ":", ",", ";"]
        # Require a space right after the tag name so <points3d ...> is NOT matched as a 2D <points ...>.
        self.coord_regex = re.compile(r'<(points|tracks|bboxes) .*?coords="([0-9\t:;, .]+)"/?"?>')
        self.frame_regex = re.compile(r'(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)')
        self.coord_3d_regex = re.compile(r'<(points3d) .*?coords="([0-9\t:;, .]+)"/?"?>')
        self.frame_3d_regex = re.compile(r'(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)')
        # A 3d point is `{i} {x} {y} 1 {dist}` when the distance is measurable and `{i} {x} {y} 0`
        # when it is not, so the distance group is present only in the measurable form.
        dist = r"(?:1 ([0-9]+(?:\.[0-9]+)?)|0(?![0-9.]))"
        if self.coordinate_scale == "1000":
            self.points_regex = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")
            self.points_3d_regex = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4}) " + dist)
        elif self.coordinate_scale == "100":
            self.points_regex = re.compile(r"([0-9]+) ([0-9]\.[0-9][0-9]) ([0-9]\.[0-9][0-9])")
            self.points_3d_regex = re.compile(
                r"([0-9]+) ([0-9]\.[0-9][0-9]) ([0-9]\.[0-9][0-9]) " + dist)
        else:
            raise NotImplementedError(self.coordinate_scale)

    def __call__(self, grounding, multi_modal_inputs) -> str:
        grounding = normalize_coordinates(grounding, multi_modal_inputs)
        if isinstance(grounding, Points):
            point_list = defaultdict(list)
            for ix, x, y in grounding.coordinates:
                point_list[int(ix)+1].append((x, y))
            if grounding.format_as is not None:
                raise NotImplementedError(grounding.format_as)
            return self.format_multi_image_points(
                list(point_list), list(point_list.values()), grounding.label)
        elif isinstance(grounding, VideoPoints):
            assert len(multi_modal_inputs) == 1, "Multiple videos not supported"
            timestamps = defaultdict(list)
            for ix, ts, x, y in grounding.coordinates:
                timestamps[ts].append((x, y))
            times = sorted(timestamps.keys())
            return self.format_video_points(
                times, [timestamps[ts] for ts in times], label=grounding.label)
        elif isinstance(grounding, VideoTracks):
            assert len(multi_modal_inputs) == 1, "Multiple videos not supported"
            frames_dict = defaultdict(dict)
            for _, obj_id, ts, x, y in grounding.coordinates:
                frames_dict[ts][obj_id] = (x, y)
            return self.format_video_tracks(frames_dict, label=grounding.label)
        elif isinstance(grounding, BoundingBoxes3D):
            out = self._format_boxes3d(grounding, multi_modal_inputs)
            return out
        elif isinstance(grounding, Points3D):
            point_list = defaultdict(list)
            for ix, x, y, dist in grounding.coordinates:
                point_list[int(ix) + 1].append((x, y, dist))
            if getattr(grounding, "supervise_depth", True):
                return self.format_multi_image_points_3d(
                    list(point_list), list(point_list.values()), grounding.label)
            # Filler distances (2d pointing rendered as 3d_pointing): hand the preprocessor the same
            # text split into segments so the distance VALUES get no loss. The token ids are identical
            # to the supervised path, so the sequence looks like a real 3d_pointing example.
            return self.multi_image_points_3d_masked(
                list(point_list), list(point_list.values()), grounding.label)
        else:
            raise NotImplementedError(type(grounding))

    # --- format methods ---

    def format_video_tracks(self, frames_dict, label, rng=None) -> str:
        coord_str = self.build_video_track_coordinates(frames_dict)
        return self._build_point_str(label, coord_str, "tracks")

    def format_video_points(self, timestamps, points, label, rng=None) -> str:
        coord_str = self._build_multi_image_coordinates(rng, timestamps, points, multi_image=False)
        return self._build_point_str(label, coord_str, "points")

    def format_multi_image_points(self, image_indices, points, label, rng=None) -> str:
        coord_str = self._build_multi_image_coordinates(rng, image_indices, points, multi_image=True)
        return self._build_point_str(label, coord_str, "points")

    # 3D-box render format -> codec.
    BOX3D_CODECS = {c.TAG: c for c in (Boxes2d3dCodec, Boxes3dCodec, PointsBoxes3dCodec)}

    def _box3d_codec(self):
        try:
            return self.BOX3D_CODECS[self.box3d_format]
        except KeyError:
            raise NotImplementedError(f"Unknown box3d_format: {self.box3d_format!r}")

    def _format_boxes3d(self, grounding: BoundingBoxes3D, multi_modal_inputs) -> str:
        boxes = grounding.coordinates
        if not boxes:
            return "There are none."
        w, h = multi_modal_inputs[boxes[0].mm_ix]["image_size"]
        codec = self._box3d_codec()

        if codec is not Boxes2d3dCodec:
            # 3D box emitted directly (no 2D bbox). K is only needed by projection-based
            # formats (pointsboxes3d); boxes3d ignores it.
            if codec.NEEDS_K:
                assert grounding.K is not None, f"<{codec.TAG}> needs K to project the 3D center"
            annos = [{
                "center_cam": b.center,
                "dimensions": b.size,                          # (W, H, L), Omni3D order
                "R_cam": np.asarray(b.rotation, dtype=np.float64),
            } for b in boxes]
            coord_str = codec.encode(annos, w, h, grounding.K)
            return self._build_point_str(grounding.label, coord_str, codec.TAG)

        assert grounding.K is not None, "BoundingBoxes3D needs K to project the 3D boxes"
        K = np.asarray(grounding.K, dtype=np.float64)
        annos = []
        for b in boxes:
            assert b.bbox_2d is not None, "<boxes2d3d> (variant a) requires a 2D bbox on each Box3D"
            x1, y1, x2, y2 = b.bbox_2d  # normalized [0,1]
            annos.append({
                "bbox2D": [x1 * w, y1 * h, x2 * w, y2 * h],   # pixels
                "center_cam": b.center,
                "dimensions": b.size,                          # (W, H, L), Omni3D order
                "R_cam": np.asarray(b.rotation, dtype=np.float64),
            })
        coord_str = Boxes2d3dCodec.encode(annos, w, h, K)
        return self._build_point_str(grounding.label, coord_str, Boxes2d3dCodec.TAG)

    def format_multi_image_points_3d(self, image_indices, points, label, rng=None) -> str:
        coord_str = self._build_multi_image_coordinates_3d(rng, image_indices, points)
        return self._build_point_str(label, coord_str, "points3d")

    def multi_image_points_3d_masked(self, image_indices, points, label, rng=None):
        """`format_multi_image_points_3d` with the distance VALUES marked unsupervised.

        Returns a plain string -- byte-identical to the supervised render -- when nothing would be
        masked, which happens when every point is unmeasurable (those end at the `0` flag) or there
        are no points at all. Only when a value is actually masked is a `MaskedText` returned.
        """
        segments = self._multi_image_coordinates_3d_segments(rng, image_indices, points)
        if not any(is_masked for _, is_masked in segments):
            coord_str = "".join(text for text, _ in segments)
            return self._build_point_str(label, coord_str, "points3d")
        prefix, suffix = self._point_str_parts(label, "points3d")
        return MaskedText([(prefix, False)] + segments + [(suffix, False)])

    # --- coordinate building ---

    def build_video_track_coordinates(self, frames_dict) -> str:
        frame_strings = []
        point_id_to_index = {}
        for ts in sorted(frames_dict):
            point_list = [[obj_id, self._scale_point(pt)] for obj_id, pt in frames_dict[ts].items()]

            if self.sort_tracking:
                if self.sort_order == "xy":
                    point_list.sort(key=lambda x: x[1])
                else:
                    raise NotImplementedError(self.sort_order)
                # Remap point_id so it matches the new sorted order
                for point in point_list:
                    point_id = point[0]
                    if point_id not in point_id_to_index:
                        point_id_to_index[point_id] = len(point_id_to_index)
                    point[0] = point_id_to_index[point_id] + 1

            if self.sort_by_object_id:
                assert self.sort_order == "xy"
                point_list.sort(key=lambda x: x[0])  # stable: preserves point order within object

            idx, points = list(zip(*point_list))
            frame_points_str = self._format_image_points(idx, points)
            time_str = self.format_output_timestamp(parse_timestamp(ts))
            frame_strings.append(f"{time_str} {frame_points_str}")
        return self.image_sep.join(frame_strings)

    def _build_multi_image_coordinates(self, rng, timestamps, frame_points, multi_image) -> str:
        on = 1
        frame_strs = []
        if self.sort_by_image_id:
            ix = np.argsort(timestamps)
        else:
            ix = range(len(frame_points))
        for i in ix:
            points = frame_points[i]
            timestamp = timestamps[i]
            frame_str = self.build_single_image_coordinates(rng, points, on)
            on += len(points)
            prefix = str(timestamp) if multi_image else self.format_output_timestamp(timestamp)
            frame_strs.append(f"{prefix} {frame_str}")
        return self.image_sep.join(frame_strs)

    def build_single_image_coordinates(self, rng, points: List, idx_start=1) -> str:
        scaled_points = [self._scale_point(point) for point in points]
        # Sort after rounding so tied values after rounding stay consistent with the text
        if self.sort_order == "xy":
            ix = sorted(range(len(scaled_points)), key=lambda x: scaled_points[x])
        elif self.sort_order == "random":
            ix = rng.permutation(len(scaled_points))
        elif self.sort_order == "given":
            ix = range(len(scaled_points))
        else:
            raise NotImplementedError(self.sort_order)
        scaled_points = [scaled_points[i] for i in ix]
        idx = range(idx_start, idx_start + len(scaled_points))
        return self._format_image_points(idx, scaled_points)

    def _build_multi_image_coordinates_3d(self, rng, image_indices, frame_points) -> str:
        return "".join(
            text for text, _ in
            self._multi_image_coordinates_3d_segments(rng, image_indices, frame_points))

    def _multi_image_coordinates_3d_segments(
            self, rng, image_indices, frame_points) -> List[Tuple[str, bool]]:
        """Multi-image version of `_image_points_3d_segments`; the string builder joins these."""
        on = 1
        segments = []
        for i in range(len(frame_points)):
            prefix = ("" if i == 0 else self.image_sep) + f"{image_indices[i]} "
            segments.append((prefix, False))
            segments += self.build_single_image_coordinates_3d_segments(rng, frame_points[i], on)
            on += len(frame_points[i])
        return segments

    def _scale_and_sort_3d(self, rng, points, idx_start):
        """Scale and sort one image's (x, y, dist) points, shared by the string and segment paths."""
        # sort by scaled xy exactly like the 2D path so the answer's order matches the given points'
        # order in the point_to_depth question.
        scaled_points = [self._scale_point((x, y)) for x, y, _ in points]
        scaled_dists = [self._scale_dist(dist) for _, _, dist in points]
        if self.sort_order == "xy":
            ix = sorted(range(len(scaled_points)), key=lambda x: scaled_points[x])
        elif self.sort_order == "random":
            ix = rng.permutation(len(scaled_points))
        elif self.sort_order == "given":
            ix = range(len(scaled_points))
        else:
            raise NotImplementedError(self.sort_order)
        scaled_points = [scaled_points[i] for i in ix]
        scaled_dists = [scaled_dists[i] for i in ix]
        idx = range(idx_start, idx_start + len(scaled_points))
        return idx, scaled_points, scaled_dists

    def build_single_image_coordinates_3d(self, rng, points, idx_start=1) -> str:
        return self._format_image_points_3d(*self._scale_and_sort_3d(rng, points, idx_start))

    def build_single_image_coordinates_3d_segments(
            self, rng, points, idx_start=1) -> List[Tuple[str, bool]]:
        return self._image_points_3d_segments(*self._scale_and_sort_3d(rng, points, idx_start))

    # --- low-level helpers ---

    def format_output_timestamp(self, time_value) -> str:
        """Format a timestamp for use in a video coordinate string"""
        time_value = parse_timestamp(time_value)
        if isinstance(time_value, str):
            return time_value
        if self.output_timestamp_mode == "timestamp":
            return seconds_to_timestamp(time_value, self.seconds_decimal_places)
        elif self.output_timestamp_mode == "seconds":
            return str(round(time_value, self.seconds_decimal_places))
        elif self.output_timestamp_mode == "seconds_decimal":
            # Cast to float so there will always be a decimal
            return str(round(float(time_value), self.seconds_decimal_places))
        else:
            raise NotImplementedError(self.output_timestamp_mode)

    def _scale_point(self, point):
        x, y = point
        if not (0 <= x <= 1.0 and 0 <= y <= 1.0):
            logging.warning(f"Out of bound points {point}")
            x, y = max(0, min(x, 1.0)), max(0, min(y, 1.0))
        if self.coordinate_scale == "1000":
            return round(1000 * float(x)), round(1000 * float(y))
        elif self.coordinate_scale == "100.0":
            return round(100 * float(x), 1), round(100 * float(y), 1)
        else:
            raise NotImplementedError(self.coordinate_scale)

    def _format_image_points(self, idx, scaled_points) -> str:
        if self.coordinate_scale == "1000":
            text_format = "%03d"
        elif self.coordinate_scale == "100.0":
            text_format = "%0.1f"
        else:
            raise NotImplementedError(self.coordinate_scale)
        norm_points = [[text_format % x, text_format % y] for x, y in scaled_points]
        return " ".join(f"{i} {x} {y}" for i, (x, y) in zip(idx, norm_points))

    def _scale_dist(self, dist):
        if dist < 0:
            return dist
        if self.dist_scale == "m":
            return dist
        elif self.dist_scale == "cm":
            return round(dist * 100)
        elif self.dist_scale == "log":
            return np.log1p(dist * 100)
        else:
            raise NotImplementedError(self.dist_scale)

    def _decode_dist(self, dist):
        dist = float(dist)
        if dist < 0:
            return dist
        if self.dist_scale == "log":
            return float(np.expm1(dist) / 100)
        elif self.dist_scale == "cm":
            return dist / 100
        return dist

    def _dist_format(self):
        return "%03d" if self.dist_scale == "cm" else "%0.2f"

    def _image_points_3d_segments(self, idx, scaled_points, norm_dists) -> List[Tuple[str, bool]]:
        """The 3d coord string as (text, is_masked) pieces; `_format_image_points_3d` joins these, so
        the two can never drift.

        Only the distance VALUE is maskable. The `1`/`0` measurability flag is real supervision, so an
        unmeasurable point -- which ends at the flag -- contributes no masked piece at all.
        """
        if self.coordinate_scale == "1000":
            text_format = "%03d"
        elif self.coordinate_scale == "100.0":
            text_format = "%0.1f"
        else:
            raise NotImplementedError(self.coordinate_scale)
        dist_format = self._dist_format()
        segments = []
        for n, (i, (x, y), d) in enumerate(zip(idx, scaled_points, norm_dists)):
            head = f"{'' if n == 0 else ' '}{i} {text_format % x} {text_format % y} "
            if d >= 0:
                segments.append((head + "1", False))
                segments.append((f" {dist_format % d}", True))
            else:
                segments.append((head + "0", False))
        return segments

    def _format_image_points_3d(self, idx, scaled_points, norm_dists) -> str:
        """`{i} {x} {y} 1 {dist}` per point, or `{i} {x} {y} 0` when the distance is unmeasurable
        (negative sentinel): the 0/1 flag states measurability and no distance follows a 0."""
        return "".join(
            text for text, _ in self._image_points_3d_segments(idx, scaled_points, norm_dists))

    def _point_str_parts(self, label: str, kind: str) -> Tuple[str, str]:
        """The tag text around a coord string, so a segment path can wrap its own pieces."""
        # label is None -> the label-less grounding form the 3D path relies on (point_to_depth,
        # structured MVP): no label and no closing tag, rather than a literal "None" inside the tag.
        if label is None:
            return f'<{kind} coords="', '">'
        return f'<{kind} coords="', f'">{label}</{kind}>'

    def _build_point_str(self, label: str, coord_str: str, kind: str) -> str:
        if not coord_str:
            return ""
        prefix, suffix = self._point_str_parts(label, kind)
        return prefix + coord_str + suffix

    # --- extraction (for decoding model output) ---

    def extract_grounding(self, text, mm_metadata) -> InterleavedText:
        """Convert model output into structured message content.

        Handles the point/track/bbox tags (``coord_regex``), 3D-point tags (``coord_3d_regex``), and
        3D-box tags (``<boxes2d3d>`` etc.) together, replacing each with a PLACEHOLDER in order.
        """
        text_parts = []
        groundings = []
        on = 0
        matches = ([("points", None, m) for m in self.coord_regex.finditer(text)]
                  + [("3d", None, m) for m in self.coord_3d_regex.finditer(text)])
        for codec in (Boxes2d3dCodec, Boxes3dCodec, PointsBoxes3dCodec):
            matches += [("boxes3d", codec, m) for m in codec._TAG_RE.finditer(text)]
        matches.sort(key=lambda km: km[2].start())
        for kind, codec, m in matches:
            if m.start() < on:
                continue
            if kind == "points":
                grounding = self._points_grounding(m, mm_metadata)
            elif kind == "boxes3d":
                grounding = self._boxes3d_grounding(m, mm_metadata, codec)
            else:  # 3d
                grounding = self._points3d_grounding(m, mm_metadata)
            if grounding is None:
                continue
            text_parts.append(text[on:m.start()])
            on = m.end()
            groundings.append(grounding)
        text_parts.append(text[on:])
        return InterleavedText(PLACEHOLDER.join(text_parts), groundings)

    def _points3d_grounding(self, coord, mm_metadata):
        """Build a Points3D from a ``<points3d ...>`` tag match."""
        all_points = []
        for point_grp in self.frame_3d_regex.finditer(coord.group(2)):
            frame_id = float(point_grp.group(1))
            for idx, x, y, dist in self._points_from_num_str_3d(point_grp.group(2)):
                all_points.append((frame_id, idx, x, y, dist))
        if not all_points:
            return None
        sizes = [x["image_size"] for x in mm_metadata]
        return Points3D([
            (int(f) - 1, x * sizes[int(f) - 1][0], y * sizes[int(f) - 1][1], dist)
            for f, _, x, y, dist in all_points])

    def _points_from_num_str_3d(self, text):
        for points in self.points_3d_regex.finditer(text):
            ix, x, y, dist = points.group(1), points.group(2), points.group(3), points.group(4)
            if self.coordinate_scale == "1000":
                x, y = float(x) / 1000, float(y) / 1000
            elif self.coordinate_scale == "100":
                x, y = float(x) / 100, float(y) / 100
            else:
                raise NotImplementedError(self.coordinate_scale)
            # dist is None for the `0` (unmeasurable) form -> the negative sentinel.
            dist = -1.0 if dist is None else self._decode_dist(dist)
            if 0 <= x <= 1.0 and 0 <= y <= 1.0:
                yield int(ix), x, y, dist

    def _points_grounding(self, coord, mm_metadata):
        """Build a Points/VideoPoints/VideoTracks from a point/track/bbox tag match."""
        all_points = []
        for point_grp in self.frame_regex.finditer(coord.group(2)):
            frame_id = float(point_grp.group(1))
            for idx, x, y in self._points_from_num_str(point_grp.group(2)):
                all_points.append((frame_id, idx, x, y))
        if not all_points:
            return None
        if coord.group(1) == "tracks":
            assert len(mm_metadata) == 1, "Only single-video tracks supported"
            w, h = mm_metadata[0]["image_size"]
            return VideoTracks([(0, obj, fr, x * w, y * h) for fr, obj, x, y in all_points])
        elif len(mm_metadata) == 1 and "timestamps" in mm_metadata[0]:
            w, h = mm_metadata[0]["image_size"]
            return VideoPoints([(0, fr, x * w, y * h) for fr, _, x, y in all_points])
        else:
            sizes = [x["image_size"] for x in mm_metadata]
            return Points([
                (int(f) - 1, x * sizes[int(f) - 1][0], y * sizes[int(f) - 1][1])
                for f, _, x, y in all_points
            ])

    def _boxes3d_grounding(self, m, mm_metadata, codec=Boxes2d3dCodec):
        """Decode a ``<boxes2d3d>`` / ``<boxes3d>`` tag into a BoundingBoxes3D.

        ``<boxes2d3d>`` needs the intrinsics K + image size (to recover X, Y from the
        (Δu, Δv) anchor); ``<boxes3d>`` stores X, Y, Z directly and needs neither.
        Returns None when K is required but unavailable (the tag is left as text)."""
        meta = mm_metadata[0]
        w, h = meta["image_size"]
        K = meta.get("K")
        if codec.NEEDS_K and K is None:
            return None  # Δ-anchored center recovery needs intrinsics; leave the tag as text
        boxes = []
        for b in codec._decode_coords(m.group(1), w, h, K):
            bbox_2d = None
            if b["bbox2d"] is not None:
                x1n, y1n, x2n, y2n = b["bbox2d"]
                bbox_2d = (x1n / 1000.0, y1n / 1000.0, x2n / 1000.0, y2n / 1000.0)  # normalized [0,1]
            boxes.append(Box3D(
                mm_ix=0,
                center=tuple(float(v) for v in b["center"]),            # (X, Y, Z) meters
                size=tuple(float(v) for v in b["dims_whl"]),            # (W, H, L), Omni3D order
                rotation=tuple(tuple(float(v) for v in row) for row in b["R"]),
                bbox_2d=bbox_2d,
            ))
        K_t = None if K is None else tuple(
            tuple(float(v) for v in row) for row in np.asarray(K, dtype=np.float64).reshape(3, 3))
        return BoundingBoxes3D(boxes, label=m.group(2), K=K_t)

    def _points_from_num_str(self, text):
        for points in self.points_regex.finditer(text):
            ix, x, y = points.group(1), points.group(2), points.group(3)
            if self.coordinate_scale == "1000":
                x, y = float(x) / 1000 , float(y) / 1000
            elif self.coordinate_scale == "100":
                x, y = float(x) / 100, float(y) / 100
            else:
                raise NotImplementedError(self.coordinate_scale)
            if 0 <= x <= 1.0 and 0 <= y <= 1.0:
                yield int(ix), x, y
