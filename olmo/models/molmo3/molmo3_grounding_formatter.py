import dataclasses
import logging
import math
import re
from enum import IntEnum, StrEnum
from functools import lru_cache
from typing import List, Tuple, Optional

import einops
import numpy as np
import torch
from omegaconf import DictConfig
from torchvision.transforms import functional, InterpolationMode

from olmo.models.molmo2.grounding_formatter import Boxes3dCodec
from olmo.config import BaseConfig
from olmo.message import normalize_coordinates, Points, Points3D, PointsNormal, DoPoints, \
    VideoPoints, VideoTracks, InterleavedText, PLACEHOLDER, Segmentation, BoundingBoxes3D, Box3D, \
    CameraIntrinsics, CameraParam
from olmo.preprocessing.preprocessor_utils import TokenizedVisionData, MaskedText
from olmo.util import ann_to_mask, find_most_central_point, sample_box, flatten_lists

log = logging.getLogger(__name__)


def patch_order_for_input_points(grounding, mm_data, patch_location):
    """The order a GIVEN point list would come out in if it were emitted as patch tokens.

    An input (question) point is written as text, which the molmo2 renderer sorts by scaled xy, while
    an ANSWER point is sorted by its patch address -- and the two orders differ, one being x-major over
    the image and the other row-major over the patch grid. A task whose answer echoes the given points
    (point_to_depth) therefore has to learn a permutation for no reason; ordering the question the way
    the answer will come out removes it.

    Returns None when the order cannot be computed -- no patch grid in ``mm_data``, fewer than two
    points, or a grounding whose coordinates are not plain ``(image, x, y[, dist])`` -- so the caller
    falls back to the renderer's own sort.
    """
    if not isinstance(grounding, (Points, Points3D)):
        return None
    coords = grounding.coordinates
    if coords is None or len(coords) < 2:
        return None
    if not mm_data or "vit_patch_mapping" not in (mm_data[0] or {}):
        return None
    # The patch address is defined on normalized coordinates, but only the ORDER is taken from this
    # copy: the caller still hands the renderer the un-normalized grounding, which normalizes itself.
    normalized = normalize_coordinates(grounding, mm_data).coordinates
    target_ids = build_pointing_targets_multi_image(
        [(c[0], c[1], c[2]) for c in normalized], mm_data, patch_location)
    return sorted(range(len(target_ids)), key=lambda i: list(target_ids[i]))


def get_patch_coordinates(point, patch_idx_arr, pooling_idx, location=None):
    """Build ground truth target ids for a point

    point: (x, y) normalized coordinates between 0 and 1
    patch_idx_arr: Mapping of patch x,y coordinates -> patch_id
    pooling_idx: Mapping of token_id -> patch_ids pooled for that token
    location: How/whether to include location targets
    """
    x, y = point
    if location == "3x3":
        location = 3

    # Figure out what ViT subpatch the point belongs to
    p_h, p_w = patch_idx_arr.shape
    p_x, p_y = p_w * x, p_h * y
    p_x_ix, p_y_ix = min(math.floor(p_x), p_w-1), min(math.floor(p_y), p_h-1)
    vit_patch_id = patch_idx_arr[p_y_ix, p_x_ix]

    # Get the corresponding patch id using `pooling_idx`
    token_patch_id = np.argwhere(np.any(pooling_idx == vit_patch_id, -1))
    assert len(token_patch_id) == 1, "Malformed pooling array"
    token_patch_id = token_patch_id[0, 0]

    # Get the subpatch id as the index of `vit_patch_id` within the patches
    # that were pooled for that token
    sub_patch_id = np.argwhere(pooling_idx[token_patch_id] == vit_patch_id)[0, 0]

    # Get the location token if needed
    if not location:
        return token_patch_id, sub_patch_id
    in_patch_x = (p_x - p_x_ix)
    in_patch_y = (p_y - p_y_ix)
    location_id = min(math.floor(in_patch_y * location), location-1) + min(math.floor(in_patch_x*location), location-1) * location
    return token_patch_id, sub_patch_id, location_id


def build_pointing_targets_multi_image(points, mm_data: List[dict], location=None):
    """Build ground truth target ids for set of images"""
    point_target_ids = []
    for t_f, x, y in points:
        t = int(t_f)
        assert t == t_f
        data = mm_data[t]
        token_pooling = data["token_pooling"]
        patch_ids = get_patch_coordinates(
            (x, y), data["vit_patch_mapping"], token_pooling, location=location
        )
        # Offset so its correct for token_ids relative the entire set of images. NB sum over PRIOR
        # images' own token counts (d["token_pooling"]), not the current image's (`token_pooling`) --
        # the old `for x in mm_data[:t]` never used x, giving t*n_tokens(image_t) instead of the
        # cumulative sum; only correct for single-image (t=0) or equal-sized views. Breaks MVP's
        # heterogeneous multi-view rows. Matches the decoder's cumsum in token_ids_to_coordinates.
        token_id = patch_ids[0] + sum(d["token_pooling"].shape[0] for d in mm_data[:t])
        point_target_ids.append((token_id,) + patch_ids[1:])
    return point_target_ids


def build_pointing_targets_video(points, mm_data: List[dict], location=None):
    """Build ground truth target ids for set of images"""
    point_target_ids = []
    assert len(mm_data) == 1
    mm_data = mm_data[0]
    timestamps = mm_data["timestamps"]
    token_pooling = mm_data["token_pooling"]
    patch_mapping = mm_data["vit_patch_mapping"]
    for ix, ts, x, y in points:
        assert ix == 0
        frame_ix = np.argmin(np.abs(timestamps - ts))
        point_target_ids.append(get_patch_coordinates(
            (x, y), patch_mapping[frame_ix], token_pooling, location=location))
    return point_target_ids


def token_ids_to_coordinates(targets, mm_data, patch_location, return_indices=False):
    """Convert patch-token targets back to pixel coordinates.

    targets: [N, 2] or [N, 3] arrays of (token_id, subpatch_id[, loc_id])
    mm_data: list of per-image/video dicts, each with "vit_patch_mapping",
             "token_pooling", "image_size", and optionally "timestamps"
    patch_location: None, "3x3", or 3
    return_indices: also return which targets were decoded. Generated ids the image has no room for
        are skipped, so the output can be shorter than `targets`; a caller holding a parallel per-point
        payload (a distance, an object id) needs these to drop a skipped point's payload instead of
        shifting it onto the next point.
    """
    if targets is None or len(targets) == 0:
        return ([], []) if return_indices else []
    if patch_location == "3x3":
        patch_location = 3
    targets = np.asarray(targets)

    def loc_offsets(patch_ix):
        """(dx, dy) within the patch for a location id, or None if the id is out of range."""
        loc = int(targets[patch_ix, 2])
        if not 0 <= loc < patch_location * patch_location:
            return None
        return ((loc // patch_location + 0.5) / patch_location,
                (loc % patch_location + 0.5) / patch_location)

    is_video = len(mm_data) == 1 and "timestamps" in mm_data[0]
    extracted_points = []
    kept_indices = []

    if is_video:
        data = mm_data[0]
        pooling = data["token_pooling"]
        vit_patch_mapping = data["vit_patch_mapping"]  # (n_frames, h, w)
        timestamps = data["timestamps"]
        image_size = data["image_size"]
        rows, cols = targets[:, 0].astype(int), targets[:, 1].astype(int)
        for patch_ix in range(len(targets)):
            # Read the pooling table per target so an out-of-range id is skipped rather than raising.
            if not (0 <= rows[patch_ix] < pooling.shape[0]
                    and 0 <= cols[patch_ix] < pooling.shape[1]):
                log.error("Out-of-range patch/subpatch token id")
                continue
            patch = pooling[rows[patch_ix], cols[patch_ix]]
            patch_coords = np.argwhere(vit_patch_mapping == patch)
            if len(patch_coords) == 1:
                t, p_y, p_x = patch_coords[0]
                if targets.shape[-1] == 3:
                    offsets = loc_offsets(patch_ix)
                    if offsets is None:
                        log.error("Out-of-range location token id")
                        continue
                    p_x += offsets[0]
                    p_y += offsets[1]
                else:
                    p_x += 0.5
                    p_y += 0.5
                extracted_points.append([
                    timestamps[t],
                    (p_x / vit_patch_mapping.shape[2]) * image_size[0],
                    (p_y / vit_patch_mapping.shape[1]) * image_size[1],
                ])
                kept_indices.append(patch_ix)
            else:
                log.error("Invalid patch id encountered")
    else:
        # Single or multi-image: token IDs are globally offset by prior image token counts.
        token_counts = [data["token_pooling"].shape[0] for data in mm_data]
        cumulative = np.cumsum([0] + token_counts)
        for patch_ix, (token_id, subpatch_id, *_rest) in enumerate(targets):
            image_ix = min(int(np.searchsorted(cumulative[1:], token_id, side="right")), len(mm_data) - 1)
            local_token_id = int(token_id) - int(cumulative[image_ix])
            data = mm_data[image_ix]
            pooling = data["token_pooling"]
            vit_patch_mapping = data["vit_patch_mapping"]
            image_size = data["image_size"]
            if not (0 <= local_token_id < pooling.shape[0]
                    and 0 <= int(subpatch_id) < pooling.shape[1]):
                log.error("Out-of-range patch/subpatch token id")
                continue
            vit_patch_id = pooling[local_token_id, int(subpatch_id)]
            patch_coords = np.argwhere(vit_patch_mapping == vit_patch_id)
            if len(patch_coords) == 1:
                p_y, p_x = patch_coords[0]
                if targets.shape[-1] == 3:
                    offsets = loc_offsets(patch_ix)
                    if offsets is None:
                        log.error("Out-of-range location token id")
                        continue
                    p_x += offsets[0]
                    p_y += offsets[1]
                else:
                    p_x += 0.5
                    p_y += 0.5
                extracted_points.append([
                    image_ix,
                    (p_x / vit_patch_mapping.shape[1]) * image_size[0],
                    (p_y / vit_patch_mapping.shape[0]) * image_size[1],
                ])
                kept_indices.append(patch_ix)
            else:
                log.error("Invalid patch id encountered")
    return (extracted_points, kept_indices) if return_indices else extracted_points


def segmentation_grid(mm_data) -> Tuple[int, int, int, int]:
    """The patch grid masks are built on, the pooling window, and the pooled tokens before the grid.

    All three are read off what the image preprocessor actually produced rather than assumed, so the
    same code covers the multi-crop modes -- where a low-res global crop occupies the leading pooled
    tokens and the grid comes from the tiled high-res crops -- and `dynamic`, where there is one crop,
    no global crop, and a grid that differs per image.

    :return: (patch_h, patch_w, pooling, n_prefix_pooled)
    """
    mapping = mm_data["vit_patch_mapping"]
    assert mapping is not None and mapping.ndim == 2, \
        f"segmentation needs a 2-D patch grid, got {None if mapping is None else mapping.shape}"
    patch_h, patch_w = mapping.shape
    token_pooling = mm_data["token_pooling"]
    pooling = int(round(np.sqrt(token_pooling.shape[-1])))
    assert pooling * pooling == token_pooling.shape[-1], \
        f"segmentation assumes square pooling, got {token_pooling.shape[-1]} patches per token"
    # The grid is padded up to a whole number of pooling windows
    n_pooled = -(-patch_h // pooling) * -(-patch_w // pooling)
    n_prefix_pooled = token_pooling.shape[0] - n_pooled
    assert n_prefix_pooled >= 0, (
        f"grid {patch_h}x{patch_w} needs {n_pooled} pooled tokens but only "
        f"{token_pooling.shape[0]} exist")
    return patch_h, patch_w, pooling, n_prefix_pooled


ID_LAST_RE = re.compile(f"{re.escape('<|POINT_LOC|>')} ?([0-9]+)")
# A box3d track's id sits at the box boundary, before the next `<|POINT_PATCH|>`; the lookbehind
# keeps the payload's last decimal (`0.16<|POINT_PATCH|>`) out.
BOX3D_ID_RE = re.compile(r"(?<![\d.])([0-9]+) ?(?=<\|POINT_PATCH\|>)")
ID_FIRST_RE = re.compile(f"([0-9]+) ?{re.escape('<|POINT_PATCH|>')}")

GROUNDING_TOKENS = [
    "<|POINT_PATCH|>", "<|POINT_SUBPATCH|>", "<|POINT_LOC|>", "<|SEG_MASK|>", "<|CENTER_PATCH|>",
    "<|CORRESPONDING_PATCH|>",
]
"""The placeholder tokens a grounding element renders its coordinates as.

`<|CORRESPONDING_PATCH|>` is no longer used, but keeps its place in the vocabulary."""

GROUNDING_TOKEN_RE = re.compile("|".join(re.escape(t) for t in GROUNDING_TOKENS))


GROUNDING_TAG_RE = re.compile(
    r'<(tracks|bboxes|box3d) coords="([^"]+)">(.*?)</(tracks|bboxes|seg|point|box3d)>', re.DOTALL
)

# `seg`, whose label + closing tag are OPTIONAL, the same as `points`
SEG_TAG_RE = re.compile(r'<(seg) coords="([^"]+)"(?:/>|>(?:([^<]*)</seg>)?)')

# `points`, whose label + closing tag are OPTIONAL: MVP-struct and surface-normal `_ps` answers have
# neither. Split out of GROUNDING_TAG_RE for the same reason points3d is, and `</points?>` keeps the
# singular closing tag the old alternation accepted. `trace` is an ordered list (`format_as="trace"`).
POINTS_TAG_RE = re.compile(
    r'<(points|trace) coords="([^"]+)"(?:/>|>(?:([^<]*)</(?:points?|trace)>)?)')
# a list cut off before its closing quote; the empty group stands in for the label
UNCLOSED_POINTS_TAG_RE = re.compile(r'<(points|trace) coords="([^"]+)$()')

# 3d points, whose label + closing tag are OPTIONAL (a label-less point_to_depth answer has neither).
# Kept separate from GROUNDING_TAG_RE so making the closing tag optional can't change how the other
# tags are matched. A label never contains '<'.
POINTS3D_TAG_RE = re.compile(r'<(points3d) coords="([^"]+)"(?:/>|>(?:([^<]*)</points3d>)?)')

# Surface-normal points, same optional label/closing-tag shape as points3d. WITHOUT this the decode
# path drops a generated <pointsn> tag as plain text and parse reads 0.0 forever, which looks
# exactly like "the model is bad" rather than a decoding bug.
POINTSN_TAG_RE = re.compile(r'<(pointsn) coords="([^"]+)"(?:/>|>(?:([^<]*)</pointsn>)?)')
# DECODE ONLY: the pre-flag payload, id already stripped -- the abstention keyword or three floats.
# Kept so checkpoints trained before the flag still decode; nothing renders this shape any more.
POINT_SN_RE = re.compile(
    r'^\s*(not_attainable|(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?))')

#: `normal_format="flag"` payload: a `1` (confident) or `2` (low confidence) then three components,
#: or a bare `0`. Needs its OWN pattern -- POINT_SN_RE would read `1 nx ny` as the vector and shift
#: every component, parsing cleanly and scoring garbage. group(1) = the 0 flag, group(2) = 1|2.
POINT_SN_FLAG_RE = re.compile(
    r'^\s*(?:(0)(?!\S)|([12])\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?))')

# A box3d point block, anchor or center, and the measurability flag after a `box3d_format="flag"` anchor.
BOX3D_BLOCK_RE = re.compile(r"(<\|POINT_PATCH\|>|<\|CENTER_PATCH\|>)<\|POINT_SUBPATCH\|><\|POINT_LOC\|>")
BOX3D_FLAG_RE = re.compile(r"^\s*([01])(?![\d.])")

# per-point payload follows POINT_SN_FLAG_RE: `1 dx dy dz`, or `0` if static
DOPOINTS_TAG_RE = re.compile(r'<(dopoints) coords="([^"]+)">(?:([^<]*)</dopoints>)?')

# One 3d point's measurability flag + distance, as emitted after the point's id: `1 {dist}` or `0`.
POINT_3D_DIST_RE = re.compile(r'^\s*(?:1\s+(\d+(?:\.\d+)?)|0(?![\d.]))')


@lru_cache(maxsize=None)
def _text_grounding(dist_scale, sort_order="xy"):
    """molmo2 text renderer, reused for input points in a question, which are plain text (no patch
    tokens). Same html-v2 format as the molmo2 model so both stay consistent.

    ``sort_order="given"`` keeps the caller's order instead of re-sorting by xy -- see
    :func:`patch_order_for_input_points`."""
    from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
    return GroundingPreprocessor.build("html-v2", dist_scale=dist_scale, sort_order=sort_order)


def box_to_mask(box, w, h):
    """
    Soft occupancy mask for an axis-aligned box.

    Args:
        box: (x0, y0, x1, y1) in normalized [0, 1] coordinates.
        w:   number of grid columns (x direction).
        h:   number of grid rows (y direction).

    Returns:
        (h, w) float array; mask[j, i] = fraction of cell (col i, row j)
        covered by the box, in [0, 1].

    Degenerate boxes are handled "safely": a box with zero width (x0 == x1) or zero height
    (y0 == y1) is a line, so the axis with zero extent is filled along the single row/column
    its line falls in (giving that line non-zero values) while the other axis keeps its
    fractional coverage. A zero-area box (a single point, x0 == x1 and y0 == y1) returns a mask
    with 1 at the single cell that contains the point.
    """
    x0, y0, x1, y1 = box
    x0, x1 = min(x0, x1), max(x0, x1)   # normalize ordering
    y0, y1 = min(y0, y1), max(y0, y1)

    x_edges = np.linspace(0, 1, w + 1)  # cell boundaries, length w+1
    y_edges = np.linspace(0, 1, h + 1)

    def _axis_frac(lo, hi, edges, n):
        if lo == hi:
            # Zero extent along this axis: fill the single cell its line falls in. Points on an
            # interior boundary go to the cell on the right; the ends clamp to [0, n-1].
            idx = int(np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, n - 1))
            frac = np.zeros(n)
            frac[idx] = 1.0
            return frac
        # per-cell overlap length, scaled to a fraction of the cell
        return np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) * n

    x_frac = _axis_frac(x0, x1, x_edges, w)
    y_frac = _axis_frac(y0, y1, y_edges, h)

    mask = y_frac[:, None] * x_frac[None, :]   # outer product
    return np.clip(mask, 0, 1)


def box3d_corners(center, size, rotation) -> np.ndarray:
    """8 corners of a 3D box: ``center + R @ (±hx, ±hy, ±hz)``.

    center: (X, Y, Z); size: (W, H, L); rotation: 3x3 mapping object -> camera (row-major).
    Uses the Omni3D cuboid convention where the object-local axes are X=length, Y=height,
    Z=width, so the half-extents are ``(L/2, H/2, W/2)`` (matching ``Box3D.half_extents`` and
    ``viz_lib._project_box3d``). Returns an (8, 3) array in the same frame as ``center``.
    """
    W, H, L = (float(v) for v in size)
    half = np.array([L / 2.0, H / 2.0, W / 2.0])           # object (x, y, z) half-extents
    signs = np.array([[sx, sy, sz]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    local = signs * half                                   # (8, 3)
    R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return np.asarray(center, dtype=np.float64)[None, :] + local @ R.T


def _random_rotation(rng) -> np.ndarray:
    """A uniform-ish random proper rotation matrix (det +1) via QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))            # fix signs so the mapping is well-defined
    if np.linalg.det(q) < 0:               # ensure a proper rotation, not a reflection
        q[:, 0] = -q[:, 0]
    return q


def get_box_text(box):
    R_canon, dims_canon = Boxes3dCodec._canonicalize_rotation(np.asarray(box.rotation), box.size)
    rot6d = Boxes3dCodec._matrix_to_rotation_6d(R_canon)
    txt = []
    txt.append(Boxes3dCodec._format_z_log(box.center[-1]))
    txt += [f"{float(v):.2f}" for v in dims_canon]
    txt += [f"{float(v):.2f}" for v in rot6d]
    return " ".join(txt)


def random_box3d_text(rng=None, z_range=(0.1, 100.0), dim_range=(0.01, 20.0)) -> str:
    """Random, plausible ``logZ W H L r1..r6`` box parameters as text — the depth/size/rotation
    part of a box3d, in the exact token format a real box uses, for the zero-loss "random"
    point-as-box3d mode.

    Depth is log-uniform in ``z_range`` (meters), dims are uniform in ``dim_range`` (meters), and
    the rotation is a random SO(3) matrix; all are pushed through the same canonicalization +
    rotation_6d encoding as a real box, so the result is on-manifold (indistinguishable from a real
    box's params). Returns 10 space-joined tokens with no leading/trailing space.
    """
    rng = np.random if rng is None else rng
    z = float(np.exp(rng.uniform(np.log(z_range[0]), np.log(z_range[1]))))   # log-uniform depth
    dims = rng.uniform(dim_range[0], dim_range[1], size=3)                    # (W, H, L)
    R_canon, dims_canon = Boxes3dCodec._canonicalize_rotation(_random_rotation(rng), dims)
    rot6d = Boxes3dCodec._matrix_to_rotation_6d(R_canon)
    tokens = [Boxes3dCodec._format_z_log(z)]
    tokens += [f"{float(v):.2f}" for v in dims_canon]
    tokens += [f"{float(v):.2f}" for v in rot6d]
    return " ".join(tokens)


class PointLabel(IntEnum):
    stop_pointing = 0  # patch that signals to stop pointing
    patch = 1  # "ordinary" patch that is supervised through a ground truth patch token id
    center_patch = 2  # patch that is 3D box center point prediction
    region_for_mask = 3  # patch for a segmentation masks, supervised through a region of valid area
    region = 4

    @classmethod
    def is_region(cls, labels) -> bool:
        """True for segmentation region rows (not ordinary point patches)."""
        return (labels == cls.region_for_mask) | (labels == cls.region)


class PredictPov(StrEnum):
    after = "after"
    before = "before"
    never = "never"


@dataclasses.dataclass
class Molmo3GroundingPreprocessor(BaseConfig):
    include_point_number: str = "no_space"
    sort_points: str = "sequence"
    patch_location: int = 0
    segmentation_threshld: float = 0.5
    segmentation_min_component: float = 0.0
    """Drop mask components smaller than this fraction of the mask's largest component.
    
    This doesn't effect metrics, but a small threshold of 0.01-0.02 can make the 
    masks visually nicer.
    """
    zero_entities_as_empty_list: bool = False
    predict_fov_with_box3d: PredictPov = PredictPov.never
    dist_scale: str = "m"  # 3d distance encoding: raw metres (%.2f); "log"=log1p(dist*100), "cm"=int cm

    input_points_as_patches: bool = True
    """Render inputs points with grounding tokens instead of text digits"""

    sort_input_points: str = "xy"
    """How to sort input points if input_points_as_patches=False"""

    input_points_eop: bool = True
    """End an input point list with the trailing `<|POINT_PATCH|>` matching the output points."""

    segmentation_sort: str = "mask"
    """How to order multiple segmentation masks.

    ``mask``   By where the mask starts in the token axis.
    ``patch``  By the anchor patch first, so the anchors the model emits run in order.
    """

    segmentation_region_loss: bool = True

    parse_unclosed_points: bool = False
    """Also decode a `<points>` list that never closed (cut off at the generation cap), for diagnostics"""

    segmentation_stop_unweighted: bool = False
    """Give a `<seg>` answer's stop row an absolute weight (-1 in col 3) that skips the token
    loss weights, as the unweighted region loss on its anchor rows does; see
    `molmo3.point_row_weights`"""

    use_segmentation_label: bool = True
    """Render the label in `<seg>` answers like pointing does, instead of the literal `None`."""

    normal_format: str = "flag"
    """How a `<pointsn>` payload carries attainability.

    ``flag``     ``{patch}{id} 1 nx ny nz`` or ``{patch}{id} 0`` -- Points3D's shape, and the only
                 form rendered. Attainability is its own token, so the three numbers are
                 independently maskable (what a filler-normal leg needs).
    ``keyword``  ``{patch}{id} nx ny nz`` or ``{patch}{id} not_attainable`` -- DECODE ONLY, for
                 checkpoints trained before the flag. Rendering is refused: the decision and the
                 value share one slot, so neither can be masked without the other.

    Read from the checkpoint's config, so an old checkpoint decodes with the pattern it emits.
    """

    self_closing_tags: bool = False
    """Close a label-less points/points3d/pointsn/seg tag with `/>`; otherwise it ends at `">` with no
    closing tag"""

    box3d_format: str = "plain"
    """How a `<box3d>` box with an anchor point carries measurability.

    ``plain``  ``{anchor}{center}{box}`` for every box.
    ``flag``   ``{anchor}1 {center}{box}``, or ``{anchor}0 `` for an unmeasurable object, which has
               no center or box. The direct (anchor-less) format and `<tracks>` stay ``plain``.
    """

    @property
    def _seg_stop_weight(self) -> int:
        return -1 if self.segmentation_stop_unweighted else 1

    @classmethod
    def update_legacy_settings(cls, config: DictConfig) -> DictConfig:
        for k in ["combined_location_vit_patch", "segmentation_text", "end_of_points_class", "point_with_null_mode", "box3d", "use_segmentation_patches"]:
            if k in config:
                del config[k]
        if "input_points_eop" not in config:
            config.input_points_eop = False  # predates the flag, so it trained without it
        if "input_points_as_patches" not in config:
            config.input_points_as_patches = False
        if "use_segmentation_label" not in config:
            config.use_segmentation_label = False
        # Answer points anchored to the input points they echo were removed; releases trained without
        assert "chain_rotate" not in config, "corresponding points are no longer supported"
        assert config.pop("corresponding_points", "none") == "none", \
            "corresponding points are no longer supported"
        return config

    def _sort_order(self, point_target_ids) -> List[int]:
        """The order to emit points in"""
        if self.sort_points == "sequence":
            return sorted(range(len(point_target_ids)), key=lambda i: list(point_target_ids[i]))
        elif self.sort_points == "random":
            # we shouldn't generally be using the global RNG, but we only use this mode for ablations anyway
            return list(np.random.permutation(len(point_target_ids)))
        raise NotImplementedError(self.sort_points)

    @staticmethod
    def _point_label_column(n) -> np.ndarray[int]:
        """A `PointLabel.patch` label column for `n` points"""
        return np.full([n, 1], PointLabel.patch)

    def _ids_to_tokens(self, points):
        """One token triple per point"""
        return ["<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"] * len(points)

    def get_coord_string(self, points, tracking_ids=None) -> str:
        point_strs = self._ids_to_tokens(points)
        return self.join_coordinates(point_strs, tracking_ids)

    def _place_ids(self, point_strs, tracking_ids=None, has_suffixes=False):
        """Per-point text with its id placed per `include_point_number`, plus the point separator.

        Shared by `join_coordinates` and the 3d segment path so the placement rules live in one place.
        """
        count = len(point_strs)
        if tracking_ids is None:
            example_ids = range(1, count + 1)
        else:
            assert len(tracking_ids) == count
            example_ids = tracking_ids

        sep = ""
        if self.include_point_number in ["no_space", "True"]:
            parts = [str(i) + point_str for i, point_str in zip(example_ids, point_strs)]
            sep = " " if has_suffixes else ""
        elif self.include_point_number in ["no_space_id_last"]:
            parts = [point_str + str(i) for i, point_str in zip(example_ids, point_strs)]
        elif self.include_point_number in ["space_id_last"]:
            parts = [point_str + " " + str(i) for i, point_str in zip(example_ids, point_strs)]
        elif self.include_point_number == "with_space":
            parts = ["  " + str(i) + point_str for i, point_str in zip(example_ids, point_strs)]
        else:
            raise NotImplementedError(self.include_point_number)
        return parts, sep

    def _id_affixes(self, example_id) -> Tuple[str, str]:
        """An entity's id text as (before, after), per `include_point_number`.

        `_place_ids` applies the same rules to a point string; this exposes them for renderings
        whose entity is not a single string -- a box3d track's payload is several segments with
        their own supervision flags, so the id has to be placed around them, not inside.
        """
        mode = self.include_point_number
        if mode in ["no_space", "True"]:
            return str(example_id), ""
        elif mode == "no_space_id_last":
            return "", str(example_id)
        elif mode == "space_id_last":
            return "", " " + str(example_id)
        elif mode == "with_space":
            return "  " + str(example_id), ""
        raise NotImplementedError(mode)

    def join_coordinates(self, point_strs, tracking_ids=None, suffixes=None) -> str:
        """Join per-point strings, placing each point's id per `include_point_number`.

        `suffixes` appends per-point text AFTER the id (used by the 3d path for the measurability flag
        and distance).
        """
        count = len(point_strs)
        if suffixes is None:
            suffixes = [""] * count
        else:
            assert len(suffixes) == count
        parts, sep = self._place_ids(point_strs, tracking_ids, has_suffixes=any(suffixes))
        return sep.join(part + suffix for part, suffix in zip(parts, suffixes))

    def coord_segments_3d(self, points, dists) -> List[Tuple[str, bool]]:
        """`get_coord_string_3d` as (text, is_masked) pieces; that method joins these, so the two can
        never drift.

        Only the distance VALUE is maskable. The `1`/`0` measurability flag is real supervision, so an
        unmeasurable point -- which ends at the flag -- contributes no masked piece at all.
        """
        assert len(dists) == len(points)
        parts, sep = self._place_ids(self._ids_to_tokens(points), has_suffixes=True)
        segments = []
        for n, (part, dist) in enumerate(zip(parts, dists)):
            measurable = float(dist) >= 0
            head = ("" if n == 0 else sep) + part + (" 1" if measurable else " 0")
            segments.append((head, False))
            if measurable:
                segments.append((f" {self._encode_dist(dist)}", True))
        return segments

    def get_coord_string_3d(self, points, dists) -> str:
        """Like get_coord_string but appends each point's measurability flag and distance as text:
        `1 {dist}` when the distance is measurable, `0` (no distance) when it is not."""
        return "".join(text for text, _ in self.coord_segments_3d(points, dists))

    def coord_segments_normal(self, points, normals, flags=None, supervise=None) -> List[Tuple[str, bool]]:
        """`get_coord_string_normal` as (text, is_masked) pieces; that method joins these, so the
        two can never drift -- the same discipline as `coord_segments_3d`/`get_coord_string_3d`.

        Only the normal COMPONENTS are maskable. An unattainable point ends at its `0` flag and
        contributes no maskable piece, exactly as an unmeasurable distance does. `flags` (per
        point, 1 or 2; None = all 1) picks the attainable token.
        `supervise` (per point) leaves a supervised point's components unmaskable.

        The payload never goes through `_encode_dist`: a normal component is not a distance, and
        `dist_scale="log"` applied to one parses fine and scores garbage.
        """
        assert len(normals) == len(points), (len(normals), len(points))
        flags = [1] * len(points) if flags is None else list(flags)
        assert len(flags) == len(points), (len(flags), len(points))
        if self.normal_format != "flag":
            # `keyword` decodes but never renders -- see `normal_format`. Rendering it would put
            # attainability back in the value's slot, where masking deletes the abstention target.
            raise ValueError(
                f"cannot render normal_format={self.normal_format!r}; only 'flag' is emitted")
        parts, sep = self._place_ids(self._ids_to_tokens(points), has_suffixes=True)
        segments = []
        for n, (part, nrm, flag) in enumerate(zip(parts, normals, flags)):
            attainable = not (nrm is None or any(c is None for c in nrm))
            if attainable and int(flag) not in (1, 2):
                raise ValueError(f"normal flag must be 1 or 2, got {flag!r}")
            head = ("" if n == 0 else sep) + part
            segments.append((head + (f" {int(flag)}" if attainable else " 0"), False))
            if attainable:
                maskable = supervise is None or not supervise[n]
                segments.append((" " + " ".join(f"{float(c):0.4f}" for c in nrm), maskable))
        return segments

    def get_coord_string_normal(self, points, normals, flags=None) -> str:
        """Per point `{patch block}{id} 1|2 nx ny nz`, or `{id} 0` when unattainable, joined from
        :meth:`coord_segments_normal`."""
        return "".join(text for text, _ in self.coord_segments_normal(points, normals, flags))

    def coord_segments_motion(self, points, motions) -> List[Tuple[str, bool]]:
        """Per point `{id} 1 dx dy dz` at 2 decimals (hand-drawn arrow precision), or `{id} 0`."""
        assert len(motions) == len(points), (len(motions), len(points))
        parts, sep = self._place_ids(self._ids_to_tokens(points), has_suffixes=True)
        segments = []
        for n, (part, mv) in enumerate(zip(parts, motions)):
            moves = not (mv is None or any(c is None for c in mv))
            head = ("" if n == 0 else sep) + part
            segments.append((head + (" 1" if moves else " 0"), False))
            if moves:
                # `+ 0.0` turns -0.0 into 0.0, so no "-0.00"
                segments.append((" " + " ".join(f"{round(float(c), 2) + 0.0:0.2f}" for c in mv), True))
        return segments

    def _encode_dist(self, dist) -> str:
        """Encode one metric distance to text. A negative (unmeasurable) distance is never encoded --
        it renders as the `0` flag instead."""
        dist = float(dist)
        if self.dist_scale == "log":
            return "%.2f" % float(np.log1p(dist * 100))
        elif self.dist_scale == "cm":
            return "%03d" % round(dist * 100)
        elif self.dist_scale == "m":
            return "%.2f" % dist
        raise NotImplementedError(self.dist_scale)

    def _decode_dist(self, dist):
        """Inverse of _encode_dist. `None` (the `0` flag, no distance emitted) -> the negative
        unmeasurable sentinel."""
        if dist is None:
            return -1.0
        dist = float(dist)
        if self.dist_scale == "log":
            return float(np.expm1(dist) / 100)
        elif self.dist_scale == "cm":
            return dist / 100
        return dist

    def _point_string_parts(self, label, prefix) -> Tuple[str, str]:
        """The tag text around a coord string, so a segment path can wrap its own pieces."""
        # A label-less answer drops the label and the closing tag, self-closing under
        # `self_closing_tags`; otherwise `{label}` renders the literal `None` and the model is trained
        # to emit it. `points` is here for MVP-struct and surface-normal `_ps`.
        if label is None and prefix in ("points3d", "pointsn", "points", "seg", "trace"):
            return f'<{prefix} coords=\"', '\"/>' if self.self_closing_tags else '\">'
        return f'<{prefix} coords=\"', f'\">{label}</{prefix}>'

    def _seg_label(self, grounding):
        # Legacy configs were trained on the literal `None`
        if not self.use_segmentation_label:
            return "None"
        return grounding.label or None

    def get_point_string(self, point_str, label, prefix):
        start, end = self._point_string_parts(label, prefix)
        return start + point_str + end

    @staticmethod
    def _masked_segments(segments, point_labels) -> TokenizedVisionData:
        """`(text, is_supervised)` segments as text the preprocessor tokenizes, masking the
        unsupervised ones."""
        return TokenizedVisionData(
            MaskedText([(text, not is_supervised) for text, is_supervised in segments]),
            other_data=dict(point_labels=point_labels))

    def build_pointing_targets(self, coordinates, mm_data, is_video):
        """Build target (patch, subpatch, location) ids for `coordinates`"""
        if is_video:
            return build_pointing_targets_video(coordinates, mm_data, self.patch_location)
        return build_pointing_targets_multi_image(coordinates, mm_data, self.patch_location)

    def _given_points_as_patches(self, grounding, mm_data):
        """A GIVEN point list as the token triple an ANSWER point uses (`input_points_as_patches`).

        The weight column is 0 rather than the answer's 1. `loss_masks` already zeroes a prompt token's
        contribution to the patch/subpatch/loc losses, so this is the second of two independent guards
        against training the model to emit its own question.

        Under `input_points_eop` the list also ends with the answer's trailing `<|POINT_PATCH|>`, so
        the question and the answer are the same format.
        """
        target_ids = self.build_pointing_targets(
            normalize_coordinates(grounding, mm_data).coordinates, mm_data, False)
        target_ids = np.asarray(target_ids)[self._sort_order(target_ids)]
        target_ids = np.concatenate([
            target_ids,
            np.zeros([len(target_ids), 1], dtype=target_ids.dtype),
            np.full([len(target_ids), 1], int(PointLabel.patch)),
        ], axis=1)
        # A question has no label, and the text form it replaces emits a bare `<points coords="...">`;
        # the two have to stay interchangeable.
        coord_str = self.get_coord_string(target_ids)
        if self.input_points_eop:
            coord_str += "<|POINT_PATCH|>"
            target_ids = np.insert(
                target_ids, len(target_ids),
                [0, -1, -1, 0, PointLabel.stop_pointing], axis=0)
        return TokenizedVisionData(
            self.get_point_string(coord_str, grounding.label or None, "points"),
            other_data=dict(point_labels=self._add_rotate_by(target_ids).astype(np.int64)))

    @staticmethod
    def _add_rotate_by(point_labels):
        """Insert the ``rotate_by`` column (col 4, before the label) into a 5-col ``point_labels``
        array ``[patch_id, subpatch, loc, weight, label]`` -> 6-col
        ``[patch_id, subpatch, loc, weight, rotate_by, label]``.

        ``rotate_by[i]`` is the patch id (col 0) of the most recent earlier row whose label is not
        ``PointLabel.center_patch`` — i.e. the rotary source row ``i``'s query should be rotated by,
        skipping jitter (``center_patch``) points — or 0 if there is none. Computed per example, so
        there is no cross-example leakage and multiple consecutive jitters are skipped.
        """
        point_labels = np.asarray(point_labels)
        rotate_by = np.zeros([len(point_labels), 1], dtype=point_labels.dtype)
        last_source = 0
        for i in range(len(point_labels)):
            rotate_by[i, 0] = last_source
            if point_labels[i, -1] != PointLabel.center_patch:
                last_source = point_labels[i, 0]
        return np.concatenate([point_labels[:, :4], rotate_by, point_labels[:, 4:]], axis=1)

    def random_fov(self, image_size):
        return np.random.uniform(20.0, 140.0, size=(2,))

    def _sample_jitter_point(self, box, center: Tuple[float, float], image_size: Tuple[int, int],
                             rng, sigma_frac, mask_sigma_frac=0.20) -> Tuple[float, float]:
        """Sample a 2D initial initial for `box`"""
        w, h = image_size
        if box.mask_2d is not None and box.bbox_2d is not None:
            mask = ann_to_mask(box.mask_2d, size=(w, h)).astype(bool)
            if mask is not None and mask.shape == (h, w):
                x1, y1, x2, y2 = box.bbox_2d
                xi1, yi1 = max(0, int(np.floor(x1 * w))), max(0, int(np.floor(y1 * h)))
                xi2, yi2 = min(w, int(np.ceil(x2 * w))), min(h, int(np.ceil(y2 * h)))
                region = np.zeros_like(mask)
                region[yi1:yi2, xi1:xi2] = mask[yi1:yi2, xi1:xi2]
                if region.sum() >= 9:
                    ys, xs = np.nonzero(region)
                    mx1, mx2 = int(xs.min()), int(xs.max()) + 1
                    my1, my2 = int(ys.min()), int(ys.max()) + 1
                    sigma_x = max(mask_sigma_frac * (mx2 - mx1), 1e-6)
                    sigma_y = max(mask_sigma_frac * (my2 - my1), 1e-6)
                    mu_x = (mx1 + mx2) / 2
                    mu_y = (my1 + my2) / 2
                    weights = np.exp(-0.5 * (((xs - mu_x) / sigma_x) ** 2 + ((ys - mu_y) / sigma_y) ** 2))
                    weights /= weights.sum()
                    idx = rng.choice(len(xs), p=weights)
                    return float(xs[idx]) / w, float(ys[idx]) / h
        return sample_box(box.bbox_2d, [center], rng, sigma_frac=sigma_frac)

    def uses_box3d_flag(self, include_initial_point=True, tag="box3d") -> bool:
        assert self.box3d_format in ("plain", "flag"), self.box3d_format
        return self.box3d_format == "flag" and include_initial_point and tag == "box3d"

    def _encode_box3(
        self, label, point_labels, box_texts,
        supervised_box, include_initial_point=True, supervise_prefix=True, fov=None,
        tracking_ids=None, tag="box3d", measurable=None
    ):
        """`measurable` is per box: True/False is a supervised flag, None a masked `1`."""
        # One (opener, numbers, closer) triple per camera. Split so `supervised_box` can mask the
        # fov VALUES while the tag itself still trains -- on the fake-points path they are
        # `random_fov` noise.
        fovs = [] if fov is None else ([tuple(fov)] if np.ndim(fov) == 1 else [tuple(f) for f in fov])
        cam = CameraIntrinsics(fovs).segments() if fovs else []
        if self.predict_fov_with_box3d == PredictPov.before:
            segments = []
            for opener, numbers, closer in cam:
                segments.append((opener, supervise_prefix))
                segments.append((numbers, supervised_box))
                segments.append((closer, supervise_prefix))
            segments.append((f' <{tag} coords="', True))
        else:
            segments = [(f'<{tag} coords="', supervise_prefix)]
        use_flag = self.uses_box3d_flag(include_initial_point, tag)
        for box_ix, box_text in enumerate(box_texts):
            # A track's id brackets the whole box, the way it brackets a point in the plain track
            # rendering -- the payload changes, the identity placement does not.
            before, after = ("", "")
            if tracking_ids is not None:
                before, after = self._id_affixes(tracking_ids[box_ix])
            if before:
                segments.append((before, True))
            # Note the token ids are supervised, but the location losses might not be
            if include_initial_point:
                segments.append(("<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>", True))
            is_measurable = True
            if use_flag:
                is_measurable = None if measurable is None else measurable[box_ix]
                segments.append(("0 " if is_measurable is False else "1 ", is_measurable is not None))
            if is_measurable is not False:
                segments.append(("<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>", True))
                segments.append((box_text + " ", supervised_box))
            if after:
                segments.append((after, True))
        segments.append(("<|POINT_PATCH|>" if include_initial_point else "<|CENTER_PATCH|>", True))

        segments.append((f'">{label}</{tag}>', True))
        if self.predict_fov_with_box3d == PredictPov.after:
            # The leading space separates the run from `</box3d>`; the tags themselves concatenate.
            for i, (opener, numbers, closer) in enumerate(cam):
                segments.append((" " + opener if i == 0 else opener, True))
                segments.append((numbers, supervised_box))
                segments.append((closer, True))
        return self._masked_segments(
            segments, self._add_rotate_by(point_labels).astype(np.int64))

    def __call__(self, grounding, mm_data, is_answer=True):
        out = self._encode(grounding, mm_data, is_answer)
        if not is_answer and isinstance(out, TokenizedVisionData) and out.other_data:
            # Point labels for input elements should have zero weight
            pl = out.other_data.get("point_labels")
            if pl is not None and pl.ndim == 2 and pl.shape[-1] == 6 and len(pl):
                assert not pl[:, 3].any(), \
                    f"a question's point rows must carry no loss, got weights {pl[:, 3].tolist()}"
        return out

    def _encode(self, grounding, mm_data, is_answer=True):
        weight = int(is_answer)
        if (not is_answer and isinstance(grounding, (Points, Points3D, PointsNormal))
                and not (self.input_points_as_patches and self.input_points_eop)):
            # special-cases input grounding elements, generally we prefer to avoid this and keep
            # input and output elements the same, but kept here for legacy models
            if self.input_points_as_patches:
                # `isinstance` first: only `Points` has `format_as`. Refusing rather than falling back
                # to text keeps an arm from quietly training on a question format it did not ask for.
                assert (isinstance(grounding, Points) and grounding.format_as is None
                        and len(grounding.coordinates) > 0), \
                    f"input_points_as_patches needs a non-empty plain 2d point list, got {grounding}"
                return self._given_points_as_patches(grounding, mm_data)
            if self.sort_input_points not in ("xy", "patch"):
                raise NotImplementedError(self.sort_input_points)
            order = (patch_order_for_input_points(grounding, mm_data, self.patch_location)
                     if self.sort_input_points == "patch" else None)
            if order is None:
                return _text_grounding(self.dist_scale)(grounding, mm_data)
            grounding = dataclasses.replace(
                grounding, coordinates=[grounding.coordinates[i] for i in order])
            return _text_grounding(self.dist_scale, "given")(grounding, mm_data)

        if isinstance(grounding, CameraParam):
            # Before `normalize_coordinates`, which reads `.scale`. `MaskedText` takes
            # `(text, is_masked)`, the inverse of `segments`.
            return TokenizedVisionData(
                MaskedText([(t, not sup) for t, sup in grounding.segments]))

        grounding = normalize_coordinates(grounding, mm_data)
        if isinstance(grounding, Points3D):
            if len(grounding.coordinates) == 0:
                if self.zero_entities_as_empty_list:
                    txt = self.get_point_string("<|POINT_PATCH|>", grounding.label, "points3d")
                    return TokenizedVisionData(txt, other_data=dict(
                        point_labels=self._add_rotate_by(np.array([[0, -1, -1, weight, PointLabel.stop_pointing]]))
                    ))
                else:
                    return "There are none."
            target_ids = self.build_pointing_targets(
                [(t, x, y) for (t, x, y, d) in grounding.coordinates], mm_data, False)
            dists = [d for (t, x, y, d) in grounding.coordinates]
            # Reorder the distances WITH the points so each distance stays with its own point.
            ix = self._sort_order(target_ids)
            target_ids = np.asarray(target_ids)[ix]
            dists = [dists[i] for i in ix]
            target_ids = np.concatenate([
                target_ids,
                np.full([len(target_ids), 1], weight),
                self._point_label_column(len(target_ids)),
            ], axis=1)
            segments = self.coord_segments_3d(target_ids, dists)
            target_ids = np.insert(target_ids, len(target_ids), [0, -1, -1, weight, int(PointLabel.stop_pointing)], axis=0)
            point_labels = self._add_rotate_by(np.array(target_ids))
            supervise_depth = getattr(grounding, "supervise_depth", True)
            if supervise_depth or not any(is_masked for _, is_masked in segments):
                # Nothing to mask, return fully supervised task in the 3D pointing format
                coord_str = "".join(text for text, _ in segments) + "<|POINT_PATCH|>"
                txt = self.get_point_string(coord_str, grounding.label, "points3d")
                return TokenizedVisionData(txt, other_data=dict(point_labels=point_labels))
            # Filler distances (2d pointing rendered as 3d_pointing): mask the distance VALUES so
            # they carry no loss, while the patch tokens and the measurability flag stay supervised
            prefix, suffix = self._point_string_parts(grounding.label, "points3d")
            return self._masked_segments(
                [(prefix, True)] + [(t, not m) for t, m in segments]
                + [("<|POINT_PATCH|>", True), (suffix, True)],
                point_labels)
        if isinstance(grounding, PointsNormal):
            # OUTPUT point+normal: xy as patch tokens, the normal as text in the SAME coords
            # attribute -- the Points3D branch above with a 3-vector payload instead of a scalar.
            # The attainability TARGET is always supervised -- it is a behaviour the model must
            # learn to emit, not a filler to mask. Under `normal_format="flag"` it is its own token,
            # so the numeric components alone can be masked (`supervise_normal=False`) for a leg
            # whose normals are fillers. Under the default `keyword` form the two share one slot and
            # masking is refused outright.
            if len(grounding.coordinates) == 0:
                if self.zero_entities_as_empty_list:
                    txt = self.get_point_string("<|POINT_PATCH|>", grounding.label, "pointsn")
                    return TokenizedVisionData(txt, other_data=dict(
                        point_labels=self._add_rotate_by(
                            np.array([[0, -1, -1, weight, PointLabel.stop_pointing]]))
                    ))
                else:
                    return "There are none."
            target_ids = self.build_pointing_targets(
                [(t, x, y) for (t, x, y, *_n) in grounding.coordinates], mm_data, False)
            normals = [None if any(c is None for c in n) else tuple(n)
                       for (_t, _x, _y, *n) in grounding.coordinates]
            # Reorder the normals WITH the points, exactly as the distances are above. A
            # sorted-points/unsorted-payloads mismatch parses and scores cleanly while pairing every
            # normal with the wrong point, so this is load-bearing for the grouped multi-point sets.
            flags = list(grounding.flags) if grounding.flags is not None else [1] * len(normals)
            ix = self._sort_order(target_ids)
            target_ids = np.asarray(target_ids)[ix]
            normals = [normals[i] for i in ix]
            flags = [flags[i] for i in ix]
            target_ids = np.concatenate([
                target_ids,
                np.full([len(target_ids), 1], weight),
                self._point_label_column(len(target_ids)),
            ], axis=1)
            supervise_normal = getattr(grounding, "supervise_normal", True)
            per_point = None
            if not isinstance(supervise_normal, bool):
                assert len(supervise_normal) == len(normals), (len(supervise_normal), len(normals))
                per_point = [bool(supervise_normal[i]) for i in ix]
            segments = self.coord_segments_normal(target_ids, normals, flags, per_point)
            target_ids = np.insert(
                target_ids, len(target_ids), [0, -1, -1, weight, int(PointLabel.stop_pointing)], axis=0)
            point_labels = self._add_rotate_by(np.array(target_ids))
            if (per_point is None and supervise_normal) or not any(is_masked for _, is_masked in segments):
                # Nothing to mask: all normals supervised, or every point ends at its flag.
                coord_str = "".join(text for text, _ in segments) + "<|POINT_PATCH|>"
                txt = self.get_point_string(coord_str, grounding.label, "pointsn")
                return TokenizedVisionData(
                    txt, other_data=dict(point_labels=point_labels))
            # Filler normals: the COMPONENTS carry no loss while the patch tokens and the
            # attainability flag stay supervised. `coord_segments_normal` has already refused any
            # format but `flag`, so masking cannot hit the shared-slot case.
            prefix, suffix = self._point_string_parts(grounding.label, "pointsn")
            return self._masked_segments(
                [(prefix, True)] + [(t, not m) for t, m in segments]
                + [("<|POINT_PATCH|>", True), (suffix, True)],
                point_labels)
        if isinstance(grounding, DoPoints):
            if len(grounding.coordinates) == 0:
                if self.zero_entities_as_empty_list:
                    txt = self.get_point_string("<|POINT_PATCH|>", grounding.label, "dopoints")
                    return TokenizedVisionData(txt, other_data=dict(
                        point_labels=self._add_rotate_by(
                            np.array([[0, -1, -1, weight, PointLabel.stop_pointing]]))
                    ))
                else:
                    return "There are none."
            target_ids = self.build_pointing_targets(
                [(t, x, y) for (t, x, y, *_m) in grounding.coordinates], mm_data, False)
            motions = [None if any(c is None for c in m) else tuple(m)
                       for (_t, _x, _y, *m) in grounding.coordinates]
            ix = self._sort_order(target_ids)
            target_ids = np.asarray(target_ids)[ix]
            motions = [motions[i] for i in ix]
            target_ids = np.concatenate([
                target_ids,
                np.full([len(target_ids), 1], weight),
                self._point_label_column(len(target_ids)),
            ], axis=1)
            segments = self.coord_segments_motion(target_ids, motions)
            target_ids = np.insert(
                target_ids, len(target_ids), [0, -1, -1, weight, int(PointLabel.stop_pointing)], axis=0)
            point_labels = self._add_rotate_by(np.array(target_ids))
            if grounding.supervise_motion or not any(is_masked for _, is_masked in segments):
                coord_str = "".join(text for text, _ in segments) + "<|POINT_PATCH|>"
                txt = self.get_point_string(coord_str, grounding.label, "dopoints")
                return TokenizedVisionData(txt, other_data=dict(point_labels=point_labels))
            prefix, suffix = self._point_string_parts(grounding.label, "dopoints")
            return self._masked_segments(
                [(prefix, True)] + [(t, not m) for t, m in segments]
                + [("<|POINT_PATCH|>", True), (suffix, True)],
                point_labels)
        if (isinstance(grounding, (VideoPoints, Points, VideoTracks))
                and grounding.format_as in (None, "trace")):
            # `VideoTracks` renders exactly like a point list except for the tag and the object id
            # each coordinate carries, so the two share everything below.
            is_tracks = isinstance(grounding, VideoTracks)
            tag = "tracks" if is_tracks else (grounding.format_as or "points")
            if len(grounding.coordinates) == 0:
                if self.zero_entities_as_empty_list:
                    txt = self.get_point_string("<|POINT_PATCH|>", grounding.label, tag)
                    return TokenizedVisionData(txt, other_data=dict(
                        point_labels=self._add_rotate_by(np.array([[0, -1, -1, weight, PointLabel.stop_pointing]]))
                    ))
                else:
                    return "There are none."
            if is_tracks:
                # The patch lookup does not take an object id; strip it for the lookup and reorder
                # it alongside so every point keeps its own id.
                obj_ids = [int(c[1]) for c in grounding.coordinates]
                coordinates = [(c[0],) + tuple(c[2:]) for c in grounding.coordinates]
                is_video = True
            else:
                obj_ids = None
                coordinates = grounding.coordinates
                is_video = isinstance(grounding, VideoPoints)
            target_ids = self.build_pointing_targets(coordinates, mm_data, is_video)
            # A QUESTION reaches here too (`input_points_as_patches` + `input_points_eop`): same
            # tokens, but weight 0 so it carries no loss.
            ix = (list(range(len(target_ids))) if getattr(grounding, "ordered", False)
                  else self._sort_order(target_ids))
            target_ids = np.asarray(target_ids)[ix]
            if obj_ids is not None:
                obj_ids = [obj_ids[i] for i in ix]
            # append weight (col 3) and label (col 4) columns
            target_ids = np.concatenate([
                target_ids,
                np.full([len(target_ids), 1], weight),
                self._point_label_column(len(target_ids)),
            ], axis=1)
            coord_str = self.get_coord_string(target_ids, obj_ids)
            coord_str += "<|POINT_PATCH|>"
            target_ids = np.insert(target_ids, len(target_ids),
                                   [0, -1, -1, weight, int(PointLabel.stop_pointing)], axis=0)
            txt = self.get_point_string(coord_str, grounding.label, tag)
            return TokenizedVisionData(txt, other_data=dict(point_labels=self._add_rotate_by(np.array(target_ids))))

        elif (isinstance(grounding, (VideoPoints, Points, VideoTracks))
              and grounding.format_as == "box3d"):
            assert weight > 0, "Fake 3D boxes cannot be inputs"
            # A track renders as the plain track does -- same tag, same per-entity id, same stop
            # token -- with each point's block replaced by that entity's whole box.
            is_tracks = isinstance(grounding, VideoTracks)
            tag = "tracks" if is_tracks else "box3d"
            if is_tracks:
                obj_ids = [int(c[1]) for c in grounding.coordinates]
                coordinates = [(c[0],) + tuple(c[2:]) for c in grounding.coordinates]
                is_video = True
            else:
                obj_ids = None
                coordinates = grounding.coordinates
                is_video = isinstance(grounding, VideoPoints)
            boxes = coordinates
            measurable = getattr(grounding, "measurable", None) if self.uses_box3d_flag(tag=tag) else None
            if measurable is not None:
                assert len(measurable) == len(coordinates)
            if len(boxes) == 0 and not self.zero_entities_as_empty_list:
                return "There are none."
            if len(boxes) == 0:
                point_labels = np.array([[0, -1, -1, 1, PointLabel.stop_pointing]])
                n = 0
                obj_ids = None
            else:
                # slot 1 = the real point (patch, supervised); slot 2 = a jittered copy (pseudo, no loss)
                target_ids = self.build_pointing_targets(coordinates, mm_data, is_video)
                order = sorted(range(len(target_ids)), key=lambda x: target_ids[x])
                real_ids = np.array([target_ids[i] for i in order])
                coords = np.array(coordinates, dtype=np.float64)
                coords[:, -2:] = np.clip(coords[:, -2:] + np.random.normal(scale=0.02, size=(len(coords), 2)), 0, 1)

                jitter_ids = self.build_pointing_targets(coords, mm_data, is_video)
                jitter_ids = np.array([jitter_ids[i] for i in order])
                # the id follows its own box through the patch-order sort, as it does for a track
                if obj_ids is not None:
                    obj_ids = [obj_ids[i] for i in order]
                if measurable is not None:
                    measurable = [bool(measurable[i]) for i in order]

                n = len(real_ids)
                real_point_ids = np.concatenate([real_ids, np.full([n, 1], 1), np.full([n, 1], int(PointLabel.patch))], axis=1)
                pseudo_center_ids = np.concatenate([jitter_ids, np.full([n, 1], 0), np.full([n, 1], int(PointLabel.center_patch))], axis=1)
                point_labels = np.stack([real_point_ids, pseudo_center_ids], axis=1).reshape(2 * n, 5)
                if measurable is not None:
                    # an unmeasurable box emits no center
                    keep = np.stack([np.ones(n, dtype=bool), np.array(measurable)], axis=1).reshape(2 * n)
                    point_labels = point_labels[keep]
                point_labels = np.concatenate([point_labels, [[0, -1, -1, 1, int(PointLabel.stop_pointing)]]], axis=0)

            if self.predict_fov_with_box3d != PredictPov.never:
                fov = getattr(grounding, "fov", None)
                if fov is None and len(mm_data) == 1:
                    fov = self.random_fov(mm_data[0]["image_size"])
                elif fov is None:
                    # one camera per image, in image order
                    fov = [self.random_fov(d["image_size"]) for d in mm_data]
            else:
                fov = None
            return self._encode_box3(
                grounding.label, point_labels,
                box_texts=[random_box3d_text() for _ in range(n)],
                supervised_box=False, fov=fov, tracking_ids=obj_ids, tag=tag, measurable=measurable
            )

        elif isinstance(grounding, BoundingBoxes3D):
            boxes = grounding.coordinates
            if len(boxes) == 0 and not self.zero_entities_as_empty_list:
                return "There are none."

            # A single mm input carrying timestamps is a video: boxes name their frame by
            # `time` rather than by an index into `mm_data`.
            is_video = len(mm_data) == 1 and "timestamps" in mm_data[0]
            if is_video and any(box.time is None for box in boxes):
                raise ValueError(
                    "BoundingBoxes3D on a video needs Box3D.time on every box to pick its frame")

            if self.predict_fov_with_box3d != PredictPov.never and grounding.image_fovs is not None:
                # one camera per image, in image order
                assert len(grounding.image_fovs) == len(mm_data)
                fov = [tuple(f) for f in grounding.image_fovs]
            elif self.predict_fov_with_box3d != PredictPov.never and grounding.K is not None \
                    and not np.allclose(grounding.K, np.eye(3)):
                # parsed model answers carry no K or an identity K, so no FOV
                assert len(mm_data) == 1
                w, h = mm_data[0]["image_size"]
                fov = grounding.get_fov(w, h)
            else:
                fov = None

            if grounding.format_as in ["from_jitter", "from_jitter_supervised"]:
                from_jitter = True
            else:
                from_jitter = False
                assert grounding.format_as is None
            K = np.asarray(grounding.K, dtype=np.float64)
            n = len(boxes)
            points = []
            for box in boxes:
                # K and image_size are in the same pixels by construction: images load at their
                # own resolution, and a video whose boxes carry K sets ImageFilesAsVideo.frame_size
                # to the resolution K was authored at.
                w, h = mm_data[box.mm_ix]["image_size"]
                x, y, z = box.center
                img_x = min(max((K[0, 0] * float(x) / z + K[0, 2]) / w, 0), 1.0)
                img_y = min(max((K[1, 1] * float(y) / z + K[1, 2]) / h, 0), 1.0)
                # Video targets are keyed by timestamp, images by their mm_data index.
                points.append((0, box.time, img_x, img_y) if is_video
                              else (box.mm_ix, img_x, img_y))

            if from_jitter:
                fully_supervised = grounding.format_as == "from_jitter_supervised"
                if fully_supervised:
                    jitter_w = weight
                else:
                    assert len(boxes) > 0, "Empty examples with from_jitter will have zero weight"
                    jitter_w = 0
                eop = [[0, -1, -1, jitter_w, int(PointLabel.stop_pointing)]]
                if len(boxes) == 0:
                    point_labels = np.array(eop)
                else:
                    jittered = []
                    for point, box in zip(points, boxes):
                        sigma_frac = 0.04 if fully_supervised else 0.07
                        if box.reference_point_2d is not None:
                            # A parsed prediction re-rendered as context keeps its own anchor
                            img_w, img_h = mm_data[box.mm_ix]["image_size"]
                            jitter_x = min(max(box.reference_point_2d[0] / img_w, 0), 1.0)
                            jitter_y = min(max(box.reference_point_2d[1] / img_h, 0), 1.0)
                        else:
                            jitter_x, jitter_y = self._sample_jitter_point(
                                box, point[-2:], mm_data[box.mm_ix]["image_size"], np.random, sigma_frac)
                        # The jittered anchor sits on the same frame as the box it belongs to.
                        jittered.append((0, box.time, jitter_x, jitter_y) if is_video
                                        else (box.mm_ix, jitter_x, jitter_y))
                    all_ids = self.build_pointing_targets(jittered + points, mm_data, is_video)
                    jitter_list, center_list = all_ids[:n], all_ids[n:]
                    order = sorted(range(n), key=lambda x: jitter_list[x])
                    boxes = [boxes[i] for i in order]
                    jitter_ids = np.array([jitter_list[i] for i in order])
                    center_ids = np.array([center_list[i] for i in order])
                    pseudo_point_ids = np.concatenate([jitter_ids, np.full([n, 1], jitter_w), np.full([n, 1], int(PointLabel.patch))], axis=1)
                    real_center_ids = np.concatenate([center_ids, np.full([n, 1], weight), np.full([n, 1], int(PointLabel.center_patch))], axis=1)
                    point_labels = np.stack([pseudo_point_ids, real_center_ids], axis=1).reshape(2 * n, 5)
                    point_labels = np.concatenate([point_labels, eop], axis=0)
                return self._encode_box3(
                    grounding.label, point_labels,
                    box_texts=[get_box_text(box) for box in boxes],
                    supervised_box=True, fov=fov,
                    supervise_prefix=fully_supervised,  # So deciding when to emit "There are none" is learned through pointing
                    measurable=[True] * len(boxes),
                )
            else:
                eop = [[0, -1, -1, 1, int(PointLabel.stop_pointing)]]
                if len(boxes) == 0:
                    point_labels = np.array(eop)
                else:
                    center_list = self.build_pointing_targets(points, mm_data, is_video)
                    order = sorted(range(n), key=lambda x: center_list[x])
                    boxes = [boxes[i] for i in order]
                    center_ids = np.array([center_list[i] for i in order])
                    point_labels = np.concatenate([center_ids, np.full([n, 1], weight), np.full([n, 1], int(PointLabel.patch))], axis=1)
                    point_labels = np.concatenate([point_labels, eop], axis=0)
                return self._encode_box3(
                    grounding.label, point_labels,
                    box_texts=[get_box_text(box) for box in boxes],
                    supervised_box=True, fov=fov,
                    include_initial_point=False
                )

        elif isinstance(grounding, Segmentation):
            assert weight != 0, "Segmentation can only be outputs"
            if len(grounding.masks) == 0:
                if self.zero_entities_as_empty_list:
                    txt = self.get_point_string("<|POINT_PATCH|>", self._seg_label(grounding), "seg")
                    stop_weight = self._seg_stop_weight
                    return TokenizedVisionData(txt, other_data=dict(
                        point_labels=self._add_rotate_by(np.array([[0, -1, -1, stop_weight, PointLabel.stop_pointing]]))
                    ))
                else:
                    return "There are none."
            return self._encode_segmentation(grounding, mm_data)

        else:
            raise NotImplementedError(type(grounding))

    def _masks_for_image(self, masks, mm_data, image_ix, annotation_image_size):
        """Per-image mask targets, in that image's own token space.

        Returns ``(labels, patch_regions, candidates)``: the ``[n, tokens, subpatch, loc]`` target,
        a ``[n, tokens]`` 0/1 region indicator, and the token each mask is anchored to.
        """
        data = mm_data[image_ix]
        if annotation_image_size:
            w, h = annotation_image_size
        else:
            w, h = data["image_size"]
        raw_masks = np.stack([ann_to_mask(mask, (w, h)) for mask in masks], 0)
        # Resize and reshape mask to match the prediction granularity
        # FIXME slightly better to instead resize the predictions to match the mask
        # and then compute the loss, which is what Sam3 does
        patch_h, patch_w, pooling, n_prefix_pooled = segmentation_grid(data)
        resized = functional.resize(
            torch.as_tensor(raw_masks, dtype=torch.float32),
            (patch_h*self.patch_location, patch_w*self.patch_location),
            InterpolationMode.BILINEAR,
            antialias=True,
        ).numpy()  # Note the labels are now floating points between 0 and 1

        out = einops.rearrange(resized, 'b (h hp) (w wp) -> b h w (hp wp)',
                               hp=self.patch_location, wp=self.patch_location)
        out = np.pad(
            out,
            [[0, 0], [0, -out.shape[1] % pooling], [0, -out.shape[2] % pooling], [0, 0]],
            constant_values=-1)
        out = einops.rearrange(out, 'b (h hp) (w wp) c -> b (h w) (hp wp) c',
                               wp=pooling, hp=pooling)

        out = np.pad(out, [[0, 0], [n_prefix_pooled, 0], [0, 0], [0, 0]], constant_values=-1)
        assert out.shape[1] == data["token_pooling"].shape[0]

        candidates_out, regions = [], []
        for mask in out:
            patch_scores = np.clip(mask, a_min=0, a_max=1).sum(-1).sum(-1)
            valid = (patch_scores == patch_scores.max())
            candidates = np.argwhere(valid)[:, 0]
            candidates_out.append(candidates[np.random.randint(0, len(candidates))])
            regions.append(np.astype(valid, np.int32))
        return out, regions, candidates_out

    def _encode_segmentation(self, grounding: Segmentation, mm_data):
        mm_ids = grounding.ids_or_zeros()
        if max(mm_ids) >= len(mm_data):
            raise ValueError(f"Segmentation names image {max(mm_ids)} but only "
                             f"{len(mm_data)} multi-modal input(s) were given")
        token_counts = [d["token_pooling"].shape[0] for d in mm_data]
        offsets = np.cumsum([0] + token_counts)
        total_tokens = int(offsets[-1])

        all_masks, all_regions, all_labels = [], [], []
        for image_ix in sorted(set(mm_ids)):
            # Build masks for all images for image `image_ix`
            take = [i for i, m in enumerate(mm_ids) if m == image_ix]
            local, regions, candidates = self._masks_for_image(
                [grounding.masks[i] for i in take], mm_data, image_ix,
                grounding.annotation_image_size)
            lo, hi = int(offsets[image_ix]), total_tokens - int(offsets[image_ix + 1])
            for j, cand in enumerate(candidates):
                # 0 = "the mask is not on this patch", so the other images are real negatives
                padded = np.pad(local[j], [[lo, hi], [0, 0], [0, 0]], constant_values=0)
                # ...except each image's global-group tokens, which have no location to predict.
                # `dynamic` has no global crop, so its prefix is empty and nothing is masked.
                for k in range(len(mm_data)):
                    n_prefix = segmentation_grid(mm_data[k])[3]
                    padded[int(offsets[k]):int(offsets[k]) + n_prefix] = -1
                all_masks.append(padded)
                if self.segmentation_region_loss:
                    all_regions.append(np.pad(regions[j], [lo, hi], constant_values=0))
                    all_labels.append([int(cand) + int(offsets[image_ix]), -1, -1, 1,
                                       PointLabel.region_for_mask])
                else:
                    all_labels.append([int(cand) + int(offsets[image_ix]), -1, -1, 1,
                                       PointLabel.region_for_mask])

        if len(all_masks) > 1:
            if self.segmentation_sort in ["patch", "patch_no_region"]:
                # Anchor patch first, so the anchor tokens the model emits run in order.
                order_key = [(label[0], int(np.argmax(m.reshape(-1))))
                             for label, m in zip(all_labels, all_masks)]
            elif self.segmentation_sort in ["mask", "mask_no_region"]:
                # Same criterion as the single-image path -- where the mask starts -- but measured
                # on the placed array, whose token axis already runs image by image. So this orders
                # by image and then by position within it, with no explicit image term.
                order_key = [(int(np.argmax(m.reshape(-1))),) for m in all_masks]
            else:
                raise NotImplementedError(self.segmentation_sort)
            ix = sorted(range(len(order_key)), key=order_key.__getitem__)
            all_masks = [all_masks[i] for i in ix]
            if len(all_regions):
                all_regions = [all_regions[i] for i in ix]
            all_labels = [all_labels[i] for i in ix]

        stop_weight = self._seg_stop_weight
        point_labels = all_labels + [[0, -1, -1, stop_weight, PointLabel.stop_pointing]]
        txt = "<|POINT_PATCH|><|SEG_MASK|>"*len(all_masks) + "<|POINT_PATCH|>"
        txt = self.get_point_string(txt, self._seg_label(grounding), "seg")
        other_data = dict(
            segmentation_labels=np.stack(all_masks, axis=0),
            point_labels=self._add_rotate_by(np.array(point_labels))
        )
        if len(all_regions):
            other_data["patch_regions"] = np.stack(all_regions, axis=0)
        return TokenizedVisionData(txt, other_data=other_data)

    def _decode_mask(self, score, meta):
        """One predicted mask, in `meta`'s image, back to a binary mask at that image's size."""
        patch_h, patch_w, pooling, _ = segmentation_grid(meta)
        mask = einops.rearrange(
            score, '(h w) (hp wp) c -> (h hp) (w wp) c',
            hp=pooling, wp=pooling,
            h=-(-patch_h // pooling), w=-(-patch_w // pooling))
        mask = mask[:patch_h, :patch_w]
        mask = einops.rearrange(
            mask, 'h w (hp wp) -> (h hp) (w wp)',
            hp=self.patch_location, wp=self.patch_location)
        w, h = meta["image_size"]
        resized = functional.resize(
            mask[None].float(), (h, w), InterpolationMode.BILINEAR, antialias=False)[0]
        return self._drop_small_components(
            (resized > self.segmentation_threshld).cpu().numpy())

    def _drop_small_components(self, mask: np.ndarray) -> np.ndarray:
        """Zero components below `segmentation_min_component` of the largest one."""
        if self.segmentation_min_component <= 0 or not mask.any():
            return mask
        from scipy.ndimage import label
        labelled, n = label(mask, structure=np.ones((3, 3), dtype=bool))
        if n <= 1:
            return mask
        sizes = np.bincount(labelled.ravel())[1:]
        keep = np.flatnonzero(sizes >= self.segmentation_min_component * sizes.max()) + 1
        if len(keep) == n:
            return mask
        return np.isin(labelled, keep)

    @staticmethod
    def _group_flagged_boxes(coord_str, coordinates, kept, unmeasurable):
        """`box3d_format="flag"` boxes as (center, anchor, params text); appends the anchors of
        unmeasurable boxes to `unmeasurable` as (frame_ref, x, y)."""
        coord_by_ix = dict(zip(kept, coordinates))
        blocks = list(BOX3D_BLOCK_RE.finditer(coord_str))
        decoded = []
        anchor_ix = None  # emitted index of the anchor waiting for its center
        for i, block in enumerate(blocks):
            text = coord_str[block.end():blocks[i + 1].start() if i + 1 < len(blocks) else len(coord_str)]
            if block.group(1) == "<|POINT_PATCH|>":
                anchor_ix = None
                flag = BOX3D_FLAG_RE.match(text)
                if flag is None:
                    continue  # unreadable flag -> drop the box
                if flag.group(1) == "1":
                    anchor_ix = i
                elif i in coord_by_ix:
                    unmeasurable.append(coord_by_ix[i])
            else:
                if anchor_ix is not None and i in coord_by_ix:
                    decoded.append((coord_by_ix[i], coord_by_ix.get(anchor_ix), text))
                anchor_ix = None
        return decoded

    def extract_grounding(self, text, mm_metadata, target_ids, segmentation_scores,
                          segmentation_anchors=None) -> InterleavedText:
        """
        text: grounding with text
        mm_metadata: list of per-image/video dicts, same format as mm_data passed to __call__
        segmentation_anchors: patch id each mask was anchored to, parallel to
            `segmentation_scores`. Identifies which image a mask belongs to when there are
            several; without it every mask is read off the first image, as before.
        """
        if not mm_metadata or "vit_patch_mapping" not in mm_metadata[0]:
            return InterleavedText(text)
        is_video = len(mm_metadata) == 1 and "timestamps" in mm_metadata[0]
        text_parts = []
        groundings = []
        target_ids = list(target_ids)
        on = 0

        # points/points3d/pointsn/seg/dopoints each have their own regex (label/closing tag optional),
        # so merge the match streams in text order; the `tag.start() < on` guard below skips overlap.
        matches = sorted(
            list(GROUNDING_TAG_RE.finditer(text)) + list(POINTS_TAG_RE.finditer(text))
            + list(SEG_TAG_RE.finditer(text))
            + list(POINTS3D_TAG_RE.finditer(text)) + list(POINTSN_TAG_RE.finditer(text))
            + (list(UNCLOSED_POINTS_TAG_RE.finditer(text)) if self.parse_unclosed_points else [])
            + list(DOPOINTS_TAG_RE.finditer(text)),
            key=lambda m: m.start())
        for tag in matches:
            if tag.start() < on:
                continue
            kind = tag.group(1)
            coord_str = tag.group(2)
            label = tag.group(3) or None   # `<point>` has no label; its group is empty

            grounding = None

            if kind == "points3d":
                # Slice the id queue by counting emitted points, like the box3d arm: the ids are NOT in
                # the text, and the trailing distances would confuse the id regexes.
                n = coord_str.count("<|POINT_LOC|>")
                targets = target_ids[:n]
                target_ids = target_ids[n:]
                coordinates, kept = token_ids_to_coordinates(
                    targets, mm_metadata, self.patch_location, return_indices=True)
                # Per-point text after each point block holds the measurability flag + distance.
                groups = coord_str.split("<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>")[1:]
                # An id-last placement writes the id right after the block, so drop it before reading
                # the flag; an id-first placement already has the id before the block.
                id_last = "id_last" in self.include_point_number
                dists = []
                for group in groups:
                    rest = re.sub(r"^\s*\d+", "", group) if id_last else group
                    # Read the flag, and the distance when the flag is 1. A truncated example can cut
                    # the number short -> treat that point as unmeasurable.
                    m = POINT_3D_DIST_RE.match(rest)
                    dists.append(self._decode_dist(m.group(1)) if m else -1.0)
                if coordinates:
                    grounding = Points3D(
                        coordinates=[(int(img_ix), x, y, dists[i] if i < len(dists) else -1.0)
                                     for (img_ix, x, y), i in zip(coordinates, kept)],
                        label=label,
                    )
            elif kind == "pointsn":
                # Same id-queue slicing as points3d: the ids are not in the text, and the trailing
                # normals would confuse the id regexes.
                n = coord_str.count("<|POINT_LOC|>")
                targets = target_ids[:n]
                target_ids = target_ids[n:]
                coordinates, kept = token_ids_to_coordinates(
                    targets, mm_metadata, self.patch_location, return_indices=True)
                groups = coord_str.split("<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>")[1:]
                id_last = "id_last" in self.include_point_number
                normals, flags = [], []
                for group in groups:
                    rest = re.sub(r"^\s*\d+", "", group) if id_last else group
                    # Read the payload in the shape THIS checkpoint emits; the wrong pattern fails
                    # silently, not loudly. `keyword` is the pre-flag form (decode only).
                    if self.normal_format == "flag":
                        m = POINT_SN_FLAG_RE.match(rest)
                        unattainable = m is not None and m.group(1) == "0"
                        flag = int(m.group(2)) if m is not None and not unattainable else 1
                        vec = None if m is None or unattainable else (m.group(3), m.group(4), m.group(5))
                    else:
                        m = POINT_SN_RE.match(rest)
                        unattainable = m is not None and m.group(1) == "not_attainable"
                        flag = 1
                        vec = None if m is None or unattainable else (m.group(2), m.group(3), m.group(4))
                    # No match and the abstention target both land as None: a truncated payload is
                    # unparseable and must NOT decode to a number.
                    normals.append(None if vec is None else tuple(float(c) for c in vec))
                    flags.append(flag)
                if coordinates:
                    grounding = PointsNormal(
                        coordinates=[
                            (int(img_ix), x, y,
                             *(normals[i] if i < len(normals) and normals[i] is not None
                               else (None, None, None)))
                            for (img_ix, x, y), i in zip(coordinates, kept)],
                        label=label,
                        flags=[flags[i] if i < len(flags) else 1 for _c, i in zip(coordinates, kept)],
                    )
            elif kind == "dopoints":
                n = coord_str.count("<|POINT_LOC|>")
                targets = target_ids[:n]
                target_ids = target_ids[n:]
                coordinates, kept = token_ids_to_coordinates(
                    targets, mm_metadata, self.patch_location, return_indices=True)
                groups = coord_str.split("<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>")[1:]
                id_last = "id_last" in self.include_point_number
                motions = []
                for group in groups:
                    rest = re.sub(r"^\s*\d+", "", group) if id_last else group
                    m = POINT_SN_FLAG_RE.match(rest)
                    # a truncated payload also decodes to no motion
                    if m is None or m.group(1) == "0":
                        motions.append(None)
                    else:
                        motions.append((float(m.group(3)), float(m.group(4)), float(m.group(5))))
                if coordinates:
                    grounding = DoPoints(
                        coordinates=[
                            (int(img_ix), x, y,
                             *(motions[i] if i < len(motions) and motions[i] is not None
                               else (None, None, None)))
                            for (img_ix, x, y), i in zip(coordinates, kept)],
                        label=label,
                    )
            elif kind == "seg":
                n_masks = min(len(segmentation_scores), coord_str.count("<|SEG_MASK|>"))
                if n_masks > 0:
                    # Each mask's anchor names its image; the token axis of the scores runs
                    # image by image, so the anchor also locates that image's slice.
                    token_counts = [d["token_pooling"].shape[0] for d in mm_metadata]
                    offsets = np.cumsum([0] + token_counts)
                    anchors = list(segmentation_anchors or [])[:n_masks]
                    masks, mm_ids = [], []
                    for i in range(n_masks):
                        if i < len(anchors):
                            image_ix = int(np.searchsorted(offsets[1:], anchors[i], side="right"))
                            image_ix = min(image_ix, len(mm_metadata) - 1)
                        else:
                            image_ix = 0   # no anchor recorded: single-image behaviour
                        lo = int(offsets[image_ix]) + segmentation_grid(mm_metadata[image_ix])[3]
                        hi = int(offsets[image_ix + 1])
                        masks.append(self._decode_mask(
                            segmentation_scores[i][lo:hi], mm_metadata[image_ix]))
                        mm_ids.append(image_ix)
                    # Only carry mm_ids when they say something, so single-image output is
                    # byte-identical to before
                    grounding = Segmentation(
                        masks=np.stack(masks, 0) if len(set(mm_ids)) == 1 else masks,
                        mm_ids=None if len(mm_metadata) == 1 else mm_ids,
                        label=label)
            elif kind == "bboxes":
                raise NotImplementedError()
            elif kind == "box3d" or (kind == "tracks" and "<|CENTER_PATCH|>" in coord_str):
                # A box3d track renders under the `tracks` tag, so the payload decides
                tracking = kind == "tracks"
                track_ids = [int(m.group(1)) for m in BOX3D_ID_RE.finditer(coord_str)] if tracking else []
                boxes = []
                box_K = None
                point_block = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
                n = coord_str.count("<|POINT_LOC|>")
                targets = target_ids[:n]
                target_ids = target_ids[n:]
                coordinates, kept = token_ids_to_coordinates(
                    targets, mm_metadata, self.patch_location, return_indices=True)
                # The box params are decoded against the CENTER point, which is always a
                # <|CENTER_PATCH|> block. The initial anchor point is optional: the "from_jitter"/
                # pointing format prefixes a <|POINT_PATCH|> anchor block (so the center is the 2nd of
                # each pair), while the "direct" (3d_detection) format emits only the CENTER block per
                # box. Both layouts contain <|CENTER_PATCH|>, so distinguish on the anchor *block*
                # (point_block) — present iff 2-block; the lone trailing <|POINT_PATCH|> stop is not one.
                n_offset, metric_offset = 0, False
                n_expected = n_offset + 10
                unmeasurable = []
                if self.uses_box3d_flag(tag=kind) and point_block in coord_str:
                    decoded = [d + (None,) for d in
                               self._group_flagged_boxes(coord_str, coordinates, kept, unmeasurable)]
                else:
                    center_block = "<|CENTER_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"
                    if point_block in coord_str:
                        # 2-block ("from_jitter"/pointing) format: each box emits an anchor point then the
                        # center point. Keep both — the anchor becomes each box's reference_point_2d.
                        stride, delim = 2, point_block + center_block
                    else:
                        stride, delim = 1, center_block
                    # Group the surviving points by box using their EMITTED index rather than by position
                    # in `coordinates`: a generated id the image has no room for is skipped, which would
                    # otherwise shift the anchor/center roles (and the box params) onto other boxes.
                    by_box = {}
                    for coord, emitted_ix in zip(coordinates, kept):
                        box_ix, role = divmod(emitted_ix, stride)
                        by_box.setdefault(box_ix, {})[
                            "center" if role == stride - 1 else "anchor"] = coord
                    groups = coord_str.split(delim)[1:]
                    decoded = []
                    for box_ix, group in enumerate(groups):
                        entry = by_box.get(box_ix)
                        if entry is None or "center" not in entry:
                            continue  # the center point was skipped -> this box cannot be decoded
                        decoded.append((entry["center"], entry.get("anchor"), group, box_ix))
                # `token_ids_to_coordinates` returns a leading image index for images but a leading
                # *timestamp* for video (there is a single video entry in mm_metadata, and the frame
                # is identified by time). Resolve both to the metadata entry to read K/image_size
                # from, plus the frame identity to record on the box.
                for (frame_ref, px, py), anchor, group, box_ix in decoded:
                    if is_video:
                        meta_ix, box_time = 0, float(frame_ref)
                    else:
                        meta_ix, box_time = int(frame_ref), None
                    nums = re.findall(r"-?\d+(?:\.\d+)?", group)[:n_expected]
                    if len(nums) < n_expected:
                        continue
                    # Intrinsics are only needed to lift the 2D point into 3D. Without them the
                    # box is still recoverable apart from its center, so keep it with center=None
                    # rather than dropping the prediction entirely.
                    K = mm_metadata[meta_ix].get("K")
                    if K is not None:
                        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
                    vals = [float(v) for v in nums]
                    center = center_2d = depth = None
                    if metric_offset:
                        # back-project the point at z, then add the metric (ΔX, ΔY) in meters
                        z = float(np.exp(vals[2]))
                        if K is not None:
                            x = z * (px - K[0, 2]) / K[0, 0] + vals[0]
                            y = z * (py - K[1, 2]) / K[1, 1] + vals[1]
                            center = (float(x), float(y), z)
                        # No center_2d here: the metric (ΔX, ΔY) is applied in meters *after* the
                        # lift, so (px, py, z) alone doesn't determine the center and recording it
                        # would let a consumer reconstruct the wrong point.
                        vals = vals[2:]
                    else:
                        if n_offset:
                            # add the (Δu, Δv) normalized*1000 image offset to reach the center pixel
                            w, h = mm_metadata[meta_ix]["image_size"]
                            px = px + vals[0] / 1000.0 * w
                            py = py + vals[1] / 1000.0 * h
                            vals = vals[2:]
                        z = float(np.exp(vals[0]))
                        # The raw 2.5D prediction. Recorded whether or not K is known, so a
                        # K-less parse can still be lifted downstream against assumed intrinsics.
                        center_2d, depth = (float(px), float(py)), z
                        if K is not None:
                            x = z * (px - K[0, 2]) / K[0, 0]
                            y = z * (py - K[1, 2]) / K[1, 1]
                            center = (float(x), float(y), z)
                    R = Boxes3dCodec._rotation_6d_to_matrix(vals[4:10])
                    boxes.append(Box3D(
                        mm_ix=meta_ix,
                        time=box_time,
                        center=center,
                        center_2d=center_2d,
                        depth=depth,
                        size=(vals[1], vals[2], vals[3]),   # (W, H, L), Omni3D order
                        rotation=tuple(tuple(float(v) for v in row) for row in R),
                        reference_point_2d=(float(anchor[1]), float(anchor[2])) if anchor is not None else None,
                        object_id=track_ids[box_ix] if box_ix is not None and box_ix < len(track_ids) else None,
                    ))
                    if K is not None:
                        box_K = K   # keep any K we saw; don't let a K-less frame clear it
                unmeasurable = [(0, float(f), x, y) if is_video else (int(f), None, x, y)
                                for f, x, y in unmeasurable]
                if boxes or unmeasurable:
                    K_t = None if box_K is None else tuple(tuple(float(v) for v in row) for row in box_K)
                    grounding = BoundingBoxes3D(boxes, label=label, K=K_t,
                                                unmeasurable=unmeasurable or None)
            else:
                if "id_last" in self.include_point_number:
                    pattern = ID_LAST_RE
                else:
                    pattern = ID_FIRST_RE
                point_matches = list(pattern.finditer(coord_str))
                point_matches = point_matches[:len(target_ids)]
                targets = target_ids[:len(point_matches)]
                target_ids = target_ids[len(point_matches):]
                coordinates, kept = token_ids_to_coordinates(
                    targets, mm_metadata, self.patch_location, return_indices=True)
                # Index by `kept` so a skipped point takes its own object id with it.
                ex_ids = [int(point_matches[i].group(1)) for i in kept]
                if coordinates:
                    if kind == "tracks":
                        grounding = VideoTracks(
                            coordinates=[(0, ex_id, ts, x, y) for ex_id, (ts, x, y) in zip(ex_ids, coordinates)],
                            label=label,
                        )
                    elif is_video:
                        grounding = VideoPoints(
                            coordinates=[(0, ts, x, y) for ts, x, y in coordinates],
                            label=label,
                        )
                    else:
                        is_trace = kind == "trace"
                        grounding = Points(
                            coordinates=[(int(img_ix), x, y) for img_ix, x, y in coordinates],
                            label=label,
                            format_as="trace" if is_trace else None,
                            ordered=is_trace,
                        )

            if grounding is not None:
                text_parts.append(text[on:tag.start()])
                on = tag.end()
                groundings.append(grounding)

        text_parts.append(text[on:])
        return InterleavedText(PLACEHOLDER.join(text_parts), groundings)

