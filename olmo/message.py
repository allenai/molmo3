import dataclasses
import logging
import math
import re
from dataclasses import dataclass, field, replace, asdict
from enum import Enum
from typing import Union, Optional, Tuple, List, ClassVar, Literal, TypeVar
import numpy as np
from typing import TypeAlias
from PIL.Image import Image as PilImage
from olmo.data.video_loader import VideoFrames

log = logging.getLogger(__name__)


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


PLACEHOLDER = "<|PLACEHOLDER|>"

MMIndex: TypeAlias = int
"""Index of a multi-modal input"""

TimeStamp: TypeAlias = float
"""Video time stamp in seconds"""

XYCoord: TypeAlias = float
"""X or Y coordinate"""

Depth: TypeAlias = float
"""Depth in meters"""

Angle: TypeAlias = float
"""Angle in degrees"""

ObjectIndex: TypeAlias = int
"""Object id for tracking"""


def _to_json(x):
    if isinstance(x, MessageObject):
        return x.to_json_dict()
    elif isinstance(x, (list, tuple)):
        return [_to_json(e) for e in x]
    elif isinstance(x, (np.ndarray,)):
        return x.tolist()
    elif isinstance(x, (dict,)):
        return {k: _to_json(v) for k, v in x.items()}
    else:
        return x


_WARNED_STALE_FIELDS: set = set()


class MessageObject:
    def to_json_dict(self):
        out = {}
        for f in dataclasses.fields(self):
            out[f.name] = _to_json(getattr(self, f.name))
        for k in ["role", "type"]:
            if hasattr(self.__class__, k):
                out[k] = getattr(self.__class__, k)
        return out

    @classmethod
    def from_json_dict(cls, d: dict) -> "MessageObject":
        """Inverse of `to_json_dict`. Called on `MessageObject` itself, dispatches on the
        dumped `type`/`role` tag to the concrete subclass; called on a subclass, builds that
        subclass directly (ignoring the `type`/`role` tag, which isn't a constructor field).

        Keys that aren't `type`/`role` and aren't a field of `cls` are dropped rather than
        raising, so JSON written before a field was removed still loads (e.g. `ImageMsg.resize`,
        dropped in 8af7d05d). Warned once per class/field, not per example, since a single file
        can hold ~100 instances of the same class."""
        if cls is MessageObject:
            tag = d.get("type", d.get("role"))
            klass = _TAG_REGISTRY.get(tag)
            if klass is None:
                raise ValueError(f"Unknown message tag {tag!r} in {d!r}")
            return klass.from_json_dict(d)
        valid = {f.name for f in dataclasses.fields(cls) if f.init}
        stale = [k for k in d if k not in valid and k not in ("type", "role")]
        for k in stale:
            if (cls.__name__, k) not in _WARNED_STALE_FIELDS:
                _WARNED_STALE_FIELDS.add((cls.__name__, k))
                log.warning("ignoring unknown field %s.%s from an older dump", cls.__name__, k)
        kwargs = {k: _from_json(v) for k, v in d.items() if k in valid}
        return cls(**kwargs)


@dataclass
class URL(MessageObject):
    type: ClassVar[Literal["url"]] = "url"
    url: str


@dataclass
class File(MessageObject):
    type: ClassVar[Literal["file"]] = "file"
    path: str


@dataclass
class VideoFrame(MessageObject):
    type: ClassVar[Literal["video_frame"]] = "video_frame"
    video: str
    timestamp: float


@dataclass
class ImageMsg(MessageObject):
    type: ClassVar[Literal["image"]] = "image"
    source: Union[URL, File, np.ndarray, PilImage, str, VideoFrame]
    K: Optional = None
    """Camera intrinsic matrix if known"""
    depth: Optional[np.ndarray] = None
    """uint8 log-quantized depth map aligned with ``source`` (0 = invalid)."""

    def to_json_dict(self):
        if not isinstance(self.source, (URL, File, str)):
            raise NotImplementedError(f"Cannot serialize ImageMsg with source type {type(self.source).__name__}")
        return super().to_json_dict()


@dataclass
class ImageFilesAsVideo(MessageObject):
    """A video assembled from still image files and fixed timestamps"""
    type: ClassVar[Literal["image_files_as_video"]] = "image_files_as_video"
    images: List[str]
    timestamps: np.ndarray
    target_fps: Optional[float] = None
    frame_size: Optional[Tuple[int, int]] = None
    """(width, height) of the "video" -- images get resized to match it"""

    def __post_init__(self):
        # JSON has no tuples, so a round-tripped frame_size arrives as a list; normalize it so
        # `frame_size == (w, h)` still holds and PIL gets the type it expects.
        if self.frame_size is not None:
            self.frame_size = tuple(int(x) for x in self.frame_size)


@dataclass
class VideoMsg(MessageObject):
    type: ClassVar[Literal["video"]] = "video"
    source: Union[URL, File, VideoFrames, ImageFilesAsVideo]
    subtitles: Union[dict, str, None] = None
    decode_method: Optional[str] = None
    clip: Optional[Tuple[float, float]] = None
    fake_timestamp_fps: Optional[float] = None
    sampler_overrides: dict = field(default_factory=dict)

    def to_json_dict(self):
        if not isinstance(self.source, (URL, File, ImageFilesAsVideo)):
            raise NotImplementedError(f"Cannot serialize VideoMsg with source type {type(self.source).__name__}")
        return super().to_json_dict()


@dataclass
class Points(MessageObject):
    type: ClassVar[Literal["points"]] = "points"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord]]
    label: Optional[str] = None
    scale: Optional[float] = None
    clip_points: bool = False
    format_as: Optional[str] = None
    """If set, render these points through an alternate encoding instead of the plain
    ``<points ...>`` tag (e.g. ``"box3d"`` renders them via the 3D-box point codec, for
    points-as-3d-boxes training that must look identical to real 3D-box output; ``"trace"`` renders
    them as a ``<trace ...>`` tag, marking an ordered list)."""
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""
    fov: Optional[Tuple[float, float]] = None
    """(hfov, vfov) for the camera tag when ``format_as="box3d"``; None = random filler."""
    measurable: Optional[List[bool]] = None
    """Per-point measurability when ``format_as="box3d"``, parallel to ``coordinates``; None = unknown."""
    ordered: bool = False
    """Emit ``coordinates`` in the given order instead of sorting them by patch (trajectory waypoints)."""


@dataclass
class VideoPoints(MessageObject):
    type: ClassVar[Literal["video_points"]] = "video_points"
    coordinates: List[Tuple[MMIndex, TimeStamp, XYCoord, XYCoord]]
    label: Optional[str] = None
    scale: Optional[float] = None
    clip_points: bool = False
    format_as: Optional[str] = None
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


@dataclass
class Points3D(MessageObject):
    type: ClassVar[Literal["points_3d"]] = "points_3d"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord, Depth]]
    """Depth < 0 marks an unmeasurable distance; it renders as the `0` measurability flag."""
    label: Optional[str] = None
    scale: Optional[float] = None
    supervise_depth: bool = True
    """If False the emitted distance VALUE gets no loss, for 2d pointing rendered in this format where
    that value is a filler. The measurability flag is always supervised, so an unmeasurable point --
    which renders as the flag alone -- has nothing masked at all."""
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


@dataclass
class PointsNormal(MessageObject):
    """A queried point plus the surface normal there, rendered as one tag like :class:`Points3D`.

    Deliberately shaped after Points3D so the surface-normal answer matches the depth answer: xy
    goes through the patch head, the payload rides as text in the SAME coords attribute, e.g.
    ``<pointsn coords="1<patch tokens> -0.1293 0.5185 -0.8453">``.

    Depth marks an unusable value with a NEGATIVE distance, which works because distance is
    strictly positive. A normal has no such spare region -- every component legitimately spans
    [-1, 1] -- so an unmeasurable surface is carried as ``None`` here and rendered as the discrete
    keyword ``not_attainable`` in the payload slot. That keeps abstention a token the model emits
    rather than a magnitude a decoder has to threshold, which matters because abstention behaviour
    is what dominates this task's metric. ``scale_coordinates`` only rewrites indices 1:3, so the
    trailing normal (numbers or None) passes through untouched.
    """
    type: ClassVar[Literal["points_normal"]] = "points_normal"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord,
                            Optional[float], Optional[float], Optional[float]]]
    label: Optional[str] = None
    scale: Optional[float] = None
    supervise_normal: Union[bool, List[bool]] = True
    """If False the emitted normal COMPONENTS get no loss, for 2d pointing rendered in this format
    where those numbers are a filler. Mirrors `Points3D.supervise_depth`. A list (one per
    coordinate) decides it per point.

    The attainability flag is ALWAYS supervised, so an unattainable point -- which ends at that
    flag -- has nothing masked at all.
    """
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""
    flags: Optional[List[int]] = None
    """Per-point label confidence: 1 confident (default when None), 2 low confidence."""


@dataclass
class DoPoints(MessageObject):
    """A part's point plus its camera-frame unit motion (x right, y down, z into scene); None = static."""
    type: ClassVar[Literal["dopoints"]] = "dopoints"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord,
                            Optional[float], Optional[float], Optional[float]]]
    label: Optional[str] = None
    scale: Optional[float] = None
    supervise_motion: bool = True
    """False: no loss on the motion components; flag and location stay supervised."""
    confidence: Optional[float] = None


@dataclass
class ActionPoints(MessageObject):
    type: ClassVar[Literal["action_points"]] = "action_points"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord, Depth, Angle]]
    label: Optional[str] = None
    scale: Optional[float] = None
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


@dataclass
class VideoTracks(MessageObject):
    type: ClassVar[Literal["video_tracks"]] = "video_tracks"
    coordinates: List[Tuple[MMIndex, ObjectIndex, TimeStamp, XYCoord, XYCoord]]
    label: Optional[str] = None
    scale: Optional[float] = None
    clip_points: bool = False
    format_as: Optional[str] = None
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


@dataclass
class BoundingBoxes(MessageObject):
    type: ClassVar[Literal["bounding_boxes"]] = "bounding_boxes"
    coordinates: List[Tuple[MMIndex, XYCoord, XYCoord, XYCoord, XYCoord]]
    scale: Optional[float] = None
    label: Optional[str] = None
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


@dataclass
class Box3D(MessageObject):
    """A single 9-DoF 3D bounding box in the camera frame.

    Geometry is stored in raw physical units — meters for the center/size and a
    full 3x3 rotation matrix for the pose. Any regression-friendly encoding
    (rotation_6d, log-depth, Δ-from-anchor, quantization to 0-1000, ...) is the
    grounding formatter's concern and is NOT stored here. This is the Omni3D
    convention, and a superset of the 7-DoF (yaw-only) driving convention — an
    upright box is just ``rotation`` with pitch = roll = 0.
    """

    @staticmethod
    def from_omni3d_record(anno, mm_ix=0):
        """Build from a omni3d-like record"""
        return Box3D(
            mm_ix=mm_ix,
            center=anno["center_cam"],
            size=anno["dimensions"],
            rotation=np.array(anno["R_cam"]).tolist(),
            bbox_2d=anno.get("bbox2D"),
            mask_2d=anno.get("mask2D") or anno.get("mask"),
        )

    mm_ix: MMIndex
    """Index of the image/frame this box belongs to."""

    center: Optional[Tuple[XYCoord, XYCoord, Depth]]
    """(X, Y, Z) in meters, camera frame: X-right, Y-down, Z-forward, origin at camera.

    ``None`` when the center could not be recovered: parsing a predicted box back from text needs
    camera intrinsics to lift its 2D point into 3D, and those aren't always known. Such a box still
    carries its size/rotation (and ``reference_point_2d`` if the format supplied one), so consumers
    that read ``center`` must handle ``None``."""

    size: Tuple[float, float, float]
    """(width, height, length) in meters — Omni3D dimension order.

    Following Omni3D's canonical cuboid (``cubercnn.util.math_util.get_cuboid_verts_faces``),
    the object-local axes are **X = length, Y = height, Z = width**. Use
    :attr:`half_extents` to get the per-axis (x, y, z) half-sizes rather than
    assuming ``size`` maps directly onto (x, y, z)."""

    rotation: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]
    """3x3 rotation matrix, row-major, mapping object -> camera frame."""

    time: Optional[TimeStamp] = None
    """Time this box occurs if it is a video"""

    object_id: Optional[int] = None
    """Track id when the box came from a box3d track; None for single-frame detection"""

    bbox_2d: Optional[Tuple[XYCoord, XYCoord, XYCoord, XYCoord]] = None
    """Optional 2D anchor box (x1, y1, x2, y2) in pixel coordinates"""

    reference_point_2d: Optional[Tuple[XYCoord, XYCoord]] = None
    """Optional reference point on the object"""

    center_2d: Optional[Tuple[XYCoord, XYCoord]] = None
    """Pixel (u, v) the center projects to, in the pixels of the image/frame it was parsed against.

    Set together with :attr:`depth` by the grounding formatter's parser: ``(center_2d, depth)`` is
    the model's raw 2.5D prediction, before intrinsics lift it into :attr:`center`. Keeping it
    means a K-less parse (``center is None``) is still recoverable by any consumer willing to
    supply its own intrinsics -- e.g. a viewer projecting at an assumed FOV."""

    depth: Optional[Depth] = None
    """Z in meters for :attr:`center_2d`. Same as ``center[2]`` when ``center`` is known."""

    mask_2d: Optional[dict] = None
    """Optional RLE mask of the object"""

    @property
    def rotation_6d(self) -> Tuple[float, float, float, float, float, float]:
        """Zhou et al. 6D rotation encoding: the first two columns of ``rotation``."""
        r = self.rotation
        return (r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1])

    @property
    def half_extents(self) -> Tuple[float, float, float]:
        """Half-extents along the object-local (x, y, z) axes (Omni3D convention).

        ``size`` is ``(width, height, length)`` but the cuboid lays out X=length,
        Y=height, Z=width, so a corner is ``rotation @ (±hx, ±hy, ±hz) + center``."""
        w, h, l = self.size
        return (l / 2.0, h / 2.0, w / 2.0)

    def to_json_dict(self) -> dict:
        data = super().to_json_dict()
        if data["mask_2d"] is not None:
            mask = data["mask_2d"]
            if "counts" in mask and isinstance(mask["counts"], bytes):
                mask = dict(mask)
                mask["counts"] = mask["counts"].decode("utf-8")
            data["mask_2d"] = mask
        return data


def fov_from_K(K: np.ndarray, width: int, height: int) -> tuple:
    """Horizontal/vertical FOV in degrees from intrinsics K (principal point centered)."""
    fx, fy = float(K[0][0]), float(K[1][1])
    hfov = math.degrees(2.0 * math.atan((width / 2.0) / fx))
    vfov = math.degrees(2.0 * math.atan((height / 2.0) / fy))
    return hfov, vfov


#: Spellings `CameraIntrinsics` can render and parse. `camera` is the default and the one the 3D-box
#: answers have always used; `intr` is the older camera_intrinsics-task spelling, kept so predictions
#: from checkpoints trained on it still parse.
CAMERA_INTRINSICS_FORMATS = ("camera", "intr")
DEFAULT_CAMERA_INTRINSICS_FORMAT = "camera"

_CAMERA_TAG_RE = re.compile(r"<camera\s+hfov=(-?[\d.]+)\s+vfov=(-?[\d.]+)\s*/?>")
_INTR_TAG_RE = re.compile(r'<intr .*?vals="([^"]*)"/?>')
_INTR_RECORD_SEP_RE = re.compile(r"[;\t:,]")
#: Separator between per-frame records inside an `intr` payload.
INTR_FRAME_SEP = " ; "


@dataclass
class CameraIntrinsics(MessageObject):
    """A camera's field of view, in degrees: one `(hfov, vfov)` pair per image or video frame.

    The single place fov becomes text. `fovs` is a LIST so a multi-image example can carry one entry
    per image, in the order the images appear; every current caller passes exactly one.

    The two spellings differ in what they can express, which is why both are kept:

        camera (default)  <camera hfov=69.16 vfov=52.34/>          one tag per entry, concatenated
        intr              <intr vals="1 69.16 52.34"></intr>       one tag, records numbered from 1

    `camera` identifies an entry by POSITION and `intr` by an explicit index, so an `intr` payload
    survives a dropped record and a `camera` sequence does not. That only matters once something
    emits more than one entry.
    """
    type: ClassVar[Literal["camera_intrinsics"]] = "camera_intrinsics"
    fovs: List[Tuple[float, float]]
    """(hfov, vfov) in degrees, one per image/frame."""
    format_as: str = DEFAULT_CAMERA_INTRINSICS_FORMAT

    def __post_init__(self):
        if self.format_as not in CAMERA_INTRINSICS_FORMATS:
            raise ValueError(f"Unknown camera-intrinsics format {self.format_as!r}, "
                             f"expected one of {CAMERA_INTRINSICS_FORMATS}")
        # JSON has no tuples, so a round-tripped pair arrives as a list.
        self.fovs = [(float(h), float(v)) for h, v in self.fovs]

    @classmethod
    def from_K(cls, K, width: int, height: int, **kwargs) -> "CameraIntrinsics":
        """One entry from an intrinsics matrix. Assumes a centred principal point, as `fov_from_K`
        does -- a source with an off-centre one should compute its own pair and pass it in."""
        return cls([fov_from_K(np.asarray(K, dtype=np.float64), width, height)], **kwargs)

    @classmethod
    def from_fnorm(cls, fnorm_x: float, fnorm_y: float, **kwargs) -> "CameraIntrinsics":
        """One entry from normalized focals `fx/W`, `fy/H`.

        The same centred-principal-point definition `from_K` uses -- `fov_from_K` never reads `K`'s
        principal point, so `2*atan(0.5/fnorm)` reproduces it exactly. This is the only form
        available to a source that stores `fnorm` and not the full `K`.
        """
        if not (fnorm_x > 0 and fnorm_y > 0):
            raise ValueError(f"normalized focals must be positive, got {fnorm_x}, {fnorm_y}")
        return cls([(math.degrees(2.0 * math.atan(0.5 / float(fnorm_x))),
                     math.degrees(2.0 * math.atan(0.5 / float(fnorm_y))))], **kwargs)

    def segments(self, format_as: Optional[str] = None) -> List[Tuple[str, str, str]]:
        """`(opener, numbers, closer)` per entry, where only `numbers` holds values.

        Split so a caller can supervise the tag and the numbers independently: the 3D-box answers
        mask the fov VALUES on the fake-points path -- where the numbers are `random_fov` noise --
        while still training the tag itself. A whole-string render cannot express that.

        The closing punctuation is its own piece so a masked run ends on a digit rather than on tag
        structure: no token pairs a digit with `/`, `"` or `>`, so the boundary cannot split a word
        piece, whereas a run ending in `/>` merges with whatever text follows the tag.

        Openers carry no leading separator: consecutive tags are concatenated, and whatever
        separates the run from surrounding text is the caller's business.
        """
        fmt = format_as or self.format_as
        if fmt == "camera":
            return [("<camera", " hfov=%0.2f vfov=%0.2f" % (h, v), "/>") for h, v in self.fovs]
        body = INTR_FRAME_SEP.join("%d %0.2f %0.2f" % (i, h, v)
                                   for i, (h, v) in enumerate(self.fovs, start=1))
        return [('<intr vals="', body, '"></intr>')]

    def render(self, format_as: Optional[str] = None) -> str:
        """The tag(s) as one string, concatenated with nothing between them."""
        return "".join("".join(parts) for parts in self.segments(format_as))

    @classmethod
    def parse(cls, text: str) -> Optional["CameraIntrinsics"]:
        """The fovs in `text`, or None if it carries neither spelling.

        Both spellings are accepted regardless of which one was rendered, so a checkpoint trained on
        `intr` still parses. `camera` is tried first since it is the default. A record that is not
        two finite floats is dropped, so a malformed prediction reads as a miss rather than raising;
        an `intr` payload's indices are NOT used to reorder, only to detect a malformed record.
        """
        if not isinstance(text, str):
            return None
        found = [(float(h), float(v)) for h, v in _CAMERA_TAG_RE.findall(text)]
        if not found:
            m = _INTR_TAG_RE.search(text)
            if m is None:
                return None
            for record in _INTR_RECORD_SEP_RE.split(m.group(1)):
                toks = record.split()
                if len(toks) != 3:
                    continue
                try:
                    int(toks[0])
                    found.append((float(toks[1]), float(toks[2])))
                except ValueError:
                    continue
        found = [(h, v) for h, v in found if math.isfinite(h) and math.isfinite(v)]
        return cls(found) if found else None


@dataclass
class CameraParam(MessageObject):
    """A multi-frame camera-pose answer as text already split for the loss mask.

    A sibling of `CameraIntrinsics`, not a subclass, so an `isinstance` on that class does not
    catch it. It is a message object rather than plain text so `segments` reaches the grounding
    preprocessor, which turns it into a `MaskedText`.
    """
    type: ClassVar[Literal["camera_param"]] = "camera_param"
    segments: List[Tuple[str, bool]]
    """`(text, is_supervised)` pieces in order; their concatenation is the answer."""

    def __post_init__(self):
        # JSON has no tuples, so a round-tripped entry arrives as a list.
        self.segments = [(str(t), bool(sup)) for t, sup in self.segments]

    @property
    def text(self) -> str:
        return "".join(t for t, _ in self.segments)


@dataclass
class BoundingBoxes3D(MessageObject):
    type: ClassVar[Literal["bounding_boxes_3d"]] = "bounding_boxes_3d"
    coordinates: List[Box3D]
    label: Optional[str] = None
    K: Optional[Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]] = None
    """Full 3x3 camera intrinsics in ``scale`` pixels, if known. Gives consumers the
    true focal lengths and principal point (``K[0][2]``, ``K[1][2]``) for projecting
    the 3D boxes; without it a centered-principal-point ``K`` must be assumed."""

    format_as: Optional[str] = None
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""

    unmeasurable: Optional[List[Tuple[MMIndex, Optional[TimeStamp], XYCoord, XYCoord]]] = None
    """Parsed objects the model flagged unmeasurable, as ``(mm_ix, time, x, y)`` anchor points in
    pixels. They have no 3D geometry, so they are kept out of ``coordinates``."""

    image_fovs: Optional[List[Tuple[float, float]]] = None
    """(hfov, vfov) per image for multi-image input, in image order"""

    def get_fov(self, w, h):
        return fov_from_K(self.K, w, h)

    @classmethod
    def from_json_dict(cls, d: dict) -> "BoundingBoxes3D":
        # Box3D has no `type` tag (kept untagged so existing readers, e.g.
        # dev/dbg_omni3d_evaluator.py, can keep doing `Box3D(**box)` directly), so the generic
        # tag-sniffing recursion in `_from_json` can't rebuild it: convert explicitly here.
        d = {**d, "coordinates": [
            Box3D.from_json_dict(box) if isinstance(box, dict) else box
            for box in d["coordinates"]
        ]}
        return super().from_json_dict(d)


T = TypeVar("T", Points, Points3D, BoundingBoxes, BoundingBoxes3D, VideoTracks)


def normalize_coordinates(grounding: T, multi_modal_inputs) -> T:
    if isinstance(grounding, (Segmentation,)):
        return grounding
    if isinstance(grounding, BoundingBoxes3D):
        return normalize_boxes3d(grounding, multi_modal_inputs)
    scale = grounding.scale
    if scale is None:
        scales = (multi_modal_inputs[coord[0]]["image_size"] for coord in grounding.coordinates)
    elif isinstance(scale, (list, tuple)):
        scales = (scale for _ in range(len(grounding.coordinates)))
    else:
        scales = ((scale, scale) for _ in range(len(grounding.coordinates)))
    return scale_coordinates(grounding, scales)


def normalize_boxes3d(grounding: "BoundingBoxes3D", multi_modal_inputs) -> "BoundingBoxes3D":
    """Normalize the optional 2D anchor box of each Box3D from pixels to [0, 1].

    The 3D geometry (center/size in meters, rotation matrix) is resolution-
    independent and is passed through untouched. ``bbox_2d`` is stored in pixels
    at the loaded-image resolution, so we normalize against that image's size.
    """
    new_boxes = []
    for box in grounding.coordinates:
        bbox_2d = box.bbox_2d
        if bbox_2d is not None:
            w, h = multi_modal_inputs[box.mm_ix]["image_size"]
            x1, y1, x2, y2 = bbox_2d
            bbox_2d = (x1 / w, y1 / h, x2 / w, y2 / h)
        new_boxes.append(replace(box, bbox_2d=bbox_2d))
    return replace(grounding, coordinates=new_boxes)


def scale_coordinates(grounding: T, scales) -> T:
    normalized = []
    if isinstance(grounding, BoundingBoxes):
        for point, (w, h) in zip(grounding.coordinates, scales):
            img_ix, x1, y1, x2, y2 = point
            if isinstance(point, tuple):
                normalized.append((img_ix, x1/w, y1/h, x2/w, y2/h))
            else:
                normalized.append([img_ix, x1/w, y1/h, x2/w, y2/h])
        return replace(grounding, coordinates=normalized)

    if isinstance(grounding, VideoPoints):
        s, e = 2, 4
    elif isinstance(grounding, VideoTracks):
        s, e = 3, 5
    else:
        s, e = 1, 3

    for point, (w, h) in zip(grounding.coordinates, scales):
        x, y = point[s:e]
        x, y = x/w, y/h
        if getattr(grounding, "clip_points", False):
            x = min(max(x, 0), 1)
            y = min(max(y, 0), 1)
        if isinstance(point, tuple):
            normalized.append((*point[:s], x, y, *point[e:]))
        else:
            normalized.append(point[:s] + [x, y] + point[e:])
    return replace(grounding, coordinates=normalized)


@dataclass
class Segmentation(MessageObject):
    type: ClassVar[Literal["segmentation"]] = "segmentation"
    masks: List[Union[dict, list, np.ndarray]]
    annotation_image_size: Optional[Tuple[int, int]] = None
    label: Optional[str] = None
    """Refcoco-style segmentation mask or binary mask"""

    mm_ids: Optional[List[MMIndex]] = None
    """Which multi-modal input each mask belongs to, parallel to `masks`.

    ``None`` means every mask is on the first (usually only) image, which is how single-image
    segmentation has always behaved. Set it to segment across several images in one message; the
    grounding formatter then places each mask in its own image's token range."""
    confidence: Optional[float] = None
    """Model's confidence it should have emitted this grounding at all; only set at
    inference, and only by models that report it."""


    def __post_init__(self):
        if self.masks is None or any(x is None for x in self.masks):
            raise ValueError("Masks cannot be None")
        if self.mm_ids is not None and len(self.mm_ids) != len(self.masks):
            raise ValueError(
                f"mm_ids has {len(self.mm_ids)} entries but there are {len(self.masks)} masks")

    def ids_or_zeros(self) -> List[int]:
        """`mm_ids`, defaulting to all-zero so callers need not special-case single-image."""
        return [0] * len(self.masks) if self.mm_ids is None else [int(i) for i in self.mm_ids]

    def to_json_dict(self):
        data = super().to_json_dict()
        masks = []
        for mask in self.masks:
            if isinstance(mask, np.ndarray):
                from pycocotools import mask as mask_utils
                rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("utf-8")
                masks.append(rle)
            else:
                if "counts" in mask and isinstance(mask["counts"], bytes):
                    mask = dict(mask)
                    mask["counts"] = mask["counts"].decode("utf-8")
                masks.append(mask)
        data["masks"] = masks
        return data


MultiModalElement = Points | Points3D | BoundingBoxes | BoundingBoxes3D | VideoTracks | Segmentation | ImageMsg | VideoMsg


@dataclass
class InterleavedText(MessageObject):
    type: ClassVar[Literal["text"]] = "text"

    text: str = PLACEHOLDER
    """Text with <|PLACEHOLDER|> where multi-modal inputs should go"""

    multi_modal: List[MultiModalElement] = field(default_factory=list)
    """Elements to be inserted into the <|PLACEHOLDER|> text in `text`"""

    def __post_init__(self):
        assert self.text.count(PLACEHOLDER) == len(self.multi_modal)


@dataclass
class SystemMessage(MessageObject):
    role: ClassVar[Role] = Role.SYSTEM
    content: InterleavedText
    name: Optional[str] = None

    def replace_text(self, text):
        return replace(self, content=replace(self.content, text=text))

    @property
    def is_assistant(self):
        return False


@dataclass
class UserMessage(MessageObject):
    role: ClassVar[Role] = Role.USER
    content: InterleavedText
    name: Optional[str] = None

    def replace_text(self, text):
        return replace(self, content=replace(self.content, text=text))

    @property
    def is_assistant(self):
        return False


@dataclass
class AssistantMessage(MessageObject):
    role: ClassVar[Role] = Role.ASSISTANT
    content: InterleavedText
    name: Optional[str] = None
    weight: Optional[float] = None

    def replace_text(self, text):
        return replace(self, content=replace(self.content, text=text))

    @property
    def is_assistant(self):
        return True


Message: TypeAlias = Union[SystemMessage, UserMessage, AssistantMessage]


_TAG_REGISTRY = {
    c.type: c for c in [
        URL, File, ImageMsg, VideoMsg, ImageFilesAsVideo, Points, VideoPoints, Points3D,
        PointsNormal, DoPoints, ActionPoints, VideoTracks, BoundingBoxes, BoundingBoxes3D, Segmentation,
        InterleavedText, CameraIntrinsics, CameraParam,
    ]
}
_TAG_REGISTRY.update({
    SystemMessage.role: SystemMessage,
    UserMessage.role: UserMessage,
    AssistantMessage.role: AssistantMessage,
})


def _from_json(x):
    if isinstance(x, MessageObject):
        return x
    if isinstance(x, dict):
        if "type" in x or "role" in x:
            return MessageObject.from_json_dict(x)
        return {k: _from_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_from_json(e) for e in x)
    return x


@dataclass
class MessageTree:
    prefix: List[Message]
    branches: List['MessageTree'] = field(default_factory=list)

    def __post_init__(self):
        assert len(self.prefix) > 0
        assert len(self.branches) != 1
        if len(self.branches) > 1:
            branch_role = self.branches[0].prefix[0].role
            assert all(branch_role == x.prefix[0].role for x in self.branches[1:])

    def to_json_dict(self) -> dict:
        return {
            "prefix": [m.to_json_dict() for m in self.prefix],
            "branches": [b.to_json_dict() for b in self.branches],
        }

    @classmethod
    def from_json_dict(cls, d: dict) -> "MessageTree":
        return cls(
            prefix=[MessageObject.from_json_dict(m) for m in d["prefix"]],
            branches=[cls.from_json_dict(b) for b in d.get("branches", [])],
        )
