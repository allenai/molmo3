"""Training loader over the pre-built Molmo-3D-Det HuggingFace source datasets.

Consumes the tables `det3d_sources.build_tables` writes at download: one HF dataset per
source at ``DET3D_TABLES/<source>`` (rows are one image each, positives only), a per-source
``cooccurrence.json`` (``{vocab, cooccur}``), and a global ``vocab.json`` (``{all, per_source}``).

One example == one image (so ``len(dataset) == #images``). Each ``get`` returns the
shared image plus a ``message_list`` of independent detect messages:
  * one **positive** per present category — a ``BoundingBoxes3D`` of that category's
    boxes (near-to-far, ``max_boxes``-capped by the builder), and
  * a **few negatives** — an empty ``BoundingBoxes3D`` whose label is an *absent*
    category, which the grounding formatter renders as ``<no_object>{cat}</no_object>``.
The image is encoded once and each message is a separate training target.

Negatives roughly follow ``convert_omni3d_to_molmo_3d_det.sample_negatives_for_image``:
their count per image is drawn so the corpus total is ~``neg_target_frac`` of the
positives (capped at ``neg_per_image``), and each is re-rolled every epoch — hard =
same-source cats ranked by co-occurrence with the present cats, easy = other
sources' cats (``neg_hard_frac`` split, other kind as fallback).
"""

import json
import logging
from collections import Counter
from dataclasses import replace
from os.path import exists, join
from typing import Dict, List, Optional, Set, Tuple

import datasets
import numpy as np

from olmo.data.dataset import DATA_HOME, Dataset, BaseDatasetConfig
from olmo.data.det3d_sources import (
    DET3D_IMAGES, DET3D_TABLES, OMNI3D_SOURCES, SOURCES, WILD_SOURCES, build_tables, image_path,
    image_relpath)
from olmo.message import BoundingBoxes3D, Box3D, fov_from_K, ImageFilesAsVideo
from olmo.util import sample_box, transpose_lists

log = logging.getLogger(__name__)


class Molmo3DDetHfConfig(BaseDatasetConfig):
    """One config per data source; mix sources at the training-config level
    (e.g. with TARGET_RATIOS as sampling weights)."""
    source: Optional[str] = None
    no_gt_fov: float = 0.0

    styles: Optional[Dict[str, float]] = None

    point_to_box: float = 0.0
    point_to_box_sigma: float = 0.07

    max_neg_per_image: int = 2
    """Max negatives per image (0 = none)."""
    neg_hard_frac: float = 0.5
    neg_target_frac: float = 0.10
    """Expected negatives per image = this fraction of the image's positives."""

    def build(self, split: str):
        return Molmo3DDetHf(self, split)

    @classmethod
    def download(cls, n_procs=1, images=True):
        """Every source's annotations (and a check of its images), then the training tables"""
        from olmo.data import det3d_sources, det3d_converters
        det3d_sources.download_omni3d(images)
        det3d_sources.download_wild(n_procs)
        if images:
            det3d_sources.download_wild_images(("coco_train", "obj365_train", "v3det_train"))
        det3d_converters.prepare_extra_sources(n_procs)
        build_tables(SOURCES, n_procs)



class Molmo3DDetHf(Dataset):
    """Positives + hallucination-suppression negatives for ONE pre-built source."""

    def __init__(self, cfg: Molmo3DDetHfConfig, split):
        self.split = split
        self.cfg = cfg
        self._load()

    def _load(self):
        home = DET3D_TABLES
        src_dir = join(home, self.cfg.source)
        self.rows = datasets.load_from_disk(src_dir, keep_in_memory=False)

        # Category vocab + co-occurrence for this source; global vocab for easy negatives.
        with open(join(src_dir, "cooccurrence.json")) as f:
            co = json.load(f)
        self.own_cats: Set[str] = set(co["vocab"])
        self.cooccur: Dict[str, Counter] = {a: Counter(c) for a, c in co["cooccur"].items()}
        global_vocab = join(home, "vocab.json")
        all_cats = set(json.load(open(global_vocab))["all"]) if exists(global_vocab) else set(self.own_cats)
        # Sorted, so the negatives drawn do not depend on set order (`PYTHONHASHSEED`)
        self.other_cats: List[str] = sorted(all_cats - self.own_cats)

    def __repr__(self):
        return f"{self.__class__.__name__}(cfg={self.cfg}, split={self.split})"

    def _sample_hard(self, present: Set[str], rng, exclude: Set[str] = frozenset()) -> Optional[str]:
        """An absent same-source category, ranked by co-occurrence with `present`."""
        candidates = sorted(self.own_cats - present - exclude)
        if not candidates or not present:
            return None
        scored = []
        for c in candidates:
            best = max((self.cooccur[p][c] for p in present
                        if p in self.cooccur and c in self.cooccur[p]), default=0)
            scored.append((c, best))
        scored.sort(key=lambda x: -x[1])
        top = [c for c, _ in scored[: max(4, 2 * len(scored) // 3 + 1)]]
        return top[rng.randint(len(top))]

    def _sample_easy(self, present: Set[str], rng, exclude: Set[str] = frozenset()) -> Optional[str]:
        """A category from another source's vocabulary (obviously absent here)."""
        candidates = [c for c in self.other_cats if c not in present and c not in exclude]
        if not candidates:
            return None
        return candidates[rng.randint(len(candidates))]

    def _sample_negatives(self, present: Set[str], rng) -> List[str]:
        """A few absent categories for this image, re-rolled each epoch.

        The count is drawn so the corpus-wide negative total is ~``neg_target_frac``
        of the positives (expected = ``neg_target_frac`` * #present), capped at
        ``neg_per_image``; each is hard (co-occurrence) or easy (cross-source) by
        ``neg_hard_frac``, with the other kind as fallback.
        """
        if self.cfg.max_neg_per_image <= 0 or not present:
            return []
        expected = self.cfg.neg_target_frac * len(present)
        n_neg = int(expected) + (1 if rng.random() < expected - int(expected) else 0)
        n_neg = min(n_neg, self.cfg.max_neg_per_image)

        out: List[str] = []
        chosen: Set[str] = set()
        for _ in range(n_neg):
            hard = rng.random() < self.cfg.neg_hard_frac
            cat = (self._sample_hard(present, rng, chosen) if hard
                   else self._sample_easy(present, rng, chosen))
            if cat is None:  # this kind's pool is exhausted -> try the other kind
                cat = (self._sample_easy(present, rng, chosen) if hard
                       else self._sample_hard(present, rng, chosen))
            if cat is None:
                break
            chosen.add(cat)
            out.append(cat)
        return out

    def _image_path(self, row) -> str:
        return image_path(self.cfg.source, row["image_file"])

    def _category_message(self, category: str, boxes, K) -> Dict:
        """One detect-`category` message (an empty `boxes` -> `<no_object>` negative)."""
        return {
            "style": "3d_detection",
            "label": category,
            # scale = original image size so pixel 2D anchors normalize to [0, 1];
            # K (original pixels) carries the true principal point for projection.
            "3d_boxes": BoundingBoxes3D(
                boxes, label=category,
                K=tuple(tuple(float(v) for v in r) for r in K)),
        }

    def __len__(self):
        return len(self.rows)

    def _sample_point(self, box, K, w, h, rng):
        x, y, z = box.center
        img_x = (K[0, 0] * float(x) / z + K[0, 2]) / w
        img_y = (K[1, 1] * float(y) / z + K[1, 2]) / h
        return sample_box(box.bbox_2d, [img_x, img_y], rng, sigma_frac=self.cfg.point_to_box_sigma)

    def get(self, item, rng):
        """One image -> a shared image plus a `message_list` of independent detect
        messages: one positive per present category, plus a few negatives."""
        row = self.rows[item]
        K = np.array(row["K"], dtype=np.float64).reshape(3, 3)
        width, height = int(row["width"]), int(row["height"])
        hfov, vfov = fov_from_K(K, width, height)
        present = {g["category"] for g in row["annotations"]}
        K_tuple = tuple(tuple(float(v) for v in r) for r in K)

        messages = []
        for g in row["annotations"]:
            boxes = [Box3D.from_omni3d_record(b) for b in g["boxes"]]
            category = g["category"]
            if self.cfg.point_to_box and rng.random() < self.cfg.point_to_box:
                for box in boxes:
                    msg = {
                        "style": "point_to_3d",
                        "label": category,
                        "point": self._sample_point(box, K, width, height, rng),
                        "3d_boxes": BoundingBoxes3D(
                            [box], label=category, K=K_tuple),
                    }
                    if self.cfg.no_gt_fov and rng.random() < self.cfg.no_gt_fov:
                        messages.append(msg)
                    else:
                        messages.append(dict(msg, hfov=hfov, vfov=vfov))
            else:
                if self.cfg.styles is None:
                    style = "3d_detection"
                else:
                    kinds, p = transpose_lists(self.cfg.styles.items())
                    style = np.random.choice(kinds, p=p)
                msg = {
                    "style": style,
                    "label": category,
                    "3d_boxes": BoundingBoxes3D(
                        boxes, label=category,
                        K=K_tuple),
                }
                if rng.random() < self.cfg.no_gt_fov:
                    messages.append(msg)
                else:
                    messages.append(dict(msg, hfov=hfov, vfov=vfov))

        negatives = self._sample_negatives(present, rng)
        for cat in negatives:
            boxes = BoundingBoxes3D([], label=cat, K=K_tuple)
            if self.cfg.styles is None:
                style = "3d_detection"
            else:
                kinds, p = transpose_lists(self.cfg.styles.items())
                style = np.random.choice(kinds, p=p)
            if self.cfg.no_gt_fov and rng.random() < self.cfg.no_gt_fov:
                messages.append({
                    "style": style,
                    "label": cat,
                    "3d_boxes": boxes
                })
            else:
                messages.append({
                    "style": style,
                    "label": cat,
                    "hfov": hfov,
                    "vfov": vfov,
                    "3d_boxes": boxes
                })
        rng.shuffle(messages)

        return {
            "image": self._image_path(row),
            "message_list": messages,
            "metadata": {
                "image_id": int(row["image_id"]),
                "dataset": self.cfg.source,
                "width": width,
                "height": height,
                "hfov": hfov,
                "vfov": vfov,
                "num_positives": len(present),
                "num_negatives": len(negatives),
            },
        }


# The pseudo-video distractor pool: the images of the Omni3D and wild sources
FRAME_POOL_PATH = join(DET3D_TABLES, "omni3d_image_list.txt") if DATA_HOME is not None else None
# The same pool with each image's intrinsics and size, for the multi-image distractors' fovs
IMAGE_POOL_PATH = join(DET3D_TABLES, "omni3d_image_pool") if DATA_HOME is not None else None


class Molmo3DetHfAsVideo(BaseDatasetConfig):
    """3D detection as fake videos to learn video 3D pointing"""

    @classmethod
    def download(cls, n_procs=None):
        """Write the distractor pools: every source's images relative to `DET3D_IMAGES`, as a path
        list and as a dataset that also has each image's K and size."""
        Molmo3DDetHfConfig.download(n_procs or 1)
        image_list, pools = [], []
        for source in WILD_SOURCES + OMNI3D_SOURCES:
            log.info(f"Getting images from {source}")
            rows = datasets.load_from_disk(join(DET3D_TABLES, source), keep_in_memory=False)
            paths = [image_relpath(source, x) for x in rows["image_file"]]
            image_list += paths
            pool = rows.select_columns(["K", "width", "height"])
            pools.append(pool.add_column("image", paths))

        if not exists(FRAME_POOL_PATH):
            with open(FRAME_POOL_PATH, "w") as f:
                f.write("\n".join(image_list))
        if not exists(IMAGE_POOL_PATH):
            datasets.concatenate_datasets(pools).save_to_disk(IMAGE_POOL_PATH, num_proc=n_procs)

    source: Optional[str] = None
    styles: Optional[Dict[str, float]] = None
    max_frames: int = 18
    frame_interval: float = 0.5
    sample_mode: str = "uniform"
    """How the per-example frame count is drawn: `uniform` or `power`."""
    sample_shift: float = 1.395
    """`power` only: the `c` in p(n) ~ (n + c)^-falloff. Flattens the head; 0 = plain n^-falloff."""
    sample_falloff: float = 1.833
    """`power` only: the exponent. Higher = shorter tail."""
    sample_one: bool = False

    p_multi_image: float = 0.0
    """Probability of returning a set of images instead of a pseudo-video"""
    max_multi_images: int = 4
    """Hard cap on images in a multi-image example, keep <= `model.data_formatter.max_images`"""

    def get_default_evaluator(self, n_to_log=None):
        return None

    @property
    def name(self):
        return f"det3d-as-video-{self.source}"

    def build(self, split: str):
        return Molmo3DetHfAsVideoData(self, split)


class Molmo3DetHfAsVideoData(Dataset):
    """Use pre-built source's images turned as part of pseudo-videos built w/random other images
    """

    def __init__(self, cfg: Molmo3DetHfAsVideo, split):
        self.split = split
        self.cfg = cfg
        self._load()

    def _load(self):
        # We use images from the same source to make the vidoes look a bit more realistic
        # Note its okay that the "video" might contain other objects matching the query, we
        # dont use his data to train coordiante prediction -- just box construction
        self.rows = datasets.load_from_disk(join(DET3D_TABLES, self.cfg.source), keep_in_memory=False)
        with open(FRAME_POOL_PATH) as f:
            self.frame_sources = f.read().splitlines()
        self.image_pool = None
        if self.cfg.p_multi_image:
            assert self.cfg.max_multi_images >= 2, self.cfg.max_multi_images
            self.image_pool = datasets.load_from_disk(IMAGE_POOL_PATH, keep_in_memory=False)
            assert len(self.image_pool) == len(self.frame_sources)

    def build(self, split: str):
        return Molmo3DetHfAsVideoData(self, split)

    def __repr__(self):
        return f"{self.__class__.__name__}(cfg={self.cfg}, split={self.split})"

    def __len__(self):
        return len(self.rows)

    def _sample_distractors(self, k: int, rng) -> List[int]:
        """`k` distinct indices into the frame pool."""
        # rng.choice is inefficient for a large pool since it does a full shuffle
        # use collision-sampling instead
        n_pool = len(self.frame_sources)
        k = min(k, n_pool)
        picks: List[int] = []
        seen = set()
        while len(picks) < k:
            for x in rng.randint(0, n_pool, k - len(picks)):
                x = int(x)
                if x not in seen:
                    seen.add(x)
                    picks.append(x)
        return picks

    def _frame_count_cdf(self) -> np.ndarray:
        """Normalised CDF over frame counts 1..max_frames, cached.

        Every frame costs a full crop budget, so this distribution sets the cost of the dataset.

        `uniform`  every count equally likely (mean ~max_frames/2).
        `power`    a shifted power law, p(n) ~ (n + `sample_shift`)^-`sample_falloff`. The shift
                   flattens the head so the very short videos are less dominant than a plain
                   n^-falloff, while the tail keeps the power-law exponent; `sample_shift=0`
                   recovers the plain form.
        """
        cdf = getattr(self, "_cdf_cache", None)
        if cdf is not None:
            return cdf
        n = np.arange(1, self.cfg.max_frames + 1, dtype=np.float64)
        if self.cfg.sample_mode == "uniform":
            w = np.ones_like(n)
        elif self.cfg.sample_mode == "power":
            if self.cfg.sample_shift < 0:
                raise ValueError(f"sample_shift must be >= 0, got {self.cfg.sample_shift}")
            if self.cfg.sample_falloff < 0:
                raise ValueError(f"sample_falloff must be >= 0, got {self.cfg.sample_falloff}")
            w = (n + self.cfg.sample_shift) ** -self.cfg.sample_falloff
        else:
            raise NotImplementedError(f"sample_mode={self.cfg.sample_mode!r}")
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        self._cdf_cache = cdf
        return cdf

    def _sample_n_frames(self, rng) -> int:
        """A frame count in [1, max_frames], distributed per `sample_mode`.

        Inverse-CDF rather than `rng.choice(..., p=w)`: one uniform and a binary search, and it
        needs only `rng.random()`, which both `RandomState` and `Generator` provide.
        """
        cdf = self._frame_count_cdf()
        return int(cdf.searchsorted(rng.random(), side="right")) + 1

    def _build_frames(self, row, rng):
        """(frame paths, timestamps, index of the real frame). Distractors are sampled without
        replacement so a short video can't repeat the same image."""
        n_frames = self._sample_n_frames(rng)
        n_distractors = n_frames - 1
        frames = [self.frame_sources[i] for i in self._sample_distractors(n_distractors, rng)]
        real_ix = rng.randint(0, n_frames)
        frames.insert(real_ix, image_relpath(self.cfg.source, row["image_file"]))
        timestamps = np.arange(n_frames) * self.cfg.frame_interval
        return [join(DET3D_IMAGES, x) for x in frames], timestamps, real_ix

    def _build_images(self, row, hfov, vfov, rng):
        """(image paths, per-image fovs, index of the real image)"""
        n_images = rng.randint(2, self.cfg.max_multi_images + 1)
        paths, fovs = [], []
        for i in self._sample_distractors(n_images - 1, rng):
            d = self.image_pool[i]
            K = np.array(d["K"], dtype=np.float64).reshape(3, 3)
            paths.append(join(DET3D_IMAGES, d["image"]))
            fovs.append(fov_from_K(K, int(d["width"]), int(d["height"])))
        real_ix = rng.randint(0, n_images)
        paths.insert(real_ix, self._image_path(row))
        fovs.insert(real_ix, (hfov, vfov))
        return paths, fovs, real_ix

    def _image_path(self, row) -> str:
        return image_path(self.cfg.source, row["image_file"])

    def get(self, item, rng):
        """One row -> a pseudo-video (or a set of images) plus a `message_list` of independent
        detect messages, one per present category, all pointing at the single real frame."""
        row = self.rows[item]
        K = np.array(row["K"], dtype=np.float64).reshape(3, 3)
        width, height = int(row["width"]), int(row["height"])
        hfov, vfov = fov_from_K(K, width, height)
        K_tuple = tuple(tuple(float(v) for v in r) for r in K)

        multi_image = bool(self.cfg.p_multi_image) and rng.random() < self.cfg.p_multi_image
        if multi_image:
            images, image_fovs, real_ix = self._build_images(row, hfov, vfov, rng)
            target_timestamp = None
        else:
            frames, timestamps, real_ix = self._build_frames(row, rng)
            target_timestamp = float(timestamps[real_ix])
            image_fovs = None

        messages = []
        for g in row["annotations"]:
            boxes = []
            for box in g["boxes"]:
                if multi_image:
                    box = Box3D.from_omni3d_record(box, mm_ix=real_ix)
                else:
                    box = Box3D.from_omni3d_record(box)
                    box.time = target_timestamp
                boxes.append(box)
            category = g["category"]
            if self.cfg.styles is None:
                style = "3d_detection"
            else:
                kinds, p = transpose_lists(self.cfg.styles.items())
                style = kinds[rng.choice(len(kinds), p=p)]
            msg = {
                "style": style,
                "label": category,
                "3d_boxes": BoundingBoxes3D(boxes, label=category, K=K_tuple, image_fovs=image_fovs),
            }
            # the prompt can only state one fov, so multi-image input never gets one
            if multi_image or rng.random() < 0.5:
                messages.append(msg)
            else:
                messages.append(dict(msg, hfov=hfov, vfov=vfov))

        if self.cfg.sample_one:
            messages = [messages[rng.randint(0, len(messages))]]
        metadata = {
            "image_id": int(row["image_id"]),
            "dataset": self.cfg.source,
            "width": width,
            "height": height,
            "hfov": hfov,
            "vfov": vfov,
            "num_positives": len({g["category"] for g in row["annotations"]}),
        }
        if multi_image:
            return {
                "image": images,
                "message_list": messages,
                "metadata": dict(metadata, num_images=len(images), target_image_ix=real_ix),
            }
        return {
            # Every frame is resized to the *target* image's resolution, so the frame size the
            # encoder normalizes by is the one K and bbox_2d are expressed in. The distractors
            # get squashed to that shape, which is fine -- they carry no boxes.
            "video": ImageFilesAsVideo(frames, timestamps, frame_size=(width, height)),
            "message_list": messages,
            "metadata": dict(metadata, num_frames=len(frames), target_frame_ix=real_ix,
                             target_timestamp=target_timestamp),
        }
