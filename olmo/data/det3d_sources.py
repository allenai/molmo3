"""Annotations and images of the 3D box datasets, and the per-source training tables.

Images live under `DET3D_IMAGES`, laid out as the `data/` folder of 3D-MOOD / WildDet3D, which
the annotations' `file_path`s are relative to:

    KITTI_object/ nuScenes/ SUNRGBD/ ARKitScenes/ hypersim/ objectron/   (Omni3D)
    in_the_wild/images/{coco_train,coco_val,obj365_train,obj365_val,v3det_train}/   (WildDet3D)
    cubifyanything/data/CubifyAnything/train/  3eed/3eed_dataset/  foundationpose/images_jpg/gso/
"""
import json
import logging
import math
import os
from collections import Counter, defaultdict
from os.path import basename, exists, join
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from olmo.data.dataset import DATA_HOME
from olmo.data.download_urls import fetch, fetch_coco_images

log = logging.getLogger(__name__)

DET3D_HOME = join(DATA_HOME, "det3d") if DATA_HOME is not None else None
DET3D_IMAGES = join(DET3D_HOME, "images") if DATA_HOME is not None else None
"""The 3D-MOOD `data/` layout the annotations' image paths are relative to"""
DET3D_TABLES = join(DET3D_HOME, "tables") if DATA_HOME is not None else None
"""One HF dataset per training source, built by `build_tables`"""

OMNI3D_JSON_URL = "https://dl.fbaipublicfiles.com/omni3d_data/Omni3D_json.zip"
OMNI3D_ANNOTATIONS = join(DET3D_HOME, "omni3d", "datasets", "Omni3D") if DATA_HOME is not None else None
OMNI3D_SOURCES = ["Hypersim", "nuScenes", "ARKitScenes", "KITTI", "Objectron", "SUNRGBD"]
OMNI3D_IMAGE_DIRS = {"Hypersim": "hypersim", "nuScenes": "nuScenes", "ARKitScenes": "ARKitScenes",
                     "KITTI": "KITTI_object", "Objectron": "objectron", "SUNRGBD": "SUNRGBD"}

WILD_REPO = "allenai/WildDet3D-Data"
WILD_BENCH_REPO = "allenai/WildDet3D-Bench"
WILD_HOME = join(DET3D_HOME, "wilddet3d") if DATA_HOME is not None else None
WILD_BENCH_HOME = join(DET3D_HOME, "wilddet3d_bench") if DATA_HOME is not None else None
WILD_SOURCES = ["Wild_synth", "Wild_human", "Wild_v3det_synth", "Wild_v3det_human"]
WILD_FILES = {"Wild_synth": "InTheWild_v3_train_synthetic.json",
              "Wild_human": "InTheWild_v3_train_human.json",
              "Wild_v3det_synth": "InTheWild_v3_v3det_synthetic.json",
              "Wild_v3det_human": "InTheWild_v3_v3det_human.json"}
WILD_IMAGES = join(DET3D_IMAGES, "in_the_wild", "images") if DATA_HOME is not None else None
# The Objects365 v1 images WildDet3D renamed to `obj365_<split>_<id>.jpg`, from its authors' mirror
OBJ365_MIRROR = "weikaih/WildDet3D-Obj365-images"
COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

EXTRA_SOURCES = ["CubifyAnything", "3EED", "FoundationPose"]
SOURCES = OMNI3D_SOURCES + WILD_SOURCES + EXTRA_SOURCES


def source_annotations(source: str) -> str:
    """The Omni3D-format train annotations of a training source"""
    if source in OMNI3D_SOURCES:
        return join(OMNI3D_ANNOTATIONS, f"{source}_train.json")
    if source in WILD_SOURCES:
        return join(WILD_HOME, "annotations", WILD_FILES[source])
    from olmo.data.det3d_converters import EXTRA_ANNOTATIONS
    return EXTRA_ANNOTATIONS[source]


def image_relpath(source: str, image_file: str) -> str:
    """A table row's `image_file` relative to `DET3D_IMAGES` (wild sources sit under in_the_wild)"""
    return join("in_the_wild", image_file) if source in WILD_SOURCES else image_file


def image_path(source: str, image_file: str) -> str:
    return join(DET3D_IMAGES, image_relpath(source, image_file))


def require_dirs(dirs: List[str], instructions: str):
    from olmo.data.video_datasets import require_files
    require_files([join(DET3D_IMAGES, d) for d in dirs], instructions)


def download_omni3d(images=True):
    """Omni3D's annotations, and a check that its images were set up by hand"""
    fetch(OMNI3D_JSON_URL, join(DET3D_HOME, "omni3d"), join("datasets", "Omni3D", "SUNRGBD_test.json"))
    if images:
        require_dirs(list(OMNI3D_IMAGE_DIRS.values()), (
            "Set up Omni3D's six datasets as described in "
            "https://github.com/facebookresearch/omni3d/blob/main/DATA.md (KITTI and nuScenes need "
            f"an account) and put the contents of its `datasets/` folder in {DET3D_IMAGES}."))


def download_wild_images(splits=("coco_train", "coco_val", "obj365_train", "obj365_val", "v3det_train")):
    """WildDet3D's images: COCO's from cocodataset.org, Objects365's from WildDet3D's mirror, V3Det
    by hand"""
    from olmo.data.video_datasets import hf_snapshot
    os.makedirs(WILD_IMAGES, exist_ok=True)
    coco_home = join(os.environ["MOLMO_DATA_DIR"], "images", "coco")
    for split, coco in [("coco_train", "train2017"), ("coco_val", "val2017")]:
        if split in splits and not exists(join(WILD_IMAGES, split)):
            fetch_coco_images(coco_home, coco)
            os.symlink(join(coco_home, coco), join(WILD_IMAGES, split))
    for split in ["obj365_train", "obj365_val"]:
        if split in splits and not exists(join(WILD_IMAGES, split)):
            tmp = join(WILD_IMAGES, f"_{split}")
            hf_snapshot(OBJ365_MIRROR, tmp, allow_patterns=[f"{split}.tar"])
            fetch_local_tar(join(tmp, f"{split}.tar"), tmp)
            os.rename(join(tmp, split.split("_")[1]), join(WILD_IMAGES, split))
    if "v3det_train" in splits:
        require_dirs([join("in_the_wild", "images", "v3det_train")], (
            "Download V3Det's train images from https://v3det.openxlab.org.cn/ and put (or link) "
            f"its `images/` folder (one folder per category) at "
            f"{join(WILD_IMAGES, 'v3det_train')}."))


def fetch_local_tar(path: str, out_dir: str):
    import tarfile
    log.info(f"Extracting {path}")
    with tarfile.open(path) as t:
        t.extractall(out_dir)
    os.remove(path)


def download_wild(n_procs=1):
    """WildDet3D's train annotations and the SAM2 masks of its Objects365 / V3Det images"""
    from olmo.data.video_datasets import hf_snapshot
    if not exists(join(WILD_HOME, "masks", "v3det", "v3det_2023_v1_masks_all.json")):
        hf_snapshot(WILD_REPO, WILD_HOME, n_procs,
                    allow_patterns=[f"annotations/{f}" for f in WILD_FILES.values()] + ["masks/*"])


def coco_mask_files() -> List[Tuple[str, str]]:
    """(image folder, annotation file) of the official COCO and LVIS masks of WildDet3D's images"""
    from olmo.data.academic_datasets import ACADEMIC_DATASETS
    from olmo.data.coco_train_data import LVIS_TRAIN_URL
    lvis_dir = join(ACADEMIC_DATASETS, "lvis")
    fetch(LVIS_TRAIN_URL, lvis_dir, "lvis_v1_train.json")
    coco_dir = join(DET3D_HOME, "coco")
    fetch(COCO_ANNOTATIONS_URL, coco_dir, join("annotations", "instances_train2017.json"))
    return [
        ("coco_train", join(lvis_dir, "lvis_v1_train.json")),
        ("coco_train", join(coco_dir, "annotations", "instances_train2017.json")),
        ("v3det_train", join(WILD_HOME, "masks", "v3det", "v3det_2023_v1_masks_all.json")),
        ("obj365_train", join(WILD_HOME, "masks", "obj365", "obj365_train_with_masks.json")),
        # As trained: the val images were looked up in the train masks (no train source uses them)
        ("obj365_val", join(WILD_HOME, "masks", "obj365", "obj365_train_with_masks.json")),
    ]


# ---------------------------------------------------------------------------------------------
# Training tables (was `create_data/build_molmo3d_det.py`)
# ---------------------------------------------------------------------------------------------

def get_2d_bbox(anno: Dict, image_w: int, image_h: int) -> List[float]:
    """xyxy 2D box clipped to the image (prefer trunc -> proj -> tight -> bbox), as WildDet3D's
    `trunc_2D_boxes=True` default"""
    if "bbox2D_trunc" in anno and anno["bbox2D_trunc"][0] != -1:
        bb = anno["bbox2D_trunc"]
    elif "bbox2D_proj" in anno and anno["bbox2D_proj"][0] != -1:
        bb = anno["bbox2D_proj"]
    elif "bbox2D_tight" in anno and anno["bbox2D_tight"][0] != -1:
        bb = anno["bbox2D_tight"]
    else:
        bx, by, bw, bh = anno["bbox"]
        bb = [bx, by, bx + bw, by + bh]
    return [
        max(0.0, min(image_w, float(bb[0]))),
        max(0.0, min(image_h, float(bb[1]))),
        max(0.0, min(image_w, float(bb[2]))),
        max(0.0, min(image_h, float(bb[3]))),
    ]


def _should_keep(anno: dict) -> bool:
    """A valid 3D box in front of the camera, with positive dimensions and a 2D box"""
    if not anno.get("valid3D", False):
        return False
    if anno.get("behind_camera", False):
        return False
    if "R_cam" not in anno or "bbox3D_cam" not in anno:
        return False
    if "dimensions" not in anno or "center_cam" not in anno:
        return False
    if float(anno["center_cam"][2]) <= 0:
        return False
    dims = anno["dimensions"]
    if dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0:
        return False
    if not (("bbox2D_trunc" in anno and anno["bbox2D_trunc"][0] != -1)
            or ("bbox2D_proj" in anno and anno["bbox2D_proj"][0] != -1)
            or ("bbox2D_tight" in anno and anno["bbox2D_tight"][0] != -1)
            or "bbox" in anno):
        return False
    return True


def _box_record(anno: Dict, width: int, height: int) -> Dict:
    R = np.array(anno["R_cam"], dtype=np.float64).reshape(3, 3)
    return {
        "center_cam": [float(v) for v in anno["center_cam"]],
        "dimensions": [float(v) for v in anno["dimensions"]],
        "R_cam": [[float(v) for v in row] for row in R],
        "bbox2D": get_2d_bbox(anno, width, height),
    }


def _box_to_rle(box, image_w: int, image_h: int) -> Dict:
    from pycocotools import mask as mask_utils
    x_min, y_min, x_max, y_max = box
    polygon = [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]
    return mask_utils.frPyObjects([polygon], image_h, image_w)[0]


def match_masks_to_boxes(boxes, masks, image_w: int, image_h: int) -> List[Optional[Tuple[Dict, float]]]:
    """Hungarian-match each xyxy box to at most one of `masks` (COCO segmentations), maximizing
    the total box/mask IoU; `None` where no mask is left"""
    from pycocotools import mask as mask_utils
    from scipy.optimize import linear_sum_assignment
    from olmo.util import ann_to_rle
    n = len(boxes)
    if n == 0 or not masks:
        return [None] * n
    mask_rles = [ann_to_rle(m, size=(image_w, image_h)) for m in masks]
    box_rles = [_box_to_rle(b, image_w, image_h) for b in boxes]
    ious = np.asarray(mask_utils.iou(box_rles, mask_rles, [0] * len(mask_rles)))
    row_ind, col_ind = linear_sum_assignment(-ious)
    matched: List[Optional[Tuple[Dict, float]]] = [None] * n
    for r, c in zip(row_ind, col_ind):
        matched[r] = (mask_rles[c], float(ious[r, c]))
    return matched


def load_mask_source() -> Dict[str, Dict[Tuple[str, str], List[Dict]]]:
    """{image folder: {(image file name, category): [annotations]}} of the COCO / LVIS / SAM2 masks"""
    mask_data = {}
    for src, file in coco_mask_files():
        src_mapping = defaultdict(list)
        log.info(f"Loading masks {file}...")
        with open(file) as f:
            data = json.load(f)
        cats = {c["id"]: c["name"] for c in data["categories"]}
        images = {c["id"]: c for c in data["images"]}
        for anno in data["annotations"]:
            img = images[anno["image_id"]]
            if "coco_url" in img:
                image_id = basename(img["coco_url"])
            elif "file_name" in img:
                image_id = basename(img["file_name"])
            else:
                raise ValueError()
            src_mapping[(image_id, cats[anno["category_id"]])].append(anno)
        if src not in mask_data:
            mask_data[src] = src_mapping
        else:
            cur = mask_data[src]
            for k, v in src_mapping.items():
                if k not in cur:
                    cur[k] = v
                else:
                    cur[k] += v
    return mask_data


def build_source(path: str, mask_source=None, max_boxes: Optional[int] = None):
    """(records, cooccur, vocab) of one source: a row per image with its positive category groups,
    the category co-occurrence counts and vocabulary (for sampling negatives at train time)"""
    with open(path) as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    categories = {c["id"]: c["name"] for c in data["categories"]}
    img_to_annos: Dict[int, List[Dict]] = defaultdict(list)
    for anno in data["annotations"]:
        img_to_annos[anno["image_id"]].append(anno)

    cooccur: Dict[str, Counter] = defaultdict(Counter)
    vocab: Set[str] = set()
    records: List[Dict] = []
    for img_id, annos in img_to_annos.items():
        img = images.get(img_id)
        if img is None or "K" not in img:
            continue
        width, height = img["width"], img["height"]

        by_cat: Dict[int, List[Dict]] = defaultdict(list)
        for a in annos:
            if _should_keep(a):
                by_cat[a["category_id"]].append(a)
        if not by_cat:
            continue

        present, cat_groups = set(), []
        for cid, cas in by_cat.items():
            cname = categories.get(cid, "object")
            present.add(cname)
            vocab.add(cname)
            cas = sorted(cas, key=lambda a: float(a["center_cam"][2]))   # near-to-far
            if max_boxes:
                cas = cas[:max_boxes]
            boxes = [_box_record(a, width, height) for a in cas]

            if mask_source is not None:
                file_path = img["file_path"]
                candidates = mask_source.get(file_path.split("/")[1], {}).get((basename(file_path), cname), [])
                matched = match_masks_to_boxes([b["bbox2D"] for b in boxes],
                                               [x["segmentation"] for x in candidates], width, height)
                for b, m in zip(boxes, matched):
                    if m is not None:
                        b["mask2D"] = m[0]

            cat_groups.append({
                "category": cname,
                "category_id": int(cid),
                "n_boxes": len(cas),
                "boxes": boxes,
            })
        for c1 in present:
            for c2 in present:
                if c1 != c2:
                    cooccur[c1][c2] += 1

        K = np.array(img["K"], dtype=np.float64).reshape(3, 3)
        records.append({
            "image_id": int(img_id),
            "image_file": img.get("file_path") or img.get("file_name", ""),
            "width": int(width),
            "height": int(height),
            "K": [[float(v) for v in row] for row in K],
            "annotations": cat_groups,
        })
    return records, {a: dict(c) for a, c in cooccur.items()}, sorted(vocab)


def build_tables(sources=SOURCES, n_procs=1):
    """Build `DET3D_TABLES/<source>` for each source (wild sources with their masks), with its
    `cooccurrence.json`, and `DET3D_TABLES/vocab.json`, the union of every source's vocabulary"""
    import datasets
    mask_source = None
    per_source_vocab = {}
    for name in sources:
        out = join(DET3D_TABLES, name)
        if exists(join(out, "cooccurrence.json")):
            with open(join(out, "cooccurrence.json")) as f:
                per_source_vocab[name] = json.load(f)["vocab"]
            continue
        if name in WILD_SOURCES and mask_source is None:
            mask_source = load_mask_source()
        log.info(f"Building 3D box table {name}")
        records, cooccur, vocab = build_source(
            source_annotations(name), mask_source if name in WILD_SOURCES else None)
        per_source_vocab[name] = vocab
        tmp = out + ".tmp"
        datasets.Dataset.from_list(records).save_to_disk(tmp, num_proc=n_procs if n_procs > 1 else None)
        with open(join(tmp, "cooccurrence.json"), "w") as f:
            json.dump({"vocab": vocab, "cooccur": cooccur}, f)
        os.rename(tmp, out)
    if set(sources) == set(SOURCES):
        all_vocab = sorted(set().union(*per_source_vocab.values()))
        with open(join(DET3D_TABLES, "vocab.json"), "w") as f:
            json.dump({"all": all_vocab, "per_source": per_source_vocab}, f)
