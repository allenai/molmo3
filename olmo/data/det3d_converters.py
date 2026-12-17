"""Rebuild the Omni3D-format annotations and images of the CubifyAnything (CA-1M), 3EED and
FoundationPose 3D box sources from their public releases.

Ported from WildDet3D's `scripts/data_prep` (https://github.com/allenai/WildDet3D), which made the
annotations we trained on; detection annotations only (no depth maps or referring expressions).
"""
import io
import json
import logging
import os
import random
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from os.path import exists, join
from typing import Dict, List, Optional

import numpy as np

from olmo.data.det3d_sources import DET3D_HOME, DET3D_IMAGES

log = logging.getLogger(__name__)

EXTRA_ANNOTATIONS = {
    "CubifyAnything": join(DET3D_IMAGES, "cubifyanything", "annotations", "CubifyAnything_train.json"),
    "3EED": join(DET3D_IMAGES, "3eed", "annotations", "3EED_det_train.json"),
    "FoundationPose": join(DET3D_IMAGES, "foundationpose", "annotations", "FoundationPose_train.json"),
} if DET3D_IMAGES is not None else None


def _write_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def _box_corners(center, dimensions, R) -> List:
    """The 8 corners of a box (Omni3D `[w, h, l]` dimensions, local X=l, Y=h, Z=w) in the camera"""
    w, h, l = dimensions
    corners_local = np.array([
        [l / 2, h / 2, -w / 2], [l / 2, h / 2, w / 2], [-l / 2, h / 2, -w / 2], [-l / 2, h / 2, w / 2],
        [l / 2, -h / 2, -w / 2], [l / 2, -h / 2, w / 2], [-l / 2, -h / 2, -w / 2], [-l / 2, -h / 2, w / 2],
    ])
    return ((np.array(R) @ corners_local.T).T + np.array(center)).tolist()


def _box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _project_box(corners_3d, K, img_w, img_h):
    """(projected 2D box, projected box clipped to the image or None); (None, None) if a corner is
    behind the camera"""
    corners = np.array(corners_3d)
    if np.any(corners[:, 2] <= 0):
        return None, None
    projected = np.array(K) @ corners.T
    projected_2d = projected[:2, :] / projected[2:, :]
    px1, py1 = float(projected_2d[0].min()), float(projected_2d[1].min())
    px2, py2 = float(projected_2d[0].max()), float(projected_2d[1].max())
    proj = [px1, py1, px2, py2]
    tx1, ty1, tx2, ty2 = max(0.0, px1), max(0.0, py1), min(float(img_w), px2), min(float(img_h), py2)
    if tx2 <= tx1 or ty2 <= ty1:
        return proj, None
    return proj, [tx1, ty1, tx2, ty2]


def _truncation(proj, trunc) -> float:
    area_proj = _box_area(proj)
    return max(0.0, 1.0 - _box_area(trunc) / area_proj) if area_proj > 0 else 0.0


# ---------------------------------------------------------------------------------------------
# 3EED (`threeeed/convert_3eed_to_omni3d.py`)
# ---------------------------------------------------------------------------------------------

THREEEED_REPO = "RRRong/3EED"
THREEEED_CATEGORIES = [
    {"id": 0, "name": "car", "supercategory": "vehicle"},
    {"id": 1, "name": "pedestrian", "supercategory": "person"},
    {"id": 2, "name": "bus", "supercategory": "vehicle"},
    {"id": 3, "name": "truck", "supercategory": "vehicle"},
    {"id": 4, "name": "othervehicle", "supercategory": "vehicle"},
    {"id": 5, "name": "cyclist", "supercategory": "person"},
]
# vis4d box-local (OpenCV: X=length, Y=height down, Z=width) -> 3EED box-local (X=length, Y=width, Z=up)
_P_VIS4D_TO_3EED = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _3eed_box(bbox_3d, class_name, E_w2c, K, img_w, img_h) -> Dict:
    bbox_3d = np.array(bbox_3d, dtype=np.float64)
    length, width, height = bbox_3d[3], bbox_3d[4], bbox_3d[5]
    c, s = np.cos(bbox_3d[6]), np.sin(bbox_3d[6])   # yaw only, as 3EED uses its boxes
    R_world = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    center_cam = E_w2c[:3, :3] @ bbox_3d[:3] + E_w2c[:3, 3]
    R_cam = E_w2c[:3, :3] @ R_world @ _P_VIS4D_TO_3EED
    dimensions = [float(width), float(height), float(length)]
    is_behind = center_cam[2] <= 0
    corners = _box_corners(center_cam.tolist(), dimensions, R_cam)
    proj2d, trunc2d, truncation = [-1, -1, -1, -1], [-1, -1, -1, -1], -1.0
    if not is_behind:
        proj, trunc = _project_box(corners, K, img_w, img_h)
        if proj is not None:
            proj2d = proj
        if trunc is not None:
            trunc2d = trunc
            truncation = _truncation(proj2d, trunc2d)
    cat_name = class_name.lower()
    return {
        "center_cam": center_cam.tolist(),
        "dimensions": dimensions,
        "R_cam": R_cam.tolist(),
        "bbox3D_cam": corners,
        "bbox2D_proj": proj2d,
        "bbox2D_trunc": trunc2d,
        "bbox2D_tight": [-1, -1, -1, -1],
        "behind_camera": bool(is_behind),
        "truncation": truncation,
        "visibility": -1,
        "lidar_pts": -1,
        "segmentation_pts": -1,
        "depth_error": -1,
        "valid3D": not is_behind,
        "category_id": {c["name"]: c["id"] for c in THREEEED_CATEGORIES}.get(cat_name, -1),
        "category_name": cat_name,
    }


def _3eed_objects(meta) -> List:
    """(bbox_3d, class) of a frame's targets and other objects, without repeats (by center)"""
    seen, objects = set(), []
    for obj in meta["ground_info"]:
        key = tuple(round(x, 3) for x in obj["bbox_3d"][:3])
        if key not in seen:
            seen.add(key)
            objects.append((obj["bbox_3d"], obj["class"]))
        for other in obj.get("others", []):
            key = tuple(round(x, 3) for x in other["bbox_3d_other"][:3])
            if key not in seen:
                seen.add(key)
                objects.append((other["bbox_3d_other"], other["class_other"]))
    return objects


def convert_3eed(data_dir: str, split="train", dataset_id=10) -> Dict:
    """3EED's `split` (waymo, drone and quad frames) as Omni3D annotations; `data_dir` is the
    extracted `3eed_dataset` folder"""
    images, annotations = [], []
    for platform in ["waymo", "drone", "quad"]:
        with open(join(data_dir, "splits", f"{platform}_{split}.txt")) as f:
            sequences = [line.strip() for line in f if line.strip()]
        img_w, img_h = (1920, 1280) if platform == "waymo" else (1280, 800)
        for seq_name in sequences:
            seq_dir = join(data_dir, platform, seq_name)
            if not exists(seq_dir):
                continue
            for frame_name in sorted(d for d in os.listdir(seq_dir) if os.path.isdir(join(seq_dir, d))):
                frame_dir = join(seq_dir, frame_name)
                if not exists(join(frame_dir, "meta_info.json")) or not exists(join(frame_dir, "image.jpg")):
                    continue
                with open(join(frame_dir, "meta_info.json")) as f:
                    meta = json.load(f)
                K = np.array(meta["image_intrinsic"])
                if K.shape == (3, 4):
                    K = K[:, :3]
                E = np.array(meta["image_extrinsic"], dtype=np.float64)
                if platform == "waymo":
                    axis_tf = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
                                       dtype=np.float64)
                    E = axis_tf @ np.linalg.inv(E)
                image_id = len(images)
                images.append({
                    "id": image_id,
                    "file_path": join("3eed/3eed_dataset", platform, seq_name, frame_name, "image.jpg"),
                    "height": img_h,
                    "width": img_w,
                    "K": K.tolist(),
                    "src_90_rotate": 0,
                    "src_flagged": False,
                    "dataset_id": dataset_id,
                    "platform": platform,
                    "sequence": seq_name,
                    "frame": frame_name,
                })
                for bbox_3d, cls_name in _3eed_objects(meta):
                    ann = _3eed_box(bbox_3d, cls_name, E, K.tolist(), img_w, img_h)
                    ann["id"] = len(annotations)
                    ann["image_id"] = image_id
                    ann["dataset_id"] = dataset_id
                    annotations.append(ann)
    return {"images": images, "annotations": annotations, "categories": THREEEED_CATEGORIES}


def prepare_3eed(n_procs=1):
    """Fetch 3EED's release into `DET3D_IMAGES/3eed` and convert its train split"""
    from olmo.data.video_datasets import hf_snapshot
    out = EXTRA_ANNOTATIONS["3EED"]
    if exists(out):
        return
    home = join(DET3D_IMAGES, "3eed")
    data_dir = join(home, "3eed_dataset")
    if not exists(join(data_dir, "splits")):
        hf_snapshot(THREEEED_REPO, home, n_procs, allow_patterns=["3eed_dataset.zip"])
        log.info("Extracting 3eed_dataset.zip")
        with zipfile.ZipFile(join(home, "3eed_dataset.zip")) as z:
            z.extractall(home, [x for x in z.namelist() if x.startswith("3eed_dataset/")])
        os.remove(join(home, "3eed_dataset.zip"))
    log.info("Converting 3EED")
    _write_json(convert_3eed(data_dir), out)


# ---------------------------------------------------------------------------------------------
# CubifyAnything / CA-1M (`ca1m/convert_ca1m_to_omni3d.py`)
# ---------------------------------------------------------------------------------------------

CA1M_LIST_URL = "https://raw.githubusercontent.com/apple/ml-cubifyanything/main/data/train.txt"
CA1M_STRUCTURAL = {"wall", "floor", "ceiling", "door_frame", "door frame"}
CA1M_FRAME_INTERVAL = 10
CA1M_DATASET_ID = 200
CA1M_REMOVED = os.path.join(os.path.dirname(__file__), "ca1m_removed_frames.json")
"""Frames left out of the annotations we trained on (after conversion; the reason was not recorded)"""


def convert_ca1m_tar(tar_path: str, image_dir: str, split="train") -> List:
    """Every 10th frame of a CA-1M capture: writes its images as JPEGs under
    `image_dir/<video>/<timestamp>.jpg` and returns (Omni3D image, annotations) per frame, without
    ids"""
    from PIL import Image
    video_id = os.path.basename(tar_path)[:-len(".tar")].split("-")[-1]
    images = []
    with tarfile.open(tar_path, "r") as tf:
        members_by_ts = defaultdict(dict)
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name_parts = member.name.split("/", 1)   # {video}/{timestamp}.{sensor}/{file}
            if len(name_parts) < 2:
                continue
            dot_idx = name_parts[1].find(".")
            if dot_idx < 0:
                continue
            timestamp, rest = name_parts[1][:dot_idx], name_parts[1][dot_idx + 1:]
            if timestamp == "world" or rest.startswith("_"):
                continue
            members_by_ts[timestamp][rest] = member
        for ts in sorted(members_by_ts, key=int)[::CA1M_FRAME_INTERVAL]:
            mmap = members_by_ts[ts]
            if not all(k in mmap for k in ["wide/image.png", "wide/instances.json", "wide/image/K.json"]):
                continue
            K = np.array(json.loads(tf.extractfile(mmap["wide/image/K.json"]).read())).reshape(3, 3).tolist()
            img = Image.open(io.BytesIO(tf.extractfile(mmap["wide/image.png"]).read()))
            img_w, img_h = img.size
            os.makedirs(join(image_dir, video_id), exist_ok=True)
            img.save(join(image_dir, video_id, f"{ts}.jpg"), "JPEG", quality=95)
            image = {
                "width": img_w,
                "height": img_h,
                "file_path": join("cubifyanything", "data", "CubifyAnything", split, video_id, f"{ts}.jpg"),
                "K": K,
                "src_90_rotate": 0,
                "src_flagged": False,
                "incomplete": False,
            }
            anns = []
            for inst in json.loads(tf.extractfile(mmap["wide/instances.json"]).read()):
                pos, scale = inst["position"], inst["scale"]
                is_behind = pos[2] <= 0
                dims = [scale[2], scale[1], scale[0]]   # CA-1M [l, h, w] -> Omni3D [w, h, l]
                proj = inst.get("box_2d_proj", [-1, -1, -1, -1])
                trunc = inst.get("box_2d_rend", [-1, -1, -1, -1])
                truncation = -1.0
                if not is_behind and trunc != [-1, -1, -1, -1] and proj != [-1, -1, -1, -1]:
                    truncation = _truncation(proj, trunc)
                anns.append({
                    "behind_camera": is_behind,
                    "truncation": truncation,
                    "bbox2D_tight": [-1, -1, -1, -1],
                    "visibility": -1.0,
                    "segmentation_pts": -1,
                    "lidar_pts": -1,
                    "valid3D": True,
                    "category_name": inst["category"],
                    "dataset_id": CA1M_DATASET_ID,
                    "bbox2D_proj": proj,
                    "depth_error": -1,
                    "bbox2D_trunc": trunc,
                    "center_cam": pos,
                    "dimensions": dims,
                    "R_cam": inst["R"],
                    "bbox3D_cam": _box_corners(pos, dims, inst["R"]),
                })
            images.append((image, anns))
    return images


def merge_ca1m(per_tar: List[List], removed=frozenset(), split="train") -> Dict:
    """Omni3D annotations of the converted captures (in tar order), without structural labels or
    the images whose file paths are in `removed`. Ids count every frame and annotation (structural
    labels and removed images included) and categories every kept label, as in our annotations."""
    images, annotations = [], []
    for frames in per_tar:
        for image, anns in frames:
            img_id = len(images)
            images.append(dict(image, id=img_id, dataset_id=CA1M_DATASET_ID))
            for ann in anns:
                annotations.append(dict(ann, id=len(annotations), image_id=img_id))
    annotations = [a for a in annotations if a["category_name"] not in CA1M_STRUCTURAL]
    names = sorted({a["category_name"] for a in annotations})
    cat_ids = {name: i for i, name in enumerate(names)}
    for a in annotations:
        a["category_id"] = cat_ids[a["category_name"]]
    removed_ids = {x["id"] for x in images if x["file_path"] in removed}
    return {
        "info": {"id": CA1M_DATASET_ID, "source": "CubifyAnything",
                 "name": f"CubifyAnything {split.capitalize()}", "split": split.capitalize(),
                 "version": "1.0", "url": "https://apple.github.io/ml-cubifyanything/"},
        "categories": [{"id": i, "name": name, "supercategory": "object"} for i, name in enumerate(names)],
        "images": [x for x in images if x["id"] not in removed_ids],
        "annotations": [a for a in annotations if a["image_id"] not in removed_ids],
    }


def _ca1m_tar(url: str, tar_dir: str, image_dir: str) -> str:
    """Convert one CA-1M capture into `tar_dir/<capture>.json`, fetching its tar if needed and
    deleting it afterwards; returns the json's path"""
    name = url.split("/")[-1]
    out = join(tar_dir, name[:-len(".tar")] + ".json")
    if exists(out):
        return out
    tar = join(tar_dir, name)
    if not exists(tar):
        import requests
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tar + ".tmp", "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 22):
                    f.write(chunk)
        os.replace(tar + ".tmp", tar)
    _write_json(convert_ca1m_tar(tar, image_dir), out)
    os.remove(tar)
    return out


def prepare_ca1m(n_procs=1):
    """Download and convert CA-1M's train captures (3,117 tars, ~1.7TB, each deleted once
    converted) into `DET3D_IMAGES/cubifyanything`"""
    import requests
    out = EXTRA_ANNOTATIONS["CubifyAnything"]
    if exists(out):
        return
    home = join(DET3D_IMAGES, "cubifyanything")
    tar_dir = join(DET3D_HOME, "ca1m_frames")
    os.makedirs(tar_dir, exist_ok=True)
    urls = sorted(x.strip() for x in requests.get(CA1M_LIST_URL, timeout=60).text.splitlines() if x.strip())
    image_dir = join(home, "data", "CubifyAnything", "train")
    log.info(f"Converting {len(urls)} CA-1M captures")
    with ProcessPoolExecutor(max(n_procs, 1)) as pool:
        files = list(pool.map(_ca1m_tar, urls, [tar_dir] * len(urls), [image_dir] * len(urls)))
    per_tar = []
    for file in files:
        with open(file) as f:
            per_tar.append(json.load(f))
    with open(CA1M_REMOVED) as f:
        removed = {join("cubifyanything", "data", "CubifyAnything", "train", x) for x in json.load(f)["frames"]}
    _write_json(merge_ca1m(per_tar, removed), out)


# ---------------------------------------------------------------------------------------------
# FoundationPose GSO renderings (`foundationpose/{extract_foundationpose,convert_gso_to_3dbbox,
# convert_foundationpose_fast}.py`)
# ---------------------------------------------------------------------------------------------

FP_CATEGORIES_URL = ("https://raw.githubusercontent.com/allenai/WildDet3D/main/scripts/data_prep/"
                     "foundationpose/gso_qwen_classifications_v2.json")
FP_IMG_W, FP_IMG_H = 640, 480
# FoundationPose box-local -> vis4d box-local
_P_FP_TO_VIS4D = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
# OpenGL -> OpenCV camera: negate Y and Z
_F = np.diag([1.0, -1.0, -1.0])
_FP_FILES = {"rgb": ("images", ".png"), "distance_to_image_plane": ("depth", ".npy"),
             "camera_params": ("camera_params", ".json")}


def _fp_target(path: str) -> Optional[str]:
    """Where a file of a FoundationPose GSO zip goes in the extracted layout (only the files the
    conversion reads)"""
    parts = path.split("/")
    if len(parts) < 3 or not parts[1].startswith("scene_") or path.endswith("/"):
        return None
    base = f"{parts[0]}_{parts[1]}"
    if len(parts) >= 5 and parts[3].startswith("RenderProduct"):
        stem = f"{base}_cam_{0 if parts[3] == 'RenderProduct_Replicator' else 1}"
        kind, filename = parts[4], parts[5] if len(parts) > 5 else ""
        if kind in _FP_FILES and filename.endswith(_FP_FILES[kind][1]):
            return f"{_FP_FILES[kind][0]}/gso/{stem}{_FP_FILES[kind][1]}"
        if kind == "instance_segmentation":
            if filename.endswith(".png"):
                return f"masks/gso/{stem}.png"
            if "mapping" in filename and filename.endswith(".json") and "semantics" not in filename:
                return f"annotations/instance_mappings/gso/{stem}_mapping.json"
        return None
    if parts[-1] == "states.json":
        return f"scene_data/gso/{base}_states.json"
    return None


def extract_foundationpose_zip(zip_path: str, out_dir: str):
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = _fp_target(name)
            if target is not None:
                os.makedirs(os.path.dirname(join(out_dir, target)), exist_ok=True)
                with z.open(name) as src, open(join(out_dir, target), "wb") as dst:
                    dst.write(src.read())


def _rotation_to_quaternion(R):
    """[qw, qx, qy, qz] of a rotation matrix (Shepperd's method)"""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def fp_boxes(base_dir: str, stem: str, categories: Dict, min_mask_pixels=100) -> Optional[Dict]:
    """The 3D boxes of one rendering, fit to its depth inside each object's mask, in the object's
    frame (WildDet3D's step 2); None if it has none"""
    from PIL import Image
    paths = [join(base_dir, "masks", "gso", f"{stem}.png"), join(base_dir, "depth", "gso", f"{stem}.npy"),
             join(base_dir, "camera_params", "gso", f"{stem}.json"),
             join(base_dir, "annotations", "instance_mappings", "gso", f"{stem}_mapping.json")]
    if not all(exists(p) for p in paths):
        return None
    mask = np.array(Image.open(paths[0]))
    depth = np.load(paths[1])
    with open(paths[2]) as f:
        cam = json.load(f)
    with open(paths[3]) as f:
        mapping = json.load(f)
    scene_path = join(base_dir, "scene_data", "gso", f"{stem.rsplit('_', 2)[0]}_states.json")
    if not exists(scene_path):
        return None
    with open(scene_path) as f:
        scene_data = json.load(f)

    V = np.array(cam["cameraViewTransform"]).reshape(4, 4)
    P = np.array(cam["cameraProjection"]).reshape(4, 4)
    w_img, h_img = cam["renderProductResolution"]
    fx, fy = P[0, 0] * w_img / 2.0, P[1, 1] * h_img / 2.0
    cx, cy = w_img / 2.0, h_img / 2.0
    V_3x3, V_t, V_inv = V[:3, :3], V[3, :3], np.linalg.inv(V)

    boxes3d, boxes2d, cats = [], [], []
    for sem_id_str, prim_path in mapping.items():
        if int(sem_id_str) <= 1 or "collision_box" in prim_path or not prim_path.startswith("/World/objects/"):
            continue
        path_parts = prim_path.split("/")
        if len(path_parts) < 4:
            continue
        asset_name = path_parts[3]
        obj_name = asset_name[4:] if asset_name.startswith("gso_") else asset_name
        if obj_name not in scene_data.get("objects", {}):
            continue
        M = np.array(scene_data["objects"][obj_name]["transform_matrix_world"])
        ys, xs = np.where(mask == int(sem_id_str))
        if len(ys) < min_mask_pixels:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        d_vals = depth[ys, xs]
        valid = np.isfinite(d_vals) & (d_vals > 0)
        if np.sum(valid) < 10:
            continue
        px, py, d = xs[valid].astype(np.float64), ys[valid].astype(np.float64), d_vals[valid].astype(np.float64)
        pts_cam_gl = np.stack([(px - cx) * d / fx, -(py - cy) * d / fy, -d], axis=-1)
        pts_world = (np.hstack([pts_cam_gl, np.ones((len(pts_cam_gl), 1))]) @ V_inv)[:, :3]
        M_3x3, t_obj = M[:3, :3], M[3, :3]
        R_pure = M_3x3 / np.linalg.norm(M_3x3, axis=1)[:, None]
        pts_scaled = (pts_world - t_obj) @ R_pure.T
        aabb_min, aabb_max = pts_scaled.min(axis=0), pts_scaled.max(axis=0)
        w_box, h_box, l_box = aabb_max - aabb_min
        if w_box < 1e-6 or h_box < 1e-6 or l_box < 1e-6:
            continue
        center_cam_gl = ((aabb_min + aabb_max) / 2.0) @ R_pure + t_obj
        center_cam_gl = center_cam_gl @ V_3x3 + V_t
        quat = _rotation_to_quaternion(_F @ V_3x3.T @ R_pure.T)
        cat, _ = categories.get(asset_name, ("unknown", False))
        boxes3d.append([float(center_cam_gl[0]), float(-center_cam_gl[1]), float(-center_cam_gl[2]),
                        float(w_box), float(h_box), float(l_box)] + [float(q) for q in quat])
        boxes2d.append([float(x1), float(y1), float(x2), float(y2)])
        cats.append(cat)
    if not boxes3d:
        return None
    return {"image_id": stem, "boxes3d": boxes3d, "boxes2d": boxes2d, "categories": cats}


def _fp_align_to_gravity(R_obj, dims_whl, gravity_cam):
    """Rotation whose local Y is the axis closest to gravity (pointing down), with W <= L"""
    g = gravity_cam / np.linalg.norm(gravity_cam)
    best_axis = int(np.argmax([abs(np.dot(R_obj[:, i], g)) for i in range(3)]))
    R_out = R_obj.copy()
    w, h, l = dims_whl
    if best_axis == 0:
        R_out[:, 0] = R_obj[:, 1]
        R_out[:, 1] = R_obj[:, 0]
        l, h = h, l
        R_out[:, 2] = -R_out[:, 2]
    elif best_axis == 2:
        R_out[:, 2] = R_obj[:, 1]
        R_out[:, 1] = R_obj[:, 2]
        w, h = h, w
        R_out[:, 0] = -R_out[:, 0]
    if np.dot(R_out[:, 1], g) < 0:
        R_out[:, 1] = -R_out[:, 1]
        R_out[:, 2] = -R_out[:, 2]
    if w > l:
        w, l = l, w
        col0 = R_out[:, 0].copy()
        R_out[:, 0] = -R_out[:, 2]
        R_out[:, 2] = col0
    return R_out, [w, h, l]


def fp_image(base_dir: str, boxes: Dict):
    """(Omni3D image, annotations) of a rendering's boxes, gravity-aligned (WildDet3D's step 3);
    None without its image or camera"""
    from scipy.spatial.transform import Rotation
    name = boxes["image_id"]
    cam_path = join(base_dir, "camera_params", "gso", f"{name}.json")
    if not exists(join(base_dir, "images", "gso", f"{name}.png")) or not exists(cam_path):
        return None
    with open(cam_path) as f:
        cam = json.load(f)
    P = np.array(cam["cameraProjection"]).reshape(4, 4)
    K = [[P[0, 0] * FP_IMG_W / 2, 0, FP_IMG_W / 2], [0, P[1, 1] * FP_IMG_H / 2, FP_IMG_H / 2], [0, 0, 1]]
    R_w2gl = np.array(cam["cameraViewTransform"]).reshape(4, 4)[:3, :3].T
    grav_gl = R_w2gl @ np.array([0.0, 0.0, -1.0])
    gravity_cam = np.array([grav_gl[0], -grav_gl[1], -grav_gl[2]])
    image = {
        "file_path": join("foundationpose", "images_jpg", "gso", f"{name}.jpg"),
        "height": FP_IMG_H, "width": FP_IMG_W, "K": K, "src_90_rotate": 0, "src_flagged": False,
    }
    anns = []
    for box3d, category, b2d in zip(boxes["boxes3d"], boxes["categories"], boxes["boxes2d"]):
        center_cam = box3d[:3]
        qw, qx, qy, qz = box3d[6:10]
        R_cam = Rotation.from_quat([qx, qy, qz, qw]).as_matrix() @ _P_FP_TO_VIS4D
        R_cam, dimensions = _fp_align_to_gravity(R_cam, list(box3d[3:6]), gravity_cam)
        is_upside_down = R_cam[1, 1] * dimensions[1] < 0
        is_behind = center_cam[2] <= 0
        corners = _box_corners(center_cam, dimensions, R_cam)
        proj2d, trunc2d, truncation = [-1, -1, -1, -1], [-1, -1, -1, -1], -1.0
        if not is_behind:
            proj, trunc = _project_box(corners, K, FP_IMG_W, FP_IMG_H)
            if proj is not None:
                proj2d = proj
            if trunc is not None:
                trunc2d = trunc
                truncation = _truncation(proj2d, trunc2d)
        anns.append({
            "center_cam": center_cam,
            "dimensions": dimensions,
            "R_cam": R_cam.tolist(),
            "bbox3D_cam": corners,
            "bbox2D_proj": proj2d,
            "bbox2D_trunc": trunc2d,
            "bbox2D_tight": b2d,
            "behind_camera": bool(is_behind),
            "truncation": truncation,
            "visibility": -1,
            "lidar_pts": -1,
            "segmentation_pts": -1,
            "depth_error": -1,
            "valid3D": not is_behind and not is_upside_down,
            "category_name": category,
        })
    return image, anns


def _fp_convert(args):
    """False if the rendering has no boxes (step 2), else its `fp_image` output (None if step 3 fails)"""
    base_dir, stem, categories, image_dir = args
    try:
        boxes = fp_boxes(base_dir, stem, categories)
    except Exception as e:   # as WildDet3D's step 2, which skips renderings it fails on
        log.warning(f"Skipping FoundationPose rendering {stem}: {e!r}")
        return False
    if boxes is None:
        return False
    out = fp_image(base_dir, boxes)
    if out is not None and image_dir is not None:
        jpg = join(image_dir, f"{stem}.jpg")
        if not exists(jpg):
            from PIL import Image
            Image.open(join(base_dir, "images", "gso", f"{stem}.png")).convert("RGB").save(jpg, "JPEG", quality=95)
    return out


def convert_foundationpose(base_dir: str, categories: Dict, image_dir: Optional[str], n_procs=1,
                           val_ratio=0.05, seed=42, dataset_id=11) -> Dict:
    """FoundationPose's train split (95% of the renderings, split by WildDet3D's seed) as Omni3D
    annotations, writing each image as a JPEG to `image_dir` (if given)"""
    if image_dir is not None:
        os.makedirs(image_dir, exist_ok=True)
    stems = sorted(f[:-4] for f in os.listdir(join(base_dir, "masks", "gso")) if f.endswith(".png"))
    args = [(base_dir, stem, categories, image_dir) for stem in stems]
    with ProcessPoolExecutor(max(n_procs, 1)) as pool:
        results = [r for r in pool.map(_fp_convert, args, chunksize=256) if r is not False]
    # The split is over every rendering with boxes; those step 3 then fails on (4) are dropped after,
    # as our annotations were built
    random.seed(seed)
    indices = list(range(len(results)))
    random.shuffle(indices)
    val = set(indices[:int(len(indices) * val_ratio)])
    images, annotations, names = [], [], set()
    for idx, result in enumerate(results):
        if idx in val or result is None:
            continue
        image, anns = result
        img_id = len(images)
        images.append(dict(image, id=img_id, dataset_id=dataset_id))
        for ann in anns:
            annotations.append(dict(ann, id=len(annotations), image_id=img_id, dataset_id=dataset_id))
            names.add(ann["category_name"])
    # As WildDet3D's converter, category ids are over both splits' labels
    for image, anns in (results[i] for i in val if results[i] is not None):
        names.update(a["category_name"] for a in anns)
    names = sorted(names)
    cat_ids = {name: i for i, name in enumerate(names)}
    for a in annotations:
        a["category_id"] = cat_ids[a["category_name"]]
    return {"images": images, "annotations": annotations,
            "categories": [{"id": i, "name": n, "supercategory": "object"} for i, n in enumerate(names)]}


FP_INSTRUCTIONS = (
    "Download the GSO part of FoundationPose's training data (the zips in the `gso` folder of "
    "https://drive.google.com/drive/folders/1s4pB6p4ApfWMiMjmTXOFco8dHbNXikp-, see "
    "https://github.com/NVlabs/FoundationPose#training-data-download) into {}.")


def prepare_foundationpose(n_procs=1):
    """Extract FoundationPose's GSO zips (downloaded by hand), then fit and convert their boxes and
    write the JPEGs into `DET3D_IMAGES/foundationpose`"""
    import glob
    import requests
    out = EXTRA_ANNOTATIONS["FoundationPose"]
    if exists(out):
        return
    base_dir = join(DET3D_HOME, "foundationpose_extracted")
    if not exists(join(base_dir, "masks", "gso")):
        zip_dir = join(DET3D_HOME, "foundationpose_zips", "gso")
        zips = sorted(glob.glob(join(zip_dir, "*.zip")))
        if not zips:
            raise FileNotFoundError(FP_INSTRUCTIONS.format(zip_dir))
        log.info(f"Extracting {len(zips)} FoundationPose zips")
        with ProcessPoolExecutor(max(n_procs, 1)) as pool:
            list(pool.map(extract_foundationpose_zip, zips, [base_dir + ".tmp"] * len(zips)))
        os.rename(base_dir + ".tmp", base_dir)
    categories = {}
    for result in requests.get(FP_CATEGORIES_URL, timeout=60).json()["results"]:
        raw = result["qwen_classification"]
        categories[result["asset_name"]] = (raw.replace(" (uncertain)", ""), "(uncertain)" not in raw)
    log.info("Converting FoundationPose")
    image_dir = join(DET3D_IMAGES, "foundationpose", "images_jpg", "gso")
    _write_json(convert_foundationpose(base_dir, categories, image_dir, n_procs), out)


def prepare_extra_sources(n_procs=1):
    prepare_3eed(n_procs)
    prepare_ca1m(n_procs)
    prepare_foundationpose(n_procs)
